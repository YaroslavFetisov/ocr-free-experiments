# -*- coding: utf-8 -*-
"""
Can the representation the geometry loss is attached to predict boxes at all?

Run 4 answered H2 with p = 0.383: the geometry-aware loss on its own changes
nothing. The training logs say why it might: over six epochs the NLL fell from
0.85 to 0.50 while the geometry term stayed at ~1.2 with no trend. A term that
never falls is not being learned.

This runner isolates the question from everything else. The backbone -- base
model plus the run-4 Full Method adapter -- is frozen and never updated. Only
small regression heads are trained, on the very hidden states the trainer feeds
them, and three heads are trained at once on the same forward pass so that the
comparison is free of run-to-run variation:

  blind   input is a constant zero vector. The head can only learn a bias, i.e.
          one fixed box per field. This is the control: whatever it reaches is
          the score of knowing nothing about the document.
  global  mean over every unmasked token, which is exactly what
          train_full_method.py does today.
  image   mean over the image tokens only (image_token_id = 151655). These carry
          the 2D layout through Qwen2-VL's M-RoPE, so if any pooled vector can
          locate a field, this one can.

Reference points computed from the data, not from a model (see
`blind_baselines` in the report): a single mean box over everything scores
geo = 1.354, and the best possible field-wise constant scores geo = 1.110.

How to read the result:

  global ~= blind    the pooled vector contributes nothing; no learning rate or
                     initialisation will fix the current design, and the
                     geometry signal has to come from somewhere else.
  global <  blind    the signal is there and run 4 simply failed to train the
                     head -- lr 2.5e-5 from scratch over ~800 steps, starting
                     from a sigmoid initialisation whose box is 22x too small.
  image  <  global   pooling the image tokens is the fix, and it is a small
                     change to the trainer.

Nothing here is written to a checkpoint or to any file a benchmark reads. The
only output is results/geometry_head_diagnostic.json.
"""
import json
import os
import sys
import time

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm

from src.data.sroie_parser import SROIEParser
from src.data.dataset import MultimodalDocumentDataset, DocumentDataCollator
from src.data.split_utils import create_stratified_grouped_split
from src.losses.geometry_loss import (
    giou_loss, bbox_l1_loss, extract_grounding_bbox_tensor)
from src.models.spatial_readout import AttentionBoxHead, merged_token_centres

EPOCHS = int(os.environ.get("EPOCHS", "3"))
HEAD_LR = float(os.environ.get("HEAD_LR", "1e-3"))
ADAPTER = os.environ.get(
    "ADAPTER", "results/checkpoints/qwen2_vl_full_method_geoloss")
OUT_PATH = os.environ.get("OUT_PATH", "results/geometry_head_diagnostic.json")
# 0 means the whole split; a small value is for checking the script runs at all.
MAX_BATCHES = int(os.environ.get("MAX_BATCHES", "0"))
MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2-VL-2B-Instruct")
IMAGE_TOKEN_ID = 151655
FIELDS = ["company", "date", "address", "total"]
# How much better than the blind head counts as carrying signal. The heads land
# within a few thousandths of each other, so without a floor the verdict reduces
# to the sign of noise.
MARGIN = 0.01
# "random" mixes all six levels, but L1/L3 apply Affine/Perspective/Elastic to the
# image while the target boxes stay put, so part of the targets are misplaced.
# DEGRADATION=L0 scores the heads on clean scans where boxes match the pixels.
DEGRADATION = os.environ.get("DEGRADATION", "random")
# Token-level heads (supervisor's skip-connection question, 13.10.2026). Each
# reads the visual tokens one by one through a per-field attention query:
#   attn_merger   visual.merger outputs -- straight from the projector, bypassing
#                 the decoder: the skip connection itself;
#   attn_decoder  last decoder layer at the image-token positions.
# Same verdict rule as above, fixed before the run: signal means held-out geo
# below blind by more than MARGIN.
TOKEN_HEADS = ("attn_merger", "attn_decoder")
_CAPTURED = {}


def apply_head(head, head_input):
    """Pooled heads take one vector; token heads take (tokens, centres)."""
    if isinstance(head_input, tuple):
        return head(*head_input)
    return head(head_input)


def log(message):
    print(message, flush=True)


class BoxHead(nn.Module):
    """The trainer's head, with the two defects it has today made optional.

    `mean_box` seeds the output layer's bias so the first prediction is the
    dataset's average box instead of the degenerate point a fresh sigmoid emits
    (all four coordinates ~0.5, area 0.0037 against a typical target of 0.0794).
    Detection heads are initialised this way as a matter of course.
    """

    def __init__(self, hidden_size, num_fields=4, mean_box=None):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Linear(256, num_fields * 4))
        self.num_fields = num_fields
        if mean_box is not None:
            with torch.no_grad():
                logit = torch.log(mean_box / (1.0 - mean_box))
                self.mlp[-1].bias.copy_(logit.repeat(num_fields))
                self.mlp[-1].weight.mul_(0.01)

    def forward(self, pooled):
        out = torch.sigmoid(self.mlp(pooled))
        return out.view(pooled.shape[0], self.num_fields, 4)


def geo_terms(pred, gt_1000):
    """GIoU + L1 on the valid slots, exactly as GeometryAwareLoss computes them."""
    g = (gt_1000 / 1000.0).reshape(-1, 4)
    p = pred.reshape(-1, 4).to(g.dtype)
    valid = g.sum(dim=-1) > 0
    if valid.sum() == 0:
        return None, None
    return giou_loss(p[valid], g[valid]), bbox_l1_loss(p[valid], g[valid], smooth=True)


def pooled_inputs(model, batch, device):
    """The three candidate representations, from one frozen forward pass."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=batch["pixel_values"].to(device),
            image_grid_thw=batch["image_grid_thw"].to(device),
            output_hidden_states=True)
        last = out.hidden_states[-1].float()

        m = attention_mask.unsqueeze(-1).float()
        pooled_global = (last * m).sum(1) / m.sum(1).clamp(min=1)

        img = (input_ids == IMAGE_TOKEN_ID).unsqueeze(-1).float()
        pooled_image = ((last * img).sum(1) / img.sum(1).clamp(min=1)
                        if img.sum() > 0 else pooled_global)
        if input_ids.shape[0] != 1:
            raise ValueError("token-level heads read one document at a time")
        centres = merged_token_centres(batch["image_grid_thw"]).to(device)
        decoder_tokens = last[0][input_ids[0] == IMAGE_TOKEN_ID]
        merger_tokens = _CAPTURED.pop("merger").float()
        if not (merger_tokens.shape[0] == decoder_tokens.shape[0] == centres.shape[0]):
            raise RuntimeError(
                "visual token counts disagree: merger %d, decoder %d, grid %d"
                % (merger_tokens.shape[0], decoder_tokens.shape[0], centres.shape[0]))
    return {"blind": torch.zeros_like(pooled_global),
            "global": pooled_global,
            "image": pooled_image,
            "attn_merger": (merger_tokens, centres),
            "attn_decoder": (decoder_tokens, centres)}


def evaluate(model, heads, loader, device, limit=0):
    """Mean geo loss per head on documents no head was fitted to."""
    sums = {name: [0.0, 0] for name in heads}
    for seen, batch in enumerate(tqdm(loader, desc="held-out", leave=False)):
        if limit and seen >= limit:
            break
        inputs = pooled_inputs(model, batch, device)
        gt = extract_grounding_bbox_tensor(
            batch.get("grounding_bboxes", []), target_keys=FIELDS,
            device=device, multi_slot=True)
        with torch.no_grad():
            for name, head in heads.items():
                l_giou, l_l1 = geo_terms(apply_head(head, inputs[name]), gt)
                if l_giou is None:
                    continue
                sums[name][0] += float(l_giou) + float(l_l1)
                sums[name][1] += 1
    return {n: s[0] / max(1, s[1]) for n, s in sums.items()}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic needs the GPU; it measures the real "
                           "representation, not a stand-in.")
    device = "cuda"
    torch.manual_seed(42)

    samples = SROIEParser().parse_from_huggingface(split="train")
    train_samples, val_samples, _seen = create_stratified_grouped_split(
        samples, val_ratio=0.15, seed=42)
    log("[DATA] %d training documents" % len(train_samples))

    # The mean box over the training split, for the bias seed and as the score a
    # head that ignores its input should be able to reach.
    boxes = torch.tensor(
        [[s.grounding_bboxes.get(f, [0, 0, 0, 0]) for f in FIELDS] for s in train_samples],
        dtype=torch.float32) / 1000.0
    flat = boxes.reshape(-1, 4)
    mean_box = flat[flat.sum(dim=-1) > 0].mean(dim=0).clamp(1e-3, 1 - 1e-3)
    log("[DATA] mean training box: %s" % [round(v, 4) for v in mean_box.tolist()])

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=65536, max_pixels=589824)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "right"

    collator = DocumentDataCollator(processor=processor)
    dataset = MultimodalDocumentDataset(train_samples, degradation_level=DEGRADATION, seed=42)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collator)
    # Company-disjoint held-out split. The heads are scored here, not on the
    # documents they were fitted to: `global` and `image` get a distinct input
    # vector per document and can memorise a small training set, while `blind`
    # cannot by construction, so a training-set comparison would flatter them
    # both for the wrong reason.
    val_dataset = MultimodalDocumentDataset(val_samples, degradation_level=DEGRADATION, seed=42)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collator)
    log("[DATA] %d held-out documents, no company shared with train" % len(val_samples))

    log("[MODEL] loading 4-bit base + frozen adapter %s" % ADAPTER)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, ADAPTER) if os.path.isdir(ADAPTER) else base
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    mergers = [m for n, m in model.named_modules() if n.endswith("visual.merger")]
    if len(mergers) != 1:
        raise RuntimeError("expected one visual.merger module, found %d" % len(mergers))
    mergers[0].register_forward_hook(
        lambda module, args, output: _CAPTURED.__setitem__("merger", output.detach()))

    hidden = model.config.hidden_size if hasattr(model.config, "hidden_size") else 1536
    heads = {
        name: BoxHead(hidden, 4, mean_box).to(device).float()
        for name in ("blind", "global", "image")
    }
    for name in TOKEN_HEADS:
        heads[name] = AttentionBoxHead(hidden, 4, mean_box=mean_box).to(device).float()
    optimisers = {n: torch.optim.AdamW(h.parameters(), lr=HEAD_LR) for n, h in heads.items()}
    log("[HEADS] blind / global / image / attn_merger / attn_decoder, lr=%g, %d epoch(s), backbone frozen"
        % (HEAD_LR, EPOCHS))

    history = {name: [] for name in heads}
    for epoch in range(1, EPOCHS + 1):
        dataset.set_epoch(epoch - 1)
        sums = {name: [0.0, 0.0, 0] for name in heads}   # giou, l1, count
        bar = tqdm(loader, desc="epoch %d/%d" % (epoch, EPOCHS))
        for seen, batch in enumerate(bar):
            if MAX_BATCHES and seen >= MAX_BATCHES:
                break
            inputs = pooled_inputs(model, batch, device)
            gt = extract_grounding_bbox_tensor(
                batch.get("grounding_bboxes", []), target_keys=FIELDS,
                device=device, multi_slot=True)

            for name, head in heads.items():
                l_giou, l_l1 = geo_terms(apply_head(head, inputs[name]), gt)
                if l_giou is None:
                    continue
                loss = l_giou + l_l1
                optimisers[name].zero_grad()
                loss.backward()
                optimisers[name].step()
                sums[name][0] += float(l_giou)
                sums[name][1] += float(l_l1)
                sums[name][2] += 1
            bar.set_postfix({n: "%.3f" % ((s[0] + s[1]) / max(1, s[2])) for n, s in sums.items()})

        held_out = evaluate(model, heads, val_loader, device, limit=MAX_BATCHES)
        for name, (giou, l1, n) in sums.items():
            n = max(1, n)
            history[name].append(
                {"epoch": epoch,
                 "train_geo": (giou + l1) / n,
                 "held_out_geo": held_out[name],
                 "train_giou": giou / n,
                 "train_l1": l1 / n})
            log("  %-7s epoch %d  train geo=%.4f   held-out geo=%.4f"
                % (name, epoch, (giou + l1) / n, held_out[name]))

    # The verdict reads the held-out number. On the training documents `global`
    # and `image` receive a distinct input vector per document and can memorise,
    # where `blind` structurally cannot -- so a training-set comparison answers a
    # different question than the one being asked.
    final = {name: rounds[-1]["held_out_geo"] for name, rounds in history.items()}
    final_train = {name: rounds[-1]["train_geo"] for name, rounds in history.items()}
    report = {
        "question": "does the pooled representation carry field localisation?",
        "adapter": ADAPTER,
        "epochs": EPOCHS,
        "head_lr": HEAD_LR,
        "backbone": "frozen",
        "degradation": DEGRADATION,
        "blind_baselines": {"single_mean_box": 1.3544, "per_field_mean_box": 1.1097},
        "run4_observed_geo_loss": "~1.2, no downward trend over 6 epochs",
        "history": history,
        "scored_on": "held-out, company-disjoint",
        "final_held_out_geo": final,
        "final_train_geo": final_train,
        # A margin, not a bare "<". The first version of this block recorded
        # global_beats_blind = true on a gap of 0.0026 while the printed summary
        # said the opposite, which is the sort of contradiction a later reader
        # resolves the wrong way.
        "meaningful_margin": MARGIN,
        "verdict": {
            "global_minus_blind": final["global"] - final["blind"],
            "image_minus_blind": final["image"] - final["blind"],
            "pooled_input_carries_localisation": final["global"] < final["blind"] - MARGIN,
            "image_pooling_would_help": final["image"] < final["global"] - MARGIN,
            "attn_merger_minus_blind": final["attn_merger"] - final["blind"],
            "attn_decoder_minus_blind": final["attn_decoder"] - final["blind"],
            "skip_connection_carries_localisation":
                final["attn_merger"] < final["blind"] - MARGIN,
            "decoder_tokens_carry_localisation":
                final["attn_decoder"] < final["blind"] - MARGIN,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    log("\n" + "=" * 70)
    log("held-out geo loss, company-disjoint documents (lower is better)")
    log("  blind  %.4f   (constant input: the score of knowing nothing)" % final["blind"])
    log("  global %.4f   (what the trainer feeds the head today)" % final["global"])
    log("  image  %.4f   (image tokens only)" % final["image"])
    log("  attn_merger  %.4f   (projector tokens, skip connection)" % final["attn_merger"])
    log("  attn_decoder %.4f   (decoder states at image tokens)" % final["attn_decoder"])
    log("on the documents the heads were fitted to: blind %.4f  global %.4f  image %.4f"
        % (final_train["blind"], final_train["global"], final_train["image"]))
    log("=" * 70)
    if final["global"] >= final["blind"] - 0.01:
        log("The globally pooled vector adds nothing over a constant. The current")
        log("design cannot transmit a geometric signal, whatever the learning rate.")
    else:
        log("The globally pooled vector does carry signal; run 4 under-trained the head.")
    if final["image"] < final["global"] - 0.01:
        log("Pooling image tokens is measurably better -- that is the change to make.")
    log("[SAVED] %s" % OUT_PATH)


if __name__ == "__main__":
    main()
