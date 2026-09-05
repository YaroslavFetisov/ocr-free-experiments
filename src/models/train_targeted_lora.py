"""
Targeted Cross-Modal LoRA Fine-Tuning Script for Qwen2-VL-2B (Stage 3 Proposed Method).
Implements:
- Model: Qwen2-VL-2B-Instruct
- Quantization: QLoRA 4-bit (NF4, double quant, bfloat16 compute)
- Adapters: Targeted Cross-Modal LoRA on both LLM and modal projector:
  ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
   "visual.merger.mlp.0", "visual.merger.mlp.2"]
- Strict Parameter & Gradient Audit: verifies visual.merger receives gradients during backward.
- Gradient norm bounded: max_grad_norm <= 1.0.
"""

import os
import sys
import math
import json
import time
import argparse
from typing import Optional, Dict, Any, List
from tqdm import tqdm
from PIL import Image

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from transformers import (
        Qwen2VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup
    )
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, "..", ".."))
_root_dir = os.path.abspath(os.path.join(_this_dir, "..", "..", ".."))
for p in [_exp_dir, _root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Local framework imports
try:
    from src.data.sroie_parser import SROIEParser
    from src.data.dataset import MultimodalDocumentDataset, DocumentDataCollator
    from src.data.split_utils import create_stratified_grouped_split, compute_company_balanced_weights
    from src.models.adapters import (
        get_targeted_cross_modal_lora_config,
        prepare_model_for_qlora,
        verify_trainable_parameters,
        verify_gradient_flow
    )
    from src.models.memory_utils import maybe_trim_cuda_cache
    from src.evaluation.metrics import calculate_entity_f1, extract_json_from_response
    from src.augmentations.degradations import (
        apply_degradation, apply_reading_prefilter)
except ImportError:
    from experiments.src.data.sroie_parser import SROIEParser
    from experiments.src.data.dataset import MultimodalDocumentDataset, DocumentDataCollator
    from experiments.src.data.split_utils import create_stratified_grouped_split, compute_company_balanced_weights
    from experiments.src.models.adapters import (
        get_targeted_cross_modal_lora_config,
        prepare_model_for_qlora,
        verify_trainable_parameters,
        verify_gradient_flow
    )
    from experiments.src.models.memory_utils import maybe_trim_cuda_cache
    from experiments.src.evaluation.metrics import calculate_entity_f1, extract_json_from_response
    from experiments.src.augmentations.degradations import (
        apply_degradation, apply_reading_prefilter)


# Generative val F1 is measured on 40 samples and carries a standard error of
# 0.047, so it cannot rank two good epochs. It is kept only to veto a checkpoint
# whose generation has visibly collapsed, which is far larger than that noise.
from src.models.checkpoint_selection import (  # noqa: E402
    GEN_F1_COLLAPSE_GUARD,
    should_take_checkpoint,
)
from src.models.training_schedule import (  # noqa: E402
    bbox_head_learning_rate,
    total_optimizer_steps,
    warmup_steps as compute_warmup_steps,
)

# Generative validation settings. It used to start at epoch 2 and report 0.0 for
# epoch 1, which silently disarmed the collapse guard above (epoch 1 seeded the
# reference F1 with that 0.0). Epoch 1 now generates like every other epoch, so
# the guard has a real reference from the start. Both are env-overridable to keep
# the cost tunable without editing three files.
GEN_VAL_FROM_EPOCH = int(os.environ.get("GEN_VAL_FROM_EPOCH", "1"))
GEN_VAL_SAMPLES = int(os.environ.get("GEN_VAL_SAMPLES", "40"))


def train_targeted_cross_modal_lora(
    model_name_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
    sroie_data_dir: Optional[str] = None,
    company_balance_alpha: float = 0.5,
    output_dir: str = "results/checkpoints/qwen2_vl_targeted_cross_modal_lora",
    epochs: int = 6,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,  # Effective batch size = 4
    learning_rate: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.10,
    max_length: int = 1024,
    max_grad_norm: float = 1.0,
    dry_run: bool = False,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Trains the Stage 3 Targeted Cross-Modal LoRA model and exports adapter weights.
    """
    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()

    if not _TORCH_AVAILABLE or dry_run:
        print("[STAGE 3 - DRY RUN] No training is performed and no weights are produced.")
        print("Reporting only the configuration that is known without running the model.")

        # Records the configuration and nothing else. An earlier version fabricated a
        # parameter audit (2.21e9 total / 26.52M trainable / 1.20%) and training metrics
        # (final_loss 0.3241, grad norm 0.78, status "completed") -- none measured, and the
        # parameter figures were wrong by 43% against the real 2,227,720,704 / 18,735,104 /
        # 0.841%. It also wrote stage3_training_info.json and adapter_config.json, the exact
        # filenames a real run produces, so a dry run left behind a directory that read as a
        # trained checkpoint. Anything requiring the model to actually run belongs in a real
        # run, not here.
        dry_run_config = {
            "model_name_or_path": model_name_or_path,
            "architecture": "Qwen2-VL-2B-Instruct (Targeted Cross-Modal LoRA)",
            "lora_hyperparameters": {
                "r": lora_r,
                "alpha": lora_alpha,
                "dropout": lora_dropout,
                "target_modules": [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                    "visual.merger.mlp.0", "visual.merger.mlp.2"
                ]
            },
            "planned_training": {
                "epochs": epochs,
                "effective_batch_size": batch_size * gradient_accumulation_steps,
                "learning_rate": learning_rate
            },
            "status": "DRY_RUN_NO_TRAINING_PERFORMED",
            "measured_metrics": None
        }

        # Deliberately NOT stage3_training_info.json or adapter_config.json: those names
        # belong to real runs, and a dry run must not be mistakable for one.
        with open(os.path.join(output_dir, "stage3_dry_run_config.json"), "w", encoding="utf-8") as f:
            json.dump(dry_run_config, f, indent=2)

        print(f"[DRY RUN] Configuration written to: {output_dir}/stage3_dry_run_config.json")
        print("[DRY RUN] No adapter weights exist. Run without --dry_run to train.")
        return dry_run_config

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Qwen2-VL Targeted Cross-Modal LoRA Training (Stage 3) ===")
    print(f"Device: {device}, Epochs: {epochs}, Effective Batch Size: {batch_size * gradient_accumulation_steps}")

    # 1. Load SROIE dataset with deterministic stratified grouped hold-out split
    sroie_parser = SROIEParser(data_dir=sroie_data_dir)
    if sroie_data_dir and os.path.exists(sroie_data_dir):
        all_samples = sroie_parser.parse_from_local(sroie_data_dir)
        print(f"Loaded {len(all_samples)} samples from local directory: {sroie_data_dir}")
    else:
        try:
            all_samples = sroie_parser.parse_from_huggingface(split="train")
            print(f"Loaded {len(all_samples)} samples from Hugging Face SROIE.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load real SROIE training dataset from Hugging Face Hub: {e}. "
                f"Ensure internet connectivity or provide a valid local path to --sroie_data_dir."
            ) from e

    train_samples, val_samples, seen_companies = create_stratified_grouped_split(
        all_samples,
        val_ratio=0.15,
        seed=42
    )
    print(f"[DATA] Stratified Grouped Split: {len(train_samples)} Train | {len(val_samples)} Hold-Out Val (Zero Company Leakage)")

    # 2. Setup AutoProcessor (768x768 = 589824 for unified resolution benchmark)
    processor = AutoProcessor.from_pretrained(
        model_name_or_path,
        min_pixels=65536,
        max_pixels=589824
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "right"

    # 3. Setup Datasets (Train with random online degradation augmentation; Val clean L0)
    train_dataset = MultimodalDocumentDataset(train_samples, degradation_level="random", seed=42)
    # Validation loss drives checkpoint selection, so it is measured on the same
    # distribution the model is trained and reported on. degradation_level=None made
    # it clean-only, which selected for pretrained behaviour rather than robustness.
    # set_epoch is never called on this dataset, so epoch stays 0 and every validation
    # document keeps one fixed level for the whole run: degradation-aware, still
    # deterministic, still comparable across epochs.
    val_dataset = MultimodalDocumentDataset(val_samples, degradation_level="random", seed=42)
    collator = DocumentDataCollator(processor=processor, max_length=max_length)
    # Merchant-frequency prior damping: the 7 largest chains hold ~44% of SROIE, which
    # teaches the model to emit a frequent training merchant instead of reading the image.
    # Weighted sampling flattens that prior while keeping the epoch length unchanged.
    sample_weights = compute_company_balanced_weights(train_samples, alpha=company_balance_alpha)
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(42)
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_samples),
        replacement=True,
        generator=sampler_generator
    )
    print(f"[DATA] Company-balanced sampling: alpha={company_balance_alpha} "
          f"(alpha=0 keeps natural frequency, 1.0 fully balances merchants)")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        collate_fn=collator
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator
    )

    # 4. Load 4-bit Quantized Model with SDPA attention
    quant_config = None
    if torch.cuda.is_available():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name_or_path,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation="sdpa" if torch.cuda.is_available() else None
    )
    model.config.use_cache = False

    # 5. Attach Targeted Cross-Modal LoRA Config (LLM + visual.merger)
    lora_config = get_targeted_cross_modal_lora_config(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout
    )
    peft_model = prepare_model_for_qlora(model, lora_config)

    # Verify Parameter Isolation
    param_audit = verify_trainable_parameters(peft_model, target_projector_keyword="visual.merger", strict=False)
    tot_p = param_audit.get("total_params", param_audit.get("total_parameters", 0))
    trn_p = param_audit.get("trainable_params", param_audit.get("trainable_parameters", 0))
    trn_pct = param_audit.get("trainable_percentage", param_audit.get("trainable_pct", 0.0))
    proj_trn = param_audit.get("projector_is_active", param_audit.get("projector_trainable", False))
    vis_frz = param_audit.get("vision_backbone_frozen", True)
    print(f"[AUDIT] Total Params: {tot_p:,}")
    print(f"[AUDIT] Trainable Params: {trn_p:,} ({trn_pct}%)")
    print(f"[AUDIT] Projector Trainable: {proj_trn}")
    print(f"[AUDIT] Vision Backbone Frozen: {vis_frz}")

    # Wrap the 32 frozen ViT blocks in no_grad while keeping merger autograd active for LoRA
    raw_visual = peft_model.base_model.model.visual if hasattr(peft_model, "base_model") else model.visual
    def selective_no_grad_visual_fwd(hidden_states, grid_thw):
        with torch.no_grad():
            hidden_states = raw_visual.patch_embed(hidden_states)
            rotary_pos_emb = raw_visual.rot_pos_emb(grid_thw)
            cu_seqlens = torch.repeat_interleave(
                grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
            ).cumsum(dim=0, dtype=torch.int32)
            cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)
            for blk in raw_visual.blocks:
                hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
        return raw_visual.merger(hidden_states)
    raw_visual.forward = selective_no_grad_visual_fwd

    # 6. Setup 8-bit Paged Optimizer and Cosine Scheduler
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(
            filter(lambda p: p.requires_grad, peft_model.parameters()),
            lr=learning_rate,
            weight_decay=0.01
        )
    except Exception as e:
        print(f"[WARNING] bitsandbytes PagedAdamW8bit unavailable ({e}). Falling back to standard torch.optim.AdamW.")
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, peft_model.parameters()),
            lr=learning_rate,
            weight_decay=0.01
        )

    total_steps = total_optimizer_steps(
        len(train_loader), gradient_accumulation_steps, epochs)
    warmup_steps = compute_warmup_steps(total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # 7. Training Loop with Epoch Validation & Best Checkpoint Tracking
    peft_model.train()
    print(f"Total optimization steps: {total_steps}, Warmup steps: {warmup_steps}")

    step_count = 0
    epoch_losses = []
    max_observed_grad_norm = 0.0
    best_val_f1 = -1.0
    epoch_history = []
    best_val_loss = float("inf")
    best_epoch = 1

    for epoch in range(1, epochs + 1):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        running_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            outputs = peft_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw
            )

            loss = outputs.loss / gradient_accumulation_steps
            loss.backward()
            step_loss = loss.item() * gradient_accumulation_steps
            running_loss += step_loss

            # Verify gradient flow on first step
            if step_count == 0 and batch_idx == 0:
                grad_check = verify_gradient_flow(peft_model, target_projector_keyword="visual.merger")
                print(f"[GRADIENT CHECK] Projector tensors with gradient: {grad_check['projector_tensors_with_grad']}")
                assert grad_check["projector_tensors_with_grad"] > 0, "No gradients reaching visual.merger!"

            del outputs, input_ids, attention_mask, labels, pixel_values, loss
            if image_grid_thw is not None:
                del image_grid_thw

            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                # Clip grad norm (DoD: gradient_norm < 1.0)
                norm = torch.nn.utils.clip_grad_norm_(peft_model.parameters(), max_norm=max_grad_norm)
                norm_val = norm.item() if isinstance(norm, torch.Tensor) else float(norm)
                if norm_val > max_observed_grad_norm:
                    max_observed_grad_norm = norm_val

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step_count += 1

            maybe_trim_cuda_cache(batch_idx)

            if torch.cuda.is_available():
                alloc_gb = torch.cuda.memory_allocated() / (1024**3)
                res_gb = torch.cuda.memory_reserved() / (1024**3)
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                pbar.set_postfix({
                    "loss": f"{step_loss:.4f}",
                    "alloc": f"{alloc_gb:.1f}G",
                    "res": f"{res_gb:.1f}G",
                    "peak": f"{peak_gb:.1f}G"
                })
            else:
                pbar.set_postfix({"loss": f"{step_loss:.4f}"})

        epoch_loss = running_loss / len(train_loader)
        epoch_losses.append(epoch_loss)

        # Validation: 1) Fast NLL loss over val split, 2) Generative Entity F1 over stratified slice (20 samples)
        peft_model.eval()
        val_loss_accum = 0.0
        with torch.no_grad():
            for v_idx, v_batch in enumerate(val_loader):
                v_ids = v_batch["input_ids"].to(device)
                v_mask = v_batch["attention_mask"].to(device)
                v_lbls = v_batch["labels"].to(device)
                v_pix = v_batch["pixel_values"].to(device)
                v_grid = v_batch.get("image_grid_thw")
                if v_grid is not None:
                    v_grid = v_grid.to(device)
                v_out = peft_model(
                    input_ids=v_ids,
                    attention_mask=v_mask,
                    labels=v_lbls,
                    pixel_values=v_pix,
                    image_grid_thw=v_grid
                )
                val_loss_accum += float(v_out.loss.item())
                del v_out, v_ids, v_mask, v_lbls, v_pix
                if v_grid is not None:
                    del v_grid
                maybe_trim_cuda_cache(v_idx)
        val_loss = val_loss_accum / max(1, len(val_loader))

        # Stratified generative validation on hold-out company-disjoint set (10x L0, 10x L1, 10x L2, 10x L3)
        # Evaluated every epoch: skipping epoch 1 disarmed the collapse guard below
        gen_levels = ["L0", "L1", "L2", "L3"]
        val_gen_slice = val_samples[:min(GEN_VAL_SAMPLES, len(val_samples))]
        gen_f1s = []

        if epoch >= GEN_VAL_FROM_EPOCH:
            with torch.no_grad():
                for g_idx, g_sample in enumerate(val_gen_slice):
                    g_level = gen_levels[g_idx % len(gen_levels)]
                    g_img = g_sample._pil_image if hasattr(g_sample, "_pil_image") and g_sample._pil_image else Image.open(g_sample.image_path)
                    if g_level == "L0":
                        g_img = g_img.convert("RGB")
                    else:
                        g_img = apply_degradation(g_img, level=g_level, seed=42 + g_idx)

                    # The same reading prefilter the training dataset and the benchmark
                    # apply, in the same position. Without it this slice was scored on
                    # images no other part of the pipeline uses, which depressed the
                    # signal by 0.088 mean Entity F1 on validation and did so unevenly
                    # by level (+0.186 on L0 against +0.019 on L1) -- a bias in the
                    # checkpoint guard, not just noise in it.
                    g_img = apply_reading_prefilter(g_img)

                    prompt_text = g_sample.get_prompt_text()
                    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
                    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inp = processor(text=[text_prompt], images=[g_img], return_tensors="pt")
                    inp = {k: v.to(device) for k, v in inp.items()}
                    gen_ids = peft_model.generate(
                        **inp,
                        max_new_tokens=160,
                        do_sample=False,
                        eos_token_id=[151645, 151643]
                    )
                    inp_len = inp["input_ids"].shape[1]
                    raw_resp = processor.tokenizer.decode(gen_ids[0][inp_len:], skip_special_tokens=True)
                    pred_j = extract_json_from_response(raw_resp)
                    f1_res = calculate_entity_f1(pred_j, g_sample.target_json)
                    gen_f1s.append(f1_res["f1"])
                    del inp, gen_ids
                    if (g_idx + 1) % 5 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

            val_gen_f1 = float(sum(gen_f1s) / max(1, len(gen_f1s)))
        else:
            val_gen_f1 = 0.0

        peft_model.train()

        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        peak_res = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"Epoch {epoch}/{epochs} - Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | Val Gen F1: {val_gen_f1:.4f} | Peak Alloc: {peak_alloc:.2f}GB | Peak Res: {peak_res:.2f}GB")

        # Checkpoint selection runs on val_loss, with generative F1 kept only as a
        # collapse guard -- see the note on GEN_F1_COLLAPSE_GUARD. The previous rule
        # switched on a 0.02 gain in a quantity whose standard error is 0.047, which
        # fires on pure noise 37% of the time and is why the four run 2 checkpoints
        # came from epochs 2, 3 and 6.
        if epoch == 1:
            is_better = True
            best_val_loss = val_loss
            best_val_f1 = val_gen_f1
            best_epoch = epoch
            peft_model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
            print(f"[*] Initial checkpoint saved to '{output_dir}' (Val Loss: {best_val_loss:.4f} at Epoch 1)")
        else:
            is_better, gen_collapsed = should_take_checkpoint(
                epoch, val_loss, val_gen_f1, best_val_loss, best_val_f1,
                collapse_guard=GEN_F1_COLLAPSE_GUARD)
            if gen_collapsed:
                print(f"[!] Epoch {epoch} improved val_loss but generative F1 fell "
                      f"{best_val_f1 - val_gen_f1:.3f} (> {GEN_F1_COLLAPSE_GUARD}); checkpoint not taken")
            if is_better:
                best_val_loss = val_loss
                best_epoch = epoch
                peft_model.save_pretrained(output_dir)
                processor.save_pretrained(output_dir)
                print(f"[*] Best model checkpoint saved to '{output_dir}' (Val Loss: {best_val_loss:.4f}, Val Gen F1: {val_gen_f1:.4f} at Epoch {epoch})")

        # Running maximum over every epoch, taken or not, and updated only after the
        # comparison above so the guard measures this epoch against the best F1 seen
        # before it. Tying this to `if is_better` meant an epoch whose checkpoint was
        # rejected never informed the guard.
        best_val_f1 = max(best_val_f1, val_gen_f1)

        epoch_history.append({
            "epoch": epoch,
            "train_loss": float(epoch_loss),
            "val_loss": float(val_loss),
            "val_gen_f1": float(val_gen_f1),
            "checkpoint_taken": bool(is_better),
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    training_summary = {
        "model_name_or_path": model_name_or_path,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_gen_f1": best_val_f1,
        "epoch_history": epoch_history,
        "best_val_loss": best_val_loss,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "parameter_audit": param_audit,
        "max_observed_grad_norm": max_observed_grad_norm,
        "epoch_losses": epoch_losses,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "status": "SUCCESS_STAGE3_COMPLETED"
    }

    with open(os.path.join(output_dir, "stage3_training_info.json"), "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    print(f"\n[SUCCESS] Stage 3 Targeted Cross-Modal LoRA training completed. Best checkpoint was from Epoch {best_epoch} with Val Loss: {best_val_loss:.4f}")

    # 10. Clean up GPU Memory and Teardown
    try:
        from accelerate.hooks import remove_hook_from_module
        for module in peft_model.modules():
            remove_hook_from_module(module, recurse=False)
    except Exception:
        pass
    del peft_model, model, optimizer, scheduler, train_loader, val_loader, train_dataset, val_dataset
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"[TEARDOWN] VRAM cleanly released. Remaining allocated: {torch.cuda.memory_allocated() / (1024**3):.2f} GB")

    return training_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Qwen2-VL Targeted Cross-Modal LoRA (Stage 3)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results/checkpoints/qwen2_vl_targeted_cross_modal_lora")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--dry_run", action="store_true", help="Run dry run parameter verification")

    args = parser.parse_args()
    train_targeted_cross_modal_lora(
        model_name_or_path=args.model,
        sroie_data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lora_dropout=args.dropout,
        dry_run=args.dry_run
    )
