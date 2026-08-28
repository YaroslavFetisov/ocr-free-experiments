import os
import sys
import time
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_this_dir = os.path.dirname(os.path.abspath(__file__))
_exp_dir = os.path.abspath(os.path.join(_this_dir, "../.."))
if _exp_dir not in sys.path:
    sys.path.insert(0, _exp_dir)

import bitsandbytes as bnb
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, BitsAndBytesConfig
from src.data.sroie_parser import SROIEParser
from src.data.dataset import MultimodalDocumentDataset, DocumentDataCollator
from src.models.adapters import get_standard_lora_config, prepare_model_for_qlora
from torch.utils.data import DataLoader

print("1. Loading SROIE dataset...")
sp = SROIEParser()
samples = sp.parse_from_huggingface("train")

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    min_pixels=65536,
    max_pixels=262144
)
dataset = MultimodalDocumentDataset(samples)
collator = DocumentDataCollator(processor=processor)
loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collator)

print("2. Loading 4-bit model with SDPA...")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    quantization_config=quant_config,
    device_map="auto",
    attn_implementation="sdpa"
)
model.config.use_cache = False

lora_config = get_standard_lora_config(r=16, lora_alpha=32)
peft_model = prepare_model_for_qlora(model, lora_config)
optimizer = bnb.optim.PagedAdamW8bit(filter(lambda p: p.requires_grad, peft_model.parameters()), lr=2e-4)

peft_model.train()
torch.cuda.reset_peak_memory_stats()

print("\n=== Running 100 Steps Memory Stress Test ===")
print("Step     | Allocated (GB)  | Reserved (GB)   | Step Time (s)   | Loss")
print("-" * 65)

t_start = time.time()
grad_accum = 4
for idx, batch in enumerate(loader):
    if idx >= 100:
        break
    t0 = time.time()
    outputs = peft_model(
        input_ids=batch["input_ids"].cuda(),
        attention_mask=batch["attention_mask"].cuda(),
        labels=batch["labels"].cuda(),
        pixel_values=batch["pixel_values"].cuda(),
        image_grid_thw=batch["image_grid_thw"].cuda()
    )
    loss_val = outputs.loss.item()
    loss = outputs.loss / grad_accum
    loss.backward()
    
    if (idx + 1) % grad_accum == 0:
        optimizer.step()
        optimizer.zero_grad()
        
    del outputs, batch
    
    # Periodic empty_cache every 25 steps to prevent fragmentation
    if (idx + 1) % 25 == 0:
        torch.cuda.empty_cache()

    dt = time.time() - t0
    if (idx + 1) % 10 == 0 or idx == 0:
        alloc = torch.cuda.memory_allocated() / (1024**3)
        resv = torch.cuda.memory_reserved() / (1024**3)
        print(f"Step {idx+1:<3} | {alloc:<15.2f} | {resv:<15.2f} | {dt:<15.2f} | {loss_val:<10.4f}")

print("-" * 65)
print(f"Finished 100 steps in {time.time() - t_start:.1f}s (Average {((time.time() - t_start)/100):.2f}s/step)")
print(f"Peak Allocated VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")
print(f"Peak Reserved VRAM:  {torch.cuda.max_memory_reserved() / (1024**3):.2f} GB")
