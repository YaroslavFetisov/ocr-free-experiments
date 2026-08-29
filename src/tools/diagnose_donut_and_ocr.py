import os
import sys
sys.path.insert(0, ".")
import json
from PIL import Image
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

print("=== 1. Checking Donut Model ===")
processor = DonutProcessor.from_pretrained("philschmid/donut-base-sroie")
model = VisionEncoderDecoderModel.from_pretrained("philschmid/donut-base-sroie").to("cuda")
model.eval()

added_tokens = processor.tokenizer.added_tokens_encoder
print("Special added tokens:", list(added_tokens.keys()))

with open("results/benchmark_2082/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

for idx in [0, 5, 10, 50, 100, 150]:
    item = meta[idx]
    img = Image.open(item["image_path"]).convert("RGB")
    pixel_values = processor(img, return_tensors="pt").pixel_values.to("cuda")
    task_prompt = "<s_sroie>"
    decoder_input_ids = processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        outputs = model.generate(pixel_values, decoder_input_ids=decoder_input_ids, max_length=512)
    seq = processor.batch_decode(outputs[0].unsqueeze(0))[0]
    parsed = processor.token2json(seq)
    print(f"Sample [{idx}] {item['id']} ({item['degradation_level']}):")
    print(f"  RAW:    {seq}")
    print(f"  PARSED: {parsed}")
    print(f"  GT:     {item['target_json']}\n")

print("=== 2. Checking Available OCR Packages in Python Environment ===")
for pkg in ["paddleocr", "pytesseract", "easyocr", "tesserocr", "cv2"]:
    try:
        __import__(pkg)
        print(f"  [AVAILABLE] {pkg}")
    except ImportError:
        print(f"  [NOT AVAILABLE] {pkg}")
