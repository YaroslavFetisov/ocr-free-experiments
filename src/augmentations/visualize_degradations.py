"""
Visualization utility for Document Degradation Levels (L0 - L5).
Generates high-resolution comparative figures (300 DPI) for Master's Thesis.
"""

import os
from typing import Optional, Union, List, Tuple, Dict
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .degradations import DegradationLevel, apply_degradation


def create_synthetic_document_sample(seed: int = 42) -> Image.Image:
    """
    Generates a synthetic receipt/document image for testing and visualization
    when raw datasets are not yet loaded. Fully deterministic with seed.
    """
    width, height = 600, 800
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header
    draw.rectangle([(20, 20), (580, 780)], outline=(180, 180, 180), width=2)
    draw.text((160, 50), "--- OFFICIAL RECEIPT ---", fill=(0, 0, 0))
    draw.text((80, 90), "STORE: TECH MEGASTORE SDN BHD", fill=(20, 20, 20))
    draw.text((80, 120), "ADDRESS: 42 ACADEMIC BOULEVARD, KYIV", fill=(40, 40, 40))
    draw.text((80, 150), "DATE: 27/08/2026 16:30", fill=(40, 40, 40))
    draw.line([(50, 180), (550, 180)], fill=(100, 100, 100), width=1)

    # Line items
    items = [
        ("1. Qwen2-VL-2B Compute Token", "45.00"),
        ("2. LoRA Modal Projector Module", "120.00"),
        ("3. Geometry-Aware Regularizer", "85.50"),
        ("4. Synthetic Degradation Suite", "30.00"),
    ]
    y = 210
    for name, price in items:
        draw.text((80, y), name, fill=(30, 30, 30))
        draw.text((450, y), f"${price}", fill=(30, 30, 30))
        y += 40

    draw.line([(50, 390), (550, 390)], fill=(100, 100, 100), width=1)
    draw.text((80, 420), "SUBTOTAL:", fill=(30, 30, 30))
    draw.text((450, 420), "$280.50", fill=(30, 30, 30))
    draw.text((80, 450), "TAX (6%):", fill=(30, 30, 30))
    draw.text((450, 450), "$16.83", fill=(30, 30, 30))
    draw.text((80, 490), "TOTAL AMOUNT:", fill=(0, 0, 0))
    draw.text((450, 490), "$297.33", fill=(0, 0, 0))

    # Barcode representation (deterministic RNG)
    rng = np.random.RandomState(seed)
    for x in range(120, 480, 6):
        draw.line([(x, 560), (x, 620)], fill=(0, 0, 0), width=int(rng.choice([1, 2, 4])))
    draw.text((210, 640), "*DOC-AI-DEG-2026*", fill=(50, 50, 50))
    draw.text((150, 710), "THANK YOU FOR YOUR RESEARCH!", fill=(80, 80, 80))

    return img


def create_grounded_synthetic_sample(seed: int = 42) -> Tuple[Image.Image, Dict[str, str], Dict[str, List[int]]]:
    """
    Creates a synthetic receipt image alongside exact matching ground truth target JSON
    and bounding boxes in standardized Qwen2-VL format [ymin, xmin, ymax, xmax] in [0, 1000).
    """
    img = create_synthetic_document_sample(seed=seed)
    target_json = {
        "company": "TECH MEGASTORE SDN BHD",
        "address": "42 ACADEMIC BOULEVARD, KYIV",
        "date": "27/08/2026",
        "total": "297.33"
    }
    # Normalized [ymin, xmin, ymax, xmax] in [0, 1000)
    grounding_bboxes = {
        "company": [106, 125, 135, 500],
        "address": [144, 125, 170, 567],
        "date": [181, 125, 206, 400],
        "total": [606, 740, 635, 870]
    }
    return img, target_json, grounding_bboxes


def generate_degradation_grid(
    image: Optional[Union[Image.Image, str]] = None,
    output_path: str = "results/degradation_comparison_grid.png",
    seed: int = 42
) -> str:
    """
    Generates a 2x3 grid displaying levels L0 through L5 side by side.
    Saves figure at 300 DPI for publication.
    """
    if image is None:
        pil_img = create_synthetic_document_sample()
    elif isinstance(image, str):
        pil_img = Image.open(image).convert("RGB")
    else:
        pil_img = image

    levels = [
        (DegradationLevel.L0, "L0: Clean Baseline (Original)"),
        (DegradationLevel.L1, "L1: Slight Perturbation (Tilt & Blur)"),
        (DegradationLevel.L2, "L2: Optical Blur (Motion & Defocus)"),
        (DegradationLevel.L3, "L3: Geometric Crumple (Elastic & Warp)"),
        (DegradationLevel.L4, "L4: Photometric Fading (Contrast & Shadows)"),
        (DegradationLevel.L5, "L5: Combined Severe (Elastic + Defocus + Noise + Shadow)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 12), dpi=300)
    axes = axes.flatten()

    for idx, (level, title) in enumerate(levels):
        degraded = apply_degradation(pil_img, level=level, seed=seed)
        axes[idx].imshow(degraded)
        axes[idx].set_title(title, fontsize=11, fontweight="bold", pad=8)
        axes[idx].axis("off")

    plt.suptitle(
        "Controlled Synthetic Document Degradation Scale (L0 - L5)\n"
        "Master's Thesis Research Benchmark Suite",
        fontsize=14,
        fontweight="bold",
        y=0.98
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


if __name__ == "__main__":
    out_file = generate_degradation_grid()
    print(f"Degradation grid successfully saved to: {out_file}")
