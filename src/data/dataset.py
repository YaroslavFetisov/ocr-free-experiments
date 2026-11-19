"""
PyTorch Dataset and Collator for Multimodal Document AI.
Integrates Qwen2-VL dynamic resolution budgeting and on-the-fly or static synthetic degradation.
"""

import os
from typing import List, Dict, Any, Optional, Union
from PIL import Image

import random

try:
    import torch
    from torch.utils.data import Dataset
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    class Dataset:  # type: ignore
        """Fallback Dataset class when PyTorch is not yet installed."""
        pass

from .schemas import DocumentSample
from ..augmentations.degradations import (
    apply_degradation, apply_clean_jitter, apply_reading_prefilter, DegradationLevel,
    apply_degradation_with_boxes, apply_clean_jitter_with_boxes)


class MultimodalDocumentDataset(Dataset):
    """
    Unified Dataset for SROIE, FUNSD, and synthetic benchmark samples.
    Supports controlled synthetic degradation (L0-L5) and dynamic image budgeting.
    """

    def __init__(
        self,
        samples: List[DocumentSample],
        degradation_level: Optional[Union[DegradationLevel, str]] = None,
        apply_prefilter: bool = True,
        prefilter_sigma: float = 1.0,
        processor: Optional[Any] = None,
        max_pixels: int = 589824,  # 768 * 768
        min_pixels: int = 65536,   # 256 * 256
        seed: int = 42,
        transform_boxes: bool = False
    ):
        self.samples = samples
        self.degradation_level = degradation_level
        self.apply_prefilter = apply_prefilter
        self.prefilter_sigma = prefilter_sigma
        self.processor = processor
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.seed = seed
        # Off by default so runs 1-4 reproduce. On, the field boxes go through the
        # same geometric transform as the image (tests/test_box_aligned_augmentation.py);
        # off, a tilted or crumpled image keeps the boxes of the original scan.
        self.transform_boxes = transform_boxes
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Sets the current training epoch to dynamically vary augmentations while preserving 100% determinism."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, sample: DocumentSample, idx: int) -> Image.Image:
        """Loads genuine image from _pil_image or image_path. Raises ValueError if unavailable."""
        if hasattr(sample, "_pil_image") and sample._pil_image is not None:
            return sample._pil_image.convert("RGB")
        elif sample.image_path and os.path.exists(sample.image_path):
            return Image.open(sample.image_path).convert("RGB")
        else:
            raise ValueError(
                f"Document sample '{sample.id}' does not have a valid _pil_image or accessible image_path."
            )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = self._load_image(sample, idx)
        boxes = sample.grounding_bboxes

        # Apply degradation if requested
        if self.degradation_level is not None:
            if str(self.degradation_level).lower() == "random":
                # Dynamic random online augmentation across realistic distortions L0..L3
                # Guaranteed 100% deterministic reproducibility based on seed, epoch, and sample index
                training_levels = [DegradationLevel.L0, DegradationLevel.L1, DegradationLevel.L2, DegradationLevel.L3]
                item_seed = (int(self.seed) * 1000003 + int(self.epoch) * 10007 + int(idx)) & 0x7FFFFFFF
                local_rng = random.Random(item_seed)
                chosen_level = local_rng.choice(training_levels)
                if chosen_level == DegradationLevel.L0:
                    if self.transform_boxes:
                        image, boxes = apply_clean_jitter_with_boxes(image, boxes, seed=item_seed)
                    else:
                        image = apply_clean_jitter(image, seed=item_seed)
                elif self.transform_boxes:
                    image, boxes = apply_degradation_with_boxes(
                        image, boxes, level=chosen_level, seed=item_seed)
                else:
                    image = apply_degradation(image, level=chosen_level, seed=item_seed)
            else:
                chosen_level = self.degradation_level
                item_seed = self.seed + idx
                if self.transform_boxes:
                    image, boxes = apply_degradation_with_boxes(
                        image, boxes, level=chosen_level, seed=item_seed)
                else:
                    image = apply_degradation(image, level=chosen_level, seed=item_seed)

        # Same mild Gaussian prefilter the evaluator applies, in the same position:
        # last step before the image reaches the model, after any degradation. Training on
        # sharp scans while scoring on softened ones would leave a train/test mismatch, and
        # the softening is what keeps Qwen2-VL's vision pathway engaged at all.
        if self.apply_prefilter:
            image = apply_reading_prefilter(image, sigma=self.prefilter_sigma)

        prompt_text = sample.get_prompt_text()
        target_text = sample.get_ground_truth_target_text()

        return {
            "id": sample.id,
            "image": image,
            "prompt_text": prompt_text,
            "target_text": target_text,
            "target_json": sample.target_json,
            "grounding_bboxes": boxes,
            "task_name": sample.task_name
        }


class DocumentDataCollator:
    """
    Data collator for batching and formatting multimodal inputs for Qwen2-VL.
    Properly masks prompt and vision tokens in labels with -100 for autoregressive training.
    """

    def __init__(self, processor: Any, max_length: int = 2048):
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required to use DocumentDataCollator.")
        self.processor = processor
        self.max_length = max_length
        # Ensure right padding for training so label prompt masking starts from index 0
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "right"

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        images = [item["image"] for item in batch]
        prompt_texts = [item["prompt_text"] for item in batch]
        target_texts = [item["target_text"] for item in batch]
        target_jsons = [item["target_json"] for item in batch]
        grounding_bboxes = [item["grounding_bboxes"] for item in batch]
        sample_ids = [item["id"] for item in batch]

        # Construct conversational messages for Qwen2-VL chat template
        conversations = []
        for p, t in zip(prompt_texts, target_texts):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": p}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": t}
                    ]
                }
            ]
            conversations.append(messages)

        # Apply chat template
        texts = [
            self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            for conv in conversations
        ]

        # Process multimodal inputs
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        # Build labels with exact prompt + vision tokens masking (-100)
        labels = inputs["input_ids"].clone()
        
        # Assistant start tokens for Qwen2: [151644, 77091, 198] (<|im_start|>assistant\n)
        # We find the start of the assistant response for each sample and mask everything before it
        assistant_header = [151644, 77091, 198]
        
        for i in range(len(conversations)):
            seq = inputs["input_ids"][i].tolist()
            # Find the position of assistant_header in seq
            target_start_idx = None
            for j in range(len(seq) - len(assistant_header) + 1):
                if seq[j:j + len(assistant_header)] == assistant_header:
                    target_start_idx = j + len(assistant_header)
                    break
            
            if target_start_idx is not None:
                labels[i, :target_start_idx] = -100
            else:
                # Fallback: mask prompt_len if header not matched exactly
                prompt_only_conv = [conversations[i][0]]
                prompt_str = self.processor.apply_chat_template(prompt_only_conv, tokenize=False, add_generation_prompt=True)
                prompt_tokenized = self.processor.tokenizer(prompt_str, return_tensors="pt")
                prompt_len = prompt_tokenized.input_ids.shape[1]
                labels[i, :prompt_len] = -100

        # Replace tokenizer padding token in labels with -100
        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

        inputs["labels"] = labels
        inputs["sample_ids"] = sample_ids
        inputs["target_jsons"] = target_jsons
        inputs["grounding_bboxes"] = grounding_bboxes


        return inputs
