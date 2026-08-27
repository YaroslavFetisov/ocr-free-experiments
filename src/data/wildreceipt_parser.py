"""
WildReceipt Dataset Parser.
Supports in-the-wild receipt dataset parsing with normalized bounding boxes.
"""

import os
import json
from typing import List, Dict, Any, Optional
from PIL import Image
from .schemas import DocumentSample, BoundingBox
from .sroie_parser import sanitize_text


class WildReceiptParser:
    """
    Parser for WildReceipt dataset (real-world photos of receipts with diverse angles and lighting).
    """

    TARGET_FIELDS = [
        "Store_Name",
        "Date",
        "Time",
        "Total",
        "Subtotal",
        "Tax",
        "Item_Name",
        "Item_Price",
    ]

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir

    def parse_sample_from_dict(
        self,
        sample_id: str,
        image: Image.Image,
        annotations: List[Dict[str, Any]],
        image_path: Optional[str] = None
    ) -> DocumentSample:
        """
        Parses WildReceipt annotation entries (box + text + label_id/label_name) into DocumentSample.
        """
        img_w, img_h = image.size

        target_json: Dict[str, Any] = {}
        grounding_bboxes: Dict[str, List[int]] = {}

        # Group text and boxes by label
        label_texts: Dict[str, List[str]] = {}
        label_boxes: Dict[str, List[List[float]]] = {}

        for ann in annotations:
            label_name = ann.get("label_name") or ann.get("label") or f"field_{ann.get('label_id', 0)}"
            text = sanitize_text(ann.get("text", ""))
            box = ann.get("box", [])  # [x1, y1, x2, y2] or 8-point polygon

            if text:
                if label_name not in label_texts:
                    label_texts[label_name] = []
                    label_boxes[label_name] = []
                label_texts[label_name].append(text)
                if len(box) == 4:
                    label_boxes[label_name].append(box)
                elif len(box) == 8:
                    xs = box[0::2]
                    ys = box[1::2]
                    label_boxes[label_name].append([min(xs), min(ys), max(xs), max(ys)])

        for label, texts in label_texts.items():
            target_json[label] = " ".join(texts)
            boxes = label_boxes.get(label, [])
            if boxes:
                min_x = min(b[0] for b in boxes)
                min_y = min(b[1] for b in boxes)
                max_x = max(b[2] for b in boxes)
                max_y = max(b[3] for b in boxes)
                norm_box = BoundingBox.from_xyxy_absolute(min_x, min_y, max_x, max_y, img_w, img_h)
                grounding_bboxes[label] = norm_box.to_list()
            else:
                grounding_bboxes[label] = [0, 0, 0, 0]

        return DocumentSample(
            id=str(sample_id),
            image_path=image_path,
            target_json=target_json,
            grounding_bboxes=grounding_bboxes,
            task_name="wildreceipt_in_the_wild_extraction"
        )

    def parse_from_jsonl(self, jsonl_path: str, img_dir: str, limit: Optional[int] = None) -> List[DocumentSample]:
        """
        Parses WildReceipt standard JSON Lines format (e.g. wildreceipt_test.txt / .jsonl).
        """
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"WildReceipt JSONL file not found: {jsonl_path}")

        samples: List[DocumentSample] = []
        with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if limit and idx >= limit:
                    break
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except Exception:
                    continue

                file_name = data.get("file_name", f"sample_{idx}.jpg")
                img_path = os.path.join(img_dir, file_name)
                if not os.path.exists(img_path):
                    continue

                try:
                    image = Image.open(img_path).convert("RGB")
                except Exception:
                    continue

                annotations = data.get("annotations", [])
                sample = self.parse_sample_from_dict(
                    sample_id=os.path.splitext(file_name)[0],
                    image=image,
                    annotations=annotations,
                    image_path=img_path
                )
                samples.append(sample)

        return samples
