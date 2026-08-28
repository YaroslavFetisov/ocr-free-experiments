"""
SROIE (Scanned Receipts Information Extraction - Task 3) Parser.
Unifies SROIE annotations into standardized DocumentSample format.
"""

import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
from .schemas import DocumentSample, BoundingBox


def sanitize_text(text: str) -> str:
    """Cleans up text, normalizes whitespace and escapes special characters."""
    if not isinstance(text, str):
        return str(text)
    # Normalize multiple spaces and newlines
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned


class SROIEParser:
    """
    Parser for SROIE Task 3 dataset with support for local files and Hugging Face Datasets.
    Target fields: 'company', 'date', 'address', 'total'.
    """

    TARGET_FIELDS = ["company", "date", "address", "total"]

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir

    def _extract_union_box(
        self,
        target_val: str,
        ocr_boxes: List[Dict[str, Any]],
        img_w: int,
        img_h: int
    ) -> Optional[BoundingBox]:
        """
        Finds all OCR tokens contributing to target_val and computes their Union Bounding Box.
        Uses token-level word matching to avoid spurious matches.
        """
        val_clean = target_val.lower().strip()
        if not val_clean:
            return None

        val_words = set(re.findall(r"\w+", val_clean))
        if not val_words:
            return None

        matched_coords: List[Tuple[float, float, float, float]] = []

        for item in ocr_boxes:
            box_text = item.get("text", "").lower().strip()
            if not box_text:
                continue

            box_words = set(re.findall(r"\w+", box_text))
            # Check overlap of word tokens
            if box_words and box_words.issubset(val_words):
                raw_coords = item.get("box", [])
                if len(raw_coords) == 4:
                    matched_coords.append((raw_coords[0], raw_coords[1], raw_coords[2], raw_coords[3]))
                elif len(raw_coords) == 8:
                    xs = raw_coords[0::2]
                    ys = raw_coords[1::2]
                    matched_coords.append((min(xs), min(ys), max(xs), max(ys)))
            elif box_text == val_clean or box_text in val_clean:
                # Exact or full substring match
                raw_coords = item.get("box", [])
                if len(raw_coords) == 4:
                    matched_coords.append((raw_coords[0], raw_coords[1], raw_coords[2], raw_coords[3]))
                elif len(raw_coords) == 8:
                    xs = raw_coords[0::2]
                    ys = raw_coords[1::2]
                    matched_coords.append((min(xs), min(ys), max(xs), max(ys)))

        if matched_coords:
            union_xmin = min(c[0] for c in matched_coords)
            union_ymin = min(c[1] for c in matched_coords)
            union_xmax = max(c[2] for c in matched_coords)
            union_ymax = max(c[3] for c in matched_coords)
            return BoundingBox.from_xyxy_absolute(union_xmin, union_ymin, union_xmax, union_ymax, img_w, img_h)

        return None

    def parse_sample_from_dict(
        self,
        sample_id: str,
        image: Image.Image,
        key_value_dict: Dict[str, Any],
        ocr_boxes: Optional[List[Dict[str, Any]]] = None,
        image_path: Optional[str] = None
    ) -> DocumentSample:
        """
        Parses a single SROIE sample into DocumentSample with normalized coordinates.
        """
        img_w, img_h = image.size

        # 1. Clean and normalize target JSON
        clean_target = {}
        for key in self.TARGET_FIELDS:
            raw_val = key_value_dict.get(key, "")
            clean_target[key] = sanitize_text(raw_val)

        # 2. Extract grounding bounding boxes (Union of all matching OCR boxes)
        grounding_bboxes: Dict[str, List[int]] = {}

        if ocr_boxes:
            for key in self.TARGET_FIELDS:
                val = clean_target[key]
                best_box = self._extract_union_box(val, ocr_boxes, img_w, img_h)
                if best_box:
                    grounding_bboxes[key] = best_box.to_list()
                else:
                    grounding_bboxes[key] = [0, 0, 0, 0]
        else:
            for key in self.TARGET_FIELDS:
                grounding_bboxes[key] = [0, 0, 0, 0]

        return DocumentSample(
            id=str(sample_id),
            image_path=image_path,
            target_json=clean_target,
            grounding_bboxes=grounding_bboxes,
            task_name="sroie_receipt_extraction"
        )

    def _cache_image_to_disk(self, img: Image.Image, sample_id: str, split: str) -> str:
        """Caches image to local disk to prevent multi-gigabyte RAM bloat during dataset loading."""
        cache_dir = os.path.join(self.data_dir or "data/cache_sroie", split)
        os.makedirs(cache_dir, exist_ok=True)
        img_path = os.path.join(cache_dir, f"{sample_id}.jpg")
        if not os.path.exists(img_path):
            # Scale high-res scans down to max 1024px to conserve disk and PCIe transfer time
            if max(img.size) > 1024:
                scale = 1024.0 / max(img.size)
                img_to_save = img.resize(
                    (int(round(img.size[0] * scale)), int(round(img.size[1] * scale))),
                    Image.Resampling.LANCZOS
                )
            else:
                img_to_save = img
            img_to_save.convert("RGB").save(img_path, format="JPEG", quality=95)
        return img_path

    def parse_from_huggingface(self, split: str = "train", limit: Optional[int] = None) -> List[DocumentSample]:
        """
        Loads and parses real SROIE dataset using Hugging Face datasets library.
        Uses 'rth/sroie-2019-v2' (626 train / 347 test) and 'arvindrajan92/sroie_document_understanding'.
        """
        from datasets import load_dataset

        dataset_candidates = [
            "rth/sroie-2019-v2",
            "arvindrajan92/sroie_document_understanding",
            "pierreguillou/sroie_task3"
        ]

        hf_data = None
        chosen_candidate = None
        for candidate in dataset_candidates:
            try:
                if candidate == "arvindrajan92/sroie_document_understanding":
                    hf_data = load_dataset(candidate, split="train")
                else:
                    hf_data = load_dataset(candidate, split=split)
                chosen_candidate = candidate
                break
            except Exception:
                continue

        if hf_data is None:
            raise RuntimeError(
                f"Could not automatically load SROIE from Hugging Face candidates. "
                f"Please ensure internet access or provide local directory to parse_from_local()."
            )

        samples: List[DocumentSample] = []

        if chosen_candidate == "rth/sroie-2019-v2":
            for idx, row in enumerate(hf_data):
                if limit and idx >= limit:
                    break

                img = row["image"]
                w, h = img.size
                objects = row.get("objects", {})
                entities = objects.get("entities", {})
                
                target: Dict[str, str] = {
                    "company": sanitize_text(str(entities.get("company", ""))),
                    "date": sanitize_text(str(entities.get("date", ""))),
                    "address": sanitize_text(str(entities.get("address", ""))),
                    "total": sanitize_text(str(entities.get("total", "")))
                }
                
                # Extract word-level bboxes to compute entity bounding boxes
                token_boxes = objects.get("bbox", [])
                token_texts = objects.get("text", [])
                
                bboxes: Dict[str, List[int]] = {k: [0, 0, 0, 0] for k in self.TARGET_FIELDS}
                
                for k, target_val in target.items():
                    if not target_val:
                        continue
                    matched_boxes = []
                    # Find tokens that appear in the target string
                    for t_text, t_box in zip(token_texts, token_boxes):
                        clean_t = sanitize_text(str(t_text))
                        if clean_t and (clean_t in target_val or target_val in clean_t):
                            if len(t_box) == 2 and isinstance(t_box[0], list):
                                xs = t_box[0]
                                ys = t_box[1]
                                matched_boxes.append((min(xs), min(ys), max(xs), max(ys)))
                            elif len(t_box) == 4:
                                matched_boxes.append((t_box[0], t_box[1], t_box[2], t_box[3]))
                                
                    if matched_boxes:
                        min_x = min(b[0] for b in matched_boxes)
                        min_y = min(b[1] for b in matched_boxes)
                        max_x = max(b[2] for b in matched_boxes)
                        max_y = max(b[3] for b in matched_boxes)
                        norm_bbox = BoundingBox.from_xyxy_absolute(min_x, min_y, max_x, max_y, w, h)
                        bboxes[k] = norm_bbox.to_list()

                sample_id = f"sroie_{split}_{idx:04d}"
                cached_img_path = self._cache_image_to_disk(img, sample_id, split)
                doc_sample = DocumentSample(
                    id=sample_id,
                    image_path=cached_img_path,
                    target_json=target,
                    grounding_bboxes=bboxes,
                    task_name="sroie_receipt_extraction"
                )
                samples.append(doc_sample)

        elif chosen_candidate == "arvindrajan92/sroie_document_understanding":
            total_len = len(hf_data)
            split_start = 0 if split == "train" else 500
            split_end = 500 if split == "train" else total_len
            
            sub_data = hf_data.select(range(split_start, split_end))
            for idx, row in enumerate(sub_data):
                if limit and idx >= limit:
                    break

                img = row["image"]
                w, h = img.size
                ocr_items = row.get("ocr", [])
                
                target: Dict[str, str] = {}
                bboxes: Dict[str, List[int]] = {}
                
                for item in ocr_items:
                    label = item.get("label", "")
                    text = item.get("text", "")
                    raw_box = item.get("box", [])
                    
                    if label in self.TARGET_FIELDS and text:
                        clean_val = sanitize_text(text)
                        if label not in target:
                            target[label] = clean_val
                        else:
                            target[label] += " " + clean_val
                            
                        if raw_box:
                            if isinstance(raw_box[0], list):
                                xs = [float(pt[0]) for pt in raw_box]
                                ys = [float(pt[1]) for pt in raw_box]
                            else:
                                xs = [float(x) for x in raw_box[0::2]]
                                ys = [float(y) for y in raw_box[1::2]]
                            xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)
                            bbox = BoundingBox.from_xyxy_absolute(xmin, ymin, xmax, ymax, w, h)
                            
                            if label not in bboxes:
                                bboxes[label] = bbox.to_list()
                            else:
                                prev = bboxes[label]
                                bboxes[label] = [
                                    min(prev[0], bbox.ymin),
                                    min(prev[1], bbox.xmin),
                                    max(prev[2], bbox.ymax),
                                    max(prev[3], bbox.xmax)
                                ]
                                
                for k in self.TARGET_FIELDS:
                    if k not in target:
                        target[k] = ""
                    if k not in bboxes:
                        bboxes[k] = [0, 0, 0, 0]
                        
                sample_id = f"sroie_{split}_{idx:04d}"
                cached_img_path = self._cache_image_to_disk(img, sample_id, split)
                doc_sample = DocumentSample(
                    id=sample_id,
                    image_path=cached_img_path,
                    target_json=target,
                    grounding_bboxes=bboxes,
                    task_name="sroie_receipt_extraction"
                )
                samples.append(doc_sample)
        else:
            for idx, row in enumerate(hf_data):
                if limit and idx >= limit:
                    break

                sample_id = row.get("id", f"sroie_{split}_{idx}")
                image = row["image"]
                
                if "company" in row or "total" in row:
                    kv = {k: row.get(k, "") for k in self.TARGET_FIELDS}
                elif "target" in row and isinstance(row["target"], dict):
                    kv = row["target"]
                elif "annotations" in row:
                    kv = row["annotations"]
                else:
                    kv = {k: "" for k in self.TARGET_FIELDS}

                cached_img_path = self._cache_image_to_disk(image, str(sample_id), split)
                doc_sample = self.parse_sample_from_dict(
                    sample_id=str(sample_id),
                    image=None,
                    key_value_dict=kv,
                    image_path=cached_img_path
                )
                samples.append(doc_sample)

        return samples




    def parse_from_local(self, split_dir: str) -> List[DocumentSample]:
        """
        Parses raw local SROIE directory containing image files and json/txt annotations.
        Expected layout:
            split_dir/
                images/ (or img/)
                entities/ (or key/ or annotations/)
                boxes/ (optional OCR coordinates)
        """
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Local SROIE directory not found: {split_dir}")

        img_dir = os.path.join(split_dir, "images") if os.path.exists(os.path.join(split_dir, "images")) else os.path.join(split_dir, "img")
        if not os.path.exists(img_dir):
            img_dir = split_dir

        key_dir = os.path.join(split_dir, "key") if os.path.exists(os.path.join(split_dir, "key")) else os.path.join(split_dir, "entities")
        box_dir = os.path.join(split_dir, "box") if os.path.exists(os.path.join(split_dir, "box")) else os.path.join(split_dir, "ocr")

        image_files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        image_files.sort()

        samples: List[DocumentSample] = []

        for img_file in image_files:
            base_name = os.path.splitext(img_file)[0]
            img_path = os.path.join(img_dir, img_file)

            try:
                image = Image.open(img_path).convert("RGB")
            except Exception:
                continue

            # Read entity keys
            kv_dict: Dict[str, Any] = {}
            if os.path.exists(key_dir):
                json_key_path = os.path.join(key_dir, f"{base_name}.json")
                txt_key_path = os.path.join(key_dir, f"{base_name}.txt")

                if os.path.exists(json_key_path):
                    with open(json_key_path, "r", encoding="utf-8", errors="ignore") as f:
                        kv_dict = json.load(f)
                elif os.path.exists(txt_key_path):
                    with open(txt_key_path, "r", encoding="utf-8", errors="ignore") as f:
                        try:
                            kv_dict = json.load(f)
                        except Exception:
                            for line in f:
                                if ":" in line:
                                    k, v = line.split(":", 1)
                                    kv_dict[k.strip()] = v.strip()

            # Read OCR boxes if available
            ocr_boxes = []
            if os.path.exists(box_dir):
                box_path = os.path.join(box_dir, f"{base_name}.txt")
                if os.path.exists(box_path):
                    with open(box_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            parts = line.strip().split(",")
                            if len(parts) >= 9:
                                coords = [float(p) for p in parts[:8]]
                                text_val = ",".join(parts[8:])
                                ocr_boxes.append({"box": coords, "text": text_val})

            doc_sample = self.parse_sample_from_dict(
                sample_id=base_name,
                image=image,
                key_value_dict=kv_dict,
                ocr_boxes=ocr_boxes,
                image_path=img_path
            )
            samples.append(doc_sample)

        return samples


