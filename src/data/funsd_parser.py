"""
FUNSD (Form Understanding in Noisy Scanned Documents) Parser.
Unifies multi-column forms into question-answer key-value pairs with normalized grounding bboxes.
"""

import os
import json
import math
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
from .schemas import DocumentSample, BoundingBox
from .sroie_parser import sanitize_text


class FUNSDParser:
    """
    Parser for FUNSD form dataset. Converts raw token/block annotations
    into structured question-answer pairs with normalized coordinates in [0, 1000).
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir

    def _compute_distance(self, box1: List[float], box2: List[float]) -> float:
        """Computes Euclidean distance between centers of two boxes."""
        c1_x = (box1[0] + box1[2]) / 2.0
        c1_y = (box1[1] + box1[3]) / 2.0
        c2_x = (box2[0] + box2[2]) / 2.0
        c2_y = (box2[1] + box2[3]) / 2.0
        return math.hypot(c1_x - c2_x, c1_y - c2_y)

    def parse_sample_from_dict(
        self,
        sample_id: str,
        image: Image.Image,
        form_blocks: List[Dict[str, Any]],
        image_path: Optional[str] = None
    ) -> DocumentSample:
        """
        Parses block annotations of a single FUNSD form into paired question-answer structure.
        """
        img_w, img_h = image.size

        # Group blocks by id
        blocks_by_id = {b.get("id"): b for b in form_blocks if "id" in b}

        qa_pairs: Dict[str, str] = {}
        grounding_bboxes: Dict[str, List[int]] = {}

        questions = [b for b in form_blocks if b.get("label", "").lower() == "question" and sanitize_text(b.get("text", ""))]
        answers = [b for b in form_blocks if b.get("label", "").lower() == "answer" and sanitize_text(b.get("text", ""))]

        # 1. Try explicit linking first
        for q in questions:
            q_text = sanitize_text(q.get("text", ""))
            linking = q.get("linking", [])
            q_box = q.get("box", [0, 0, 0, 0])

            linked_answers = []
            ans_boxes = []

            for link in linking:
                if len(link) == 2:
                    src, dst = link
                    other_id = dst if src == q.get("id") else src
                    other_block = blocks_by_id.get(other_id)
                    if other_block and other_block.get("label", "").lower() == "answer":
                        ans_text = sanitize_text(other_block.get("text", ""))
                        if ans_text:
                            linked_answers.append(ans_text)
                            if "box" in other_block and len(other_block["box"]) == 4:
                                ans_boxes.append(other_block["box"])

            if linked_answers:
                key_name = q_text[:40].strip()
                ans_str = " ".join(linked_answers)
                qa_pairs[key_name] = ans_str
                if ans_boxes:
                    ab = ans_boxes[0]
                    norm_box = BoundingBox.from_xyxy_absolute(ab[0], ab[1], ab[2], ab[3], img_w, img_h)
                    grounding_bboxes[key_name] = norm_box.to_list()
                elif len(q_box) == 4:
                    norm_box = BoundingBox.from_xyxy_absolute(q_box[0], q_box[1], q_box[2], q_box[3], img_w, img_h)
                    grounding_bboxes[key_name] = norm_box.to_list()

        # 2. If linking was absent/empty, match each question to the nearest answer spatially
        if not qa_pairs and questions and answers:
            used_answer_ids = set()
            for q in questions:
                q_text = sanitize_text(q.get("text", ""))
                q_box = q.get("box", [0, 0, 0, 0])
                if not q_text:
                    continue

                best_ans = None
                best_dist = float("inf")

                for a in answers:
                    a_id = a.get("id")
                    if a_id in used_answer_ids:
                        continue
                    a_box = a.get("box", [0, 0, 0, 0])
                    # Prefer answers that are to the right or below the question
                    if len(q_box) == 4 and len(a_box) == 4:
                        dist = self._compute_distance(q_box, a_box)
                        if dist < best_dist:
                            best_dist = dist
                            best_ans = a

                if best_ans is not None:
                    ans_text = sanitize_text(best_ans.get("text", ""))
                    if ans_text:
                        used_answer_ids.add(best_ans.get("id"))
                        key_name = q_text[:40].strip()
                        qa_pairs[key_name] = ans_text
                        a_box = best_ans.get("box", [0, 0, 0, 0])
                        if len(a_box) == 4:
                            norm_box = BoundingBox.from_xyxy_absolute(a_box[0], a_box[1], a_box[2], a_box[3], img_w, img_h)
                            grounding_bboxes[key_name] = norm_box.to_list()

        # 3. Fallback if no questions/answers could be paired: take top informative blocks
        if not qa_pairs:
            for idx, b in enumerate(form_blocks[:10]):
                text = sanitize_text(b.get("text", ""))
                label = b.get("label", f"field_{idx}")
                box = b.get("box", [0, 0, 0, 0])
                if text:
                    qa_pairs[f"{label}_{idx}"] = text
                    if len(box) == 4:
                        norm_box = BoundingBox.from_xyxy_absolute(box[0], box[1], box[2], box[3], img_w, img_h)
                        grounding_bboxes[f"{label}_{idx}"] = norm_box.to_list()

        return DocumentSample(
            id=str(sample_id),
            image_path=image_path,
            target_json=qa_pairs,
            grounding_bboxes=grounding_bboxes,
            task_name="funsd_form_understanding"
        )

    def parse_from_huggingface(self, split: str = "train", limit: Optional[int] = None) -> List[DocumentSample]:
        """
        Loads FUNSD via Hugging Face datasets and groups token-level NER tags into entities.
        """
        from datasets import load_dataset

        try:
            hf_data = load_dataset("nielsr/funsd", split=split)
        except Exception:
            raise RuntimeError("Could not load nielsr/funsd from Hugging Face Hub.")

        tag_names = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]

        samples: List[DocumentSample] = []
        for idx, row in enumerate(hf_data):
            if limit and idx >= limit:
                break

            sample_id = row.get("id", f"funsd_{split}_{idx}")
            image = row["image"]
            words = row.get("words", [])
            boxes = row.get("bboxes", [])
            ner_tags = row.get("ner_tags", [])

            # Group tokens into entities by BIO tag transitions
            blocks = []
            curr_tokens = []
            curr_boxes = []
            curr_label = None
            curr_id = 0

            for w, b, tag_id in zip(words, boxes, ner_tags):
                tag_str = tag_names[tag_id] if tag_id < len(tag_names) else "O"

                if tag_str.startswith("B-") or (tag_str == "O" and curr_tokens):
                    if curr_tokens and curr_label:
                        min_x = min(bx[0] for bx in curr_boxes)
                        min_y = min(bx[1] for bx in curr_boxes)
                        max_x = max(bx[2] for bx in curr_boxes)
                        max_y = max(bx[3] for bx in curr_boxes)
                        blocks.append({
                            "id": curr_id,
                            "text": " ".join(curr_tokens),
                            "box": [min_x, min_y, max_x, max_y],
                            "label": curr_label,
                            "linking": []
                        })
                        curr_id += 1
                    curr_tokens = [w] if tag_str != "O" else []
                    curr_boxes = [b] if tag_str != "O" else []
                    curr_label = tag_str[2:].lower() if tag_str != "O" else None
                elif tag_str.startswith("I-"):
                    curr_tokens.append(w)
                    curr_boxes.append(b)

            if curr_tokens and curr_label:
                min_x = min(bx[0] for bx in curr_boxes)
                min_y = min(bx[1] for bx in curr_boxes)
                max_x = max(bx[2] for bx in curr_boxes)
                max_y = max(bx[3] for bx in curr_boxes)
                blocks.append({
                    "id": curr_id,
                    "text": " ".join(curr_tokens),
                    "box": [min_x, min_y, max_x, max_y],
                    "label": curr_label,
                    "linking": []
                })

            sample = self.parse_sample_from_dict(
                sample_id=str(sample_id),
                image=image,
                form_blocks=blocks
            )
            samples.append(sample)

        return samples

    def parse_from_local(self, split_dir: str) -> List[DocumentSample]:
        """
        Parses local FUNSD directory containing annotations/ and images/ subfolders.
        """
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Local FUNSD directory not found: {split_dir}")

        img_dir = os.path.join(split_dir, "images")
        ann_dir = os.path.join(split_dir, "annotations")

        if not os.path.exists(img_dir) or not os.path.exists(ann_dir):
            raise ValueError(f"FUNSD directory must contain 'images' and 'annotations': {split_dir}")

        json_files = [f for f in os.listdir(ann_dir) if f.endswith(".json")]
        json_files.sort()

        samples: List[DocumentSample] = []
        for jf in json_files:
            base_name = os.path.splitext(jf)[0]
            ann_path = os.path.join(ann_dir, jf)
            img_path = os.path.join(img_dir, f"{base_name}.png")
            if not os.path.exists(img_path):
                img_path = os.path.join(img_dir, f"{base_name}.jpg")

            if not os.path.exists(img_path):
                continue

            try:
                image = Image.open(img_path).convert("RGB")
                with open(ann_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    form_blocks = data.get("form", [])
            except Exception:
                continue

            sample = self.parse_sample_from_dict(
                sample_id=base_name,
                image=image,
                form_blocks=form_blocks,
                image_path=img_path
            )
            samples.append(sample)

        return samples

    def create_mock_dataset(self, num_samples: int = 149) -> List[DocumentSample]:
        """
        Creates synthetic mock samples for FUNSD QA forms (unit tests and offline exploration).
        """
        mock_samples: List[DocumentSample] = []
        for i in range(num_samples):
            dummy_img = Image.new("RGB", (600, 800), color=(250, 250, 248))
            qa_dict = {
                f"Applicant Name {i + 1}": f"Oleksandr Kovalenko {i + 1}",
                f"Application Date": f"{(i % 28) + 1:02d}/08/2026",
                f"Department / Branch": f"Computer Science & AI Lab #{i % 5 + 1}",
                f"Authorization Status": "APPROVED - STAGE 3"
            }
            bboxes = {
                f"Applicant Name {i + 1}": [120, 100, 150, 600],
                f"Application Date": [180, 100, 210, 450],
                f"Department / Branch": [240, 100, 270, 750],
                f"Authorization Status": [320, 100, 350, 650]
            }
            sample = DocumentSample(
                id=f"funsd_mock_{i:04d}",
                image=dummy_img,
                target_json=qa_dict,
                grounding_bboxes=bboxes,
                task_name="funsd_form_qa_extraction"
            )
            mock_samples.append(sample)
        return mock_samples

