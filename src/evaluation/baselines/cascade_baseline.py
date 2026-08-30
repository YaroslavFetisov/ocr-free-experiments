"""
Baseline 1: Cascade Pipeline (EasyOCR / PaddleOCR + Rule-based Information Extraction).
Represents the traditional two-stage document processing architecture.
Subject to error propagation under visual perturbations (L1 - L5).
"""

import re
from typing import Dict, Any, Optional, List
from PIL import Image
import numpy as np
from .base import BaseDocumentExtractor
from ..metrics import extract_json_from_response

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from paddleocr import PaddleOCR
    _PADDLEOCR_AVAILABLE = True
except ImportError:
    _PADDLEOCR_AVAILABLE = False

try:
    import easyocr
    _EASYOCR_AVAILABLE = True
except ImportError:
    _EASYOCR_AVAILABLE = False


class CascadeOCRExtractor(BaseDocumentExtractor):
    """
    Two-stage cascade extractor (Classic OCR + Rule-based IE parser):
    1. Optical Character Recognition (OCR) step via EasyOCR (PyTorch/CUDA) or PaddleOCR
    2. Rule/regex entity extraction step
    """

    def __init__(self, use_gpu: bool = True, lang: str = "en"):
        self._model_name = "Cascade-EasyOCR-RuleBased"
        self.use_gpu = use_gpu and _TORCH_AVAILABLE and torch.cuda.is_available()
        self.lang = lang
        self.ocr_engine = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def load_engine(self):
        """Lazy initializer for OCR engine."""
        if self.ocr_engine is None:
            if _PADDLEOCR_AVAILABLE:
                self.ocr_engine = ("paddle", PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False))
            elif _EASYOCR_AVAILABLE:
                self.ocr_engine = ("easyocr", easyocr.Reader(["en"], gpu=self.use_gpu))
            else:
                raise RuntimeError("No OCR engine (EasyOCR or PaddleOCR) is available in environment.")

    def _parse_entities_from_raw_ocr_lines(self, lines: List[str]) -> Dict[str, str]:

        """Heuristic rule & regex entity parser for SROIE receipts."""
        company = ""
        date = ""
        address_parts = []
        total = ""

        # Regex patterns
        date_pattern = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b")
        total_pattern = re.compile(r"(?:TOTAL|AMOUNT|BAL|NET|PAYABLE|GRAND TOTAL)[\s:.]*([$€£]?\s*\d+[.,]\d{2})", re.IGNORECASE)
        price_fallback = re.compile(r"\b\d+[.,]\d{2}\b")
        
        # Meta tags to ignore as company names
        ignore_as_company = {
            "copy", "tax invoice", "invoice", "cash receipt", "receipt", "official receipt",
            "welcome", "welcome to", "simplified tax invoice", "credit note", "original", "duplicate"
        }
        
        # Address indicators
        address_keywords = [
            "jalan", "street", "road", "ave", "block", "no.", "no ", "taman", "lorong", "flr",
            "floor", "selangor", "johor", "klang", "alam", "penang", "kuala lumpur", "permas",
            "bandar", "seri", "batu", "petaling", "masai", "shah alam", "bukit", "damansara"
        ]

        cleaned_lines = [l.strip() for l in lines if l.strip()]

        # 1. Company candidate search (prefer lines with company indicators e.g. SDN BHD, or top non-meta line)
        for idx, line in enumerate(cleaned_lines[:5]):
            low = line.lower()
            if low in ignore_as_company or len(line) < 3:
                continue
            if any(term in low for term in ["sdn", "bhd", "enterprise", "restaurant", "marketing", "mart", "trading", "cafe", "store", "station", "stationery", "holding"]):
                company = line
                break
        
        if not company and cleaned_lines:
            for line in cleaned_lines[:4]:
                low = line.lower()
                if low not in ignore_as_company and len(line) >= 3 and not date_pattern.search(line) and not total_pattern.search(line):
                    company = line
                    break

        # 2. Date and Total matches
        for line in cleaned_lines:
            if not date:
                d_match = date_pattern.search(line)
                if d_match:
                    date = d_match.group(1)

            if not total:
                t_match = total_pattern.search(line)
                if t_match:
                    total = t_match.group(1).replace("$", "").strip()
                elif "TOTAL" in line.upper():
                    p_match = price_fallback.search(line)
                    if p_match:
                        total = p_match.group(0)

        # 3. Address extraction (exclude phone/fax/gst metadata)
        for line in cleaned_lines:
            low = line.lower()
            if line == company:
                continue
            if any(k in low for k in address_keywords):
                # Clean trailing phone/fax tags from address lines
                cleaned_addr_line = re.sub(r"(?:tel|fax|gst|reg\s*no)[\s:.\d\-/]+.*$", "", line, flags=re.IGNORECASE).strip(" ;,:")
                if cleaned_addr_line:
                    address_parts.append(cleaned_addr_line)

        # 4. Total fallback from bottom up if still empty
        if not total:
            for line in reversed(cleaned_lines):
                p_match = price_fallback.search(line)
                if p_match:
                    total = p_match.group(0)
                    break

        return {
            "company": company,
            "date": date,
            "address": ", ".join(address_parts) if address_parts else "",
            "total": total
        }


    def predict(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Runs real OCR on image and parses entities.
        """
        if self.ocr_engine is None:
            self.load_engine()

        np_img = np.array(image.convert("RGB"))
        engine_type, engine = self.ocr_engine
        ocr_lines = []

        if engine_type == "paddle":
            ocr_result = engine.ocr(np_img, cls=True)
            if ocr_result and ocr_result[0]:
                for line_item in ocr_result[0]:
                    if len(line_item) >= 2 and len(line_item[1]) >= 1:
                        ocr_lines.append(str(line_item[1][0]))
        elif engine_type == "easyocr":
            ocr_result = engine.readtext(np_img)
            for item in ocr_result:
                if len(item) >= 2:
                    ocr_lines.append(str(item[1]))

        return self._parse_entities_from_raw_ocr_lines(ocr_lines)

    def unload_model(self) -> None:
        """Unloads OCR engine and releases PyTorch/CUDA detector and recognizer tensors."""
        if self.ocr_engine is not None:
            engine_type, engine = self.ocr_engine
            if engine_type == "easyocr":
                if hasattr(engine, "detector"):
                    del engine.detector
                if hasattr(engine, "recognizer"):
                    del engine.recognizer
            del engine
            self.ocr_engine = None
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()


# Backward compatibility alias
CascadePaddleOCRExtractor = CascadeOCRExtractor


