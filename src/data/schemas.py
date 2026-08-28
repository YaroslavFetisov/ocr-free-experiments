"""
Data schemas and type definitions for Multimodal Document AI.
"""

from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel, Field
from PIL import Image


class BoundingBox(BaseModel):
    """
    Standardized bounding box in Qwen2-VL format [ymin, xmin, ymax, xmax]
    scaled to coordinate system [0, 1000), i.e. integer range [0, 999].
    """
    ymin: int = Field(..., ge=0, le=999)
    xmin: int = Field(..., ge=0, le=999)
    ymax: int = Field(..., ge=0, le=999)
    xmax: int = Field(..., ge=0, le=999)

    def to_list(self) -> List[int]:
        return [self.ymin, self.xmin, self.ymax, self.xmax]

    @classmethod
    def from_xyxy_absolute(cls, xmin: float, ymin: float, xmax: float, ymax: float, img_w: int, img_h: int) -> "BoundingBox":
        """Converts absolute [xmin, ymin, xmax, ymax] pixels to normalized [ymin, xmin, ymax, xmax] in [0, 1000)."""
        scale_w = 1000.0 / max(img_w, 1)
        scale_h = 1000.0 / max(img_h, 1)
        
        n_ymin = int(round(max(0.0, min(ymin * scale_h, 999.0))))
        n_xmin = int(round(max(0.0, min(xmin * scale_w, 999.0))))
        n_ymax = int(round(max(0.0, min(ymax * scale_h, 999.0))))
        n_xmax = int(round(max(0.0, min(xmax * scale_w, 999.0))))

        # Ensure valid non-inverted boxes
        if n_ymax < n_ymin:
            n_ymin, n_ymax = n_ymax, n_ymin
        if n_xmax < n_xmin:
            n_xmin, n_xmax = n_xmax, n_xmin

        return cls(ymin=n_ymin, xmin=n_xmin, ymax=n_ymax, xmax=n_xmax)


class DocumentSample(BaseModel):
    """
    Unified multimodal document sample representation across SROIE, FUNSD, and WildReceipt.
    """
    model_config = {"arbitrary_types_allowed": True}

    id: str
    image_path: Optional[str] = None
    image: Optional[Any] = None
    target_json: Dict[str, Any]
    grounding_bboxes: Dict[str, List[int]] = Field(default_factory=dict)
    task_name: str = "document_information_extraction"
    raw_text: Optional[str] = None

    def __init__(self, **data: Any):
        super().__init__(**data)
        if self.image is not None:
            self._pil_image = self.image

    def get_prompt_text(self) -> str:
        """Constructs instruction prompt with expected JSON format."""
        keys = list(self.target_json.keys())
        keys_str = ", ".join([f'"{k}"' for k in keys])
        return (
            f"You are an expert OCR-free Document AI engine. Analyze the provided document image and "
            f"extract the structured information strictly as a valid JSON object containing the keys: [{keys_str}]."
        )

    def get_ground_truth_target_text(self) -> str:
        """Serializes the target JSON into clean formatted JSON string."""
        import json
        return json.dumps(self.target_json, ensure_ascii=False)


class DocumentDatasetSplit(BaseModel):
    split_name: str
    samples: List[DocumentSample] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> DocumentSample:
        return self.samples[idx]
