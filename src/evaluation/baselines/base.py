"""
Abstract Base Class for Document AI Baselines.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
from PIL import Image


class BaseDocumentExtractor(ABC):
    """Abstract interface for baseline document information extractors."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Returns the identifier name of the baseline model."""
        pass

    @abstractmethod
    def predict(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Extracts structured key-value JSON from document image.
        Returns a Python dictionary representing the parsed fields.
        """
        pass

    def predict_batch(
        self,
        images: List[Image.Image],
        prompts: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Batched inference with sequential fallback."""
        results = []
        for idx, img in enumerate(images):
            p = prompts[idx] if prompts and idx < len(prompts) else None
            results.append(self.predict(img, prompt=p))
        return results

    def unload_model(self) -> None:
        """Unloads model weights from memory and clears CUDA cache."""
        pass
