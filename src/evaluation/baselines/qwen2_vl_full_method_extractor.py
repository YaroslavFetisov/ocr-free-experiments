"""
Full Method and Ablation B Extractors for Document AI Benchmarking.
- Ablation B: Qwen2-VL Standard LoRA + Geometry-Aware Loss (Qwen2VLGeoLossExtractor)
- Full Method: Qwen2-VL Targeted Cross-Modal LoRA + Geometry-Aware Loss (Qwen2VLFullMethodExtractor)
"""

import os
from typing import Dict, Any, Optional, List
from PIL import Image
from .base import BaseDocumentExtractor
from ..metrics import extract_json_from_response

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False


class Qwen2VLGeoLossExtractor(BaseDocumentExtractor):
    """
    Ablation B Extractor: Qwen2-VL with Standard LoRA + Geometry-Aware Loss.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
        adapter_path: Optional[str] = "results/checkpoints/qwen2_vl_ablation_b_geoloss",
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        self._model_name = "Qwen2-VL-2B-AblationB-GeoLoss"
        self.model_name_or_path = model_name_or_path
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.device = device or ("cuda" if _TORCH_AVAILABLE and torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def load_model(self):
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers and peft are required.")
        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name_or_path,
                min_pixels=65536,
                max_pixels=589824
            )
            if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
                self.processor.tokenizer.padding_side = "right"

            quant_kwargs = {}
            if self.load_in_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig
                quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16
                )

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                # This line was missing here and present in the other three extractors,
                # so Ablation B ran its inference on a different attention kernel from
                # the models it is measured against. The four exist to be compared; a
                # difference between them that is not the adapter is a confound.
                attn_implementation="sdpa" if torch.cuda.is_available() else None,
                **quant_kwargs
            )
            if self.adapter_path:
                safetensors_file = os.path.join(self.adapter_path, "adapter_model.safetensors")
                bin_file = os.path.join(self.adapter_path, "adapter_model.bin")
                if not (os.path.exists(safetensors_file) or os.path.exists(bin_file)):
                    raise FileNotFoundError(
                        f"Ablation B (GeoLoss) adapter weights ('adapter_model.safetensors') not found at '{self.adapter_path}'. "
                        f"Please run Ablation B training (python src/models/train_full_method.py --output_dir results/checkpoints/qwen2_vl_ablation_b_geoloss) first!"
                    )
                self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            self.model.eval()
            self.model.config.use_cache = True

    def predict(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, Any]:
        if getattr(self, "_load_failed", False):
            raise RuntimeError(f"Cannot run predict: model failed to load previously ({getattr(self, '_load_error', 'Unknown')})")

        if self.model is None:
            try:
                self.load_model()
            except Exception as e:
                self._load_failed = True
                self._load_error = str(e)
                raise RuntimeError(f"Failed to load Qwen2-VL GeoLoss model: {e}") from e

        default_prompt = (
            "You are an expert OCR-free Document AI engine. Analyze the provided document image and "
            'extract the structured information strictly as a valid JSON object containing the keys: ["company", "date", "address", "total"].'
        )
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt or default_prompt}]}
        ]
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], images=[image.convert("RGB")], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                eos_token_id=[151645, 151643]
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        response_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        del inputs, generated_ids, generated_ids_trimmed
        return extract_json_from_response(response_text)

    def unload_model(self) -> None:
        """Completely tears down model weights, Accelerate hooks, and frees CUDA memory."""
        if self.model is not None:
            try:
                from accelerate.hooks import remove_hook_from_module
                for module in self.model.modules():
                    remove_hook_from_module(module, recurse=False)
            except Exception:
                pass
            if hasattr(self.model, "unload"):
                try:
                    self.model = self.model.unload()
                except Exception:
                    pass
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()


class Qwen2VLFullMethodExtractor(BaseDocumentExtractor):
    """
    Full Proposed Method Extractor (Novelty 1: Cross-Modal LoRA + Novelty 2: Geometry-Aware Loss).
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
        adapter_path: Optional[str] = "results/checkpoints/qwen2_vl_full_method_geoloss",
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        self._model_name = "Qwen2-VL-2B-FullMethod-CrossModalGeoLoss"
        self.model_name_or_path = model_name_or_path
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.device = device or ("cuda" if _TORCH_AVAILABLE and torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def load_model(self):
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers and peft are required.")
        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name_or_path,
                min_pixels=65536,
                max_pixels=589824
            )
            if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
                self.processor.tokenizer.padding_side = "right"

            quant_kwargs = {}
            if self.load_in_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig
                quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16
                )

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                attn_implementation="sdpa" if torch.cuda.is_available() else None,
                **quant_kwargs
            )
            if self.adapter_path:
                safetensors_file = os.path.join(self.adapter_path, "adapter_model.safetensors")
                bin_file = os.path.join(self.adapter_path, "adapter_model.bin")
                if not (os.path.exists(safetensors_file) or os.path.exists(bin_file)):
                    raise FileNotFoundError(
                        f"Proposed Full Method adapter weights ('adapter_model.safetensors') not found at '{self.adapter_path}'. "
                        f"Please run full method training (Stage 5 / Notebook 02) first!"
                    )
                self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            self.model.eval()
            self.model.config.use_cache = True

    def predict(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, Any]:
        if getattr(self, "_load_failed", False):
            raise RuntimeError(f"Cannot run predict: model failed to load previously ({getattr(self, '_load_error', 'Unknown')})")

        if self.model is None:
            try:
                self.load_model()
            except Exception as e:
                self._load_failed = True
                self._load_error = str(e)
                raise RuntimeError(f"Failed to load Qwen2-VL Full Method model: {e}") from e

        default_prompt = (
            "You are an expert OCR-free Document AI engine. Analyze the provided document image and "
            'extract the structured information strictly as a valid JSON object containing the keys: ["company", "date", "address", "total"].'
        )
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt or default_prompt}]}
        ]
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], images=[image.convert("RGB")], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                eos_token_id=[151645, 151643]
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        response_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        del inputs, generated_ids, generated_ids_trimmed
        return extract_json_from_response(response_text)

    def unload_model(self) -> None:
        """Completely tears down model weights, Accelerate hooks, and frees CUDA memory."""
        if self.model is not None:
            try:
                from accelerate.hooks import remove_hook_from_module
                for module in self.model.modules():
                    remove_hook_from_module(module, recurse=False)
            except Exception:
                pass
            if hasattr(self.model, "unload"):
                try:
                    self.model = self.model.unload()
                except Exception:
                    pass
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()

