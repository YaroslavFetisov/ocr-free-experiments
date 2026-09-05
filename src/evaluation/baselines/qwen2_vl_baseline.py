"""
Baseline 3: Modern VLM Baseline (Qwen2-VL-2B-Instruct + Standard Language LoRA).
Standard PEFT baseline where LoRA is attached ONLY to LLM attention projection weights
(q_proj, v_proj, k_proj, o_proj) while visual.merger is completely frozen.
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
    from peft import PeftModel, LoraConfig, get_peft_model
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False


class Qwen2VLStandardLoRAExtractor(BaseDocumentExtractor):
    """
    Standard VLM Baseline: Qwen2-VL-2B with standard language-only LoRA adapter.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
        adapter_path: Optional[str] = "results/checkpoints/qwen2_vl_standard_lora",
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        self._model_name = "Qwen2-VL-2B-StandardLoRA"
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
        """Lazy load Qwen2-VL with optional standard LoRA adapter."""
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers and peft are required for Qwen2-VL baseline.")

        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name_or_path,
                min_pixels=65536,
                max_pixels=589824
            )
            # Ensure right padding for causal generation
            # The None-check was added to the other three extractors and not to this
            # one, so this was the only path that would raise on a processor without a
            # tokenizer instead of skipping the setting.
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
                        f"Adapter weights ('adapter_model.safetensors') not found at '{self.adapter_path}'. "
                        f"Please run baseline training (Stage 2 / Notebook 01) first!"
                    )
                self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            self.model.eval()
            self.model.config.use_cache = True

    def predict(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Runs multimodal inference with Qwen2-VL.
        """
        if getattr(self, "_load_failed", False):
            raise RuntimeError(f"Cannot run predict: model failed to load previously ({getattr(self, '_load_error', 'Unknown')})")

        if self.model is None:
            try:
                self.load_model()
            except Exception as e:
                self._load_failed = True
                self._load_error = str(e)
                raise RuntimeError(f"Failed to load Qwen2-VL baseline model: {e}") from e


        default_prompt = (
            "You are an expert OCR-free Document AI engine. Analyze the provided document image and "
            "extract the structured information strictly as a valid JSON object containing the keys: "
            '["company", "date", "address", "total"].'
        )
        instruction = prompt or default_prompt

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction}
                ]
            }
        ]

        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text_prompt],
            images=[image.convert("RGB")],
            padding=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                eos_token_id=[151645, 151643]
            )

        # Trim prompt tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        response_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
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


class Qwen2VLZeroShotExtractor(Qwen2VLStandardLoRAExtractor):
    """
    Baseline 0: Qwen2-VL-2B-Instruct with NO adapter at all.

    Isolates what the fine-tuning itself contributes: same base weights, same prompt,
    same images and same generation settings as every LoRA variant, only without the
    trained deltas. Without it a low score cannot be attributed -- it is impossible to
    tell an inadequate method from training that actively damaged the base model.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        super().__init__(
            model_name_or_path=model_name_or_path,
            adapter_path=None,
            load_in_4bit=load_in_4bit,
            device=device
        )
        self._model_name = "Qwen2-VL-2B-ZeroShot"
