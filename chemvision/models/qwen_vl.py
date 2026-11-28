"""Wrapper for the Qwen-VL / Qwen2-VL family of vision-language models."""

from __future__ import annotations

from typing import Any

from PIL.Image import Image

from chemvision.models.base import BaseVisionModel
from chemvision.models.config import ModelConfig


class QwenVLWrapper(BaseVisionModel):
    """HuggingFace-based wrapper for Qwen2-VL / Qwen-VL-Chat models.

    Example
    -------
    >>> cfg = ModelConfig(model_name_or_path="Qwen/Qwen2-VL-7B-Instruct")
    >>> model = QwenVLWrapper(cfg)
    >>> model.load()
    >>> answer = model.generate(image, "What functional groups are present?")
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        """Load Qwen2-VL weights and processor from the HuggingFace hub."""
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required. Install with: pip install transformers torch"
            ) from exc

        cfg = self.config
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(cfg.dtype, torch.bfloat16)
        attn_impl = "flash_attention_2" if cfg.use_flash_attention else "eager"

        self._model = AutoModelForVision2Seq.from_pretrained(
            cfg.model_name_or_path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        ).to(cfg.device)
        self._processor = AutoProcessor.from_pretrained(
            cfg.model_name_or_path,
            trust_remote_code=True,
        )
        self._model.eval()
        self._loaded = True

    def generate(self, image: Image, prompt: str) -> str:
        """Run Qwen2-VL inference and return the decoded text response."""
        if not self._loaded or self._model is None or self._processor is None:
            raise RuntimeError("Call load() before generate().")

        import torch

        messages = self._build_messages(image, prompt)
        text_prompt = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[text_prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.temperature > 0.0,
            )

        input_len = inputs["input_ids"].shape[-1]
        new_tokens = output_ids[0, input_len:]
        return str(self._processor.decode(new_tokens, skip_special_tokens=True)).strip()

    def _build_messages(self, image: Image, prompt: str) -> list[dict[str, Any]]:
        """Construct the chat-template message list expected by Qwen2-VL."""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
