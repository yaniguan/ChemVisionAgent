"""LoRA / QLoRA fine-tuning orchestrator using PEFT + HuggingFace Trainer."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

from chemvision.data.schema import ImageRecord
from chemvision.models.config import PeftConfig


def _wandb_enabled() -> bool:
    """Return True only when wandb is installed and not explicitly disabled."""
    if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return False
    return importlib.util.find_spec("wandb") is not None


class PeftFineTuner:
    """Orchestrate LoRA fine-tuning on a ChemVision dataset split.

    Uses HuggingFace ``Trainer`` with ``peft`` LoRA adapters applied to the
    base VLM (supports ``Qwen2-VL``, ``Qwen2.5-VL``, ``LLaVA-1.6``, and
    standard ``AutoModelForImageTextToText`` / ``AutoModelForCausalLM`` backbones).
    """

    def __init__(self, config: PeftConfig) -> None:
        self.config = config
        self._model: Any = None
        self._processor: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare_model(self) -> Any:
        """Load the base VLM and attach LoRA adapters via PEFT.

        Returns
        -------
        peft.PeftModel
            The LoRA-wrapped model ready for training.
        """
        try:
            import torch
            import transformers
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "peft and transformers are required. "
                "Install with: pip install peft transformers torch"
            ) from exc

        cfg = self.config
        effective_dtype_name = cfg.base_model.dtype
        if (
            effective_dtype_name == "bfloat16"
            and torch.cuda.is_available()
            and not torch.cuda.is_bf16_supported()
        ):
            effective_dtype_name = "float16"
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(effective_dtype_name, torch.bfloat16)

        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": True,
        }
        if (
            cfg.base_model.use_flash_attention
            and importlib.util.find_spec("flash_attn") is not None
        ):
            model_kwargs["attn_implementation"] = "flash_attention_2"

        # Prefer Vision-Language AutoModel classes before falling back to CausalLM
        loader_names = [
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
        ]
        base: Any = None
        last_exc: Exception | None = None
        for attr_name in loader_names:
            cls_loader = getattr(transformers, attr_name, None)
            if cls_loader is None:
                continue
            try:
                base = cls_loader.from_pretrained(
                    cfg.base_model.model_name_or_path,
                    **model_kwargs,
                )
                break
            except (ValueError, OSError) as exc:
                last_exc = exc

        if base is None:
            try:
                base = AutoModelForCausalLM.from_pretrained(
                    cfg.base_model.model_name_or_path,
                    **model_kwargs,
                )
            except Exception as exc:
                if last_exc is not None:
                    raise last_exc from exc
                raise

        if cfg.base_model.device and hasattr(base, "to"):
            base = base.to(cfg.base_model.device)

        # Required so LoRA adapter inputs receive gradients
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self._model = get_peft_model(base, lora_cfg)
        self._model.print_trainable_parameters()

        # Bound Qwen2-VL visual token count so scientific figures fit cleanly in batch memory
        proc_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if "qwen" in cfg.base_model.model_name_or_path.lower():
            proc_kwargs["min_pixels"] = 128 * 28 * 28
            proc_kwargs["max_pixels"] = 512 * 28 * 28

        self._processor = AutoProcessor.from_pretrained(
            cfg.base_model.model_name_or_path,
            **proc_kwargs,
        )
        return self._model

    def prepare_dataset(self, records: list[ImageRecord]) -> Any:
        """Convert a list of :class:`ImageRecord` into a HuggingFace ``Dataset``."""
        try:
            from datasets import Dataset
        except ImportError as exc:
            raise ImportError("datasets is required. Install with: pip install datasets") from exc

        rows = [
            {
                "image_path": str(record.image_path),
                "question": record.question,
                "answer": record.answer,
                "domain": str(record.domain),
            }
            for record in records
        ]
        return Dataset.from_list(rows)

    def train(
        self,
        train_records: list[ImageRecord],
        val_records: list[ImageRecord],
        resume_from_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        """Run the full training loop, save best adapter checkpoint, and return metrics."""
        try:
            import torch
            from transformers import Trainer, TrainingArguments
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            ) from exc

        if self._model is None:
            self.prepare_model()

        train_ds = self.prepare_dataset(train_records)
        val_ds = self.prepare_dataset(val_records)

        cfg = self.config
        use_cuda = torch.cuda.is_available() and cfg.base_model.device.startswith("cuda")
        bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
        use_bf16 = bf16_ok and (cfg.base_model.dtype == "bfloat16")
        use_fp16 = use_cuda and (
            cfg.base_model.dtype == "float16"
            or (cfg.base_model.dtype == "bfloat16" and not bf16_ok)
        )

        per_dev_bs = cfg.per_device_train_batch_size
        grad_accum = cfg.gradient_accumulation_steps
        use_grad_ckpt = False
        if use_cuda:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb < 24.0:
                eff_bs = per_dev_bs * grad_accum
                per_dev_bs = 1
                grad_accum = max(1, eff_bs)
                use_grad_ckpt = True
                if hasattr(self._model, "gradient_checkpointing_enable"):
                    self._model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )

        training_args = TrainingArguments(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=per_dev_bs,
            per_device_eval_batch_size=1 if use_grad_ckpt else per_dev_bs,
            gradient_accumulation_steps=grad_accum,
            learning_rate=cfg.learning_rate,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            report_to=["wandb"] if _wandb_enabled() else ["none"],
            save_strategy="epoch",
            eval_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=use_fp16,
            bf16=use_bf16,
            logging_steps=10,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=self._model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=self._make_collate_fn(),
        )
        baseline_eval = trainer.evaluate()
        train_out = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        final_eval = trainer.evaluate()
        trainer.save_model(cfg.output_dir)
        if self._processor is not None:
            self._processor.save_pretrained(cfg.output_dir)

        metrics_summary: dict[str, Any] = {
            "base_model": cfg.base_model.model_name_or_path,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "num_train_epochs": cfg.num_train_epochs,
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "baseline_eval_loss": float(baseline_eval.get("eval_loss", float("nan"))),
            "final_eval_loss": float(final_eval.get("eval_loss", float("nan"))),
            "train_loss": float(train_out.training_loss),
            "train_runtime_s": float(train_out.metrics.get("train_runtime", 0.0)),
            "train_samples_per_second": float(
                train_out.metrics.get("train_samples_per_second", 0.0)
            ),
            "log_history": trainer.state.log_history,
        }
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_metrics.json").write_text(json.dumps(metrics_summary, indent=2))
        return metrics_summary

    def merge_and_export(self, output_path: str) -> None:
        """Merge LoRA weights into the base model and save."""
        if self._model is None:
            raise RuntimeError("Call train() or prepare_model() before merge_and_export().")
        merged = self._model.merge_and_unload()
        merged.save_pretrained(output_path)
        if self._processor is not None:
            self._processor.save_pretrained(output_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_collate_fn(self) -> Any:
        """Return a multimodal data collator with prompt-prefix label masking."""
        processor = self._processor

        def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
            try:
                from PIL import Image as PILImage
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Pillow is required for image loading.") from exc

            images = []
            full_texts = []
            prompt_texts = []
            has_chat_template = hasattr(processor, "apply_chat_template") and getattr(
                processor, "chat_template", None
            )

            for item in batch:
                img = PILImage.open(item["image_path"]).convert("RGB")
                images.append(img)
                if has_chat_template:
                    user_msg = {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": (
                                    "Answer the following scientific figure question concisely "
                                    f"and accurately.\n{item['question']}"
                                ),
                            },
                        ],
                    }
                    full_msgs = [
                        user_msg,
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": str(item["answer"])}],
                        },
                    ]
                    prompt_texts.append(
                        processor.apply_chat_template(
                            [user_msg], tokenize=False, add_generation_prompt=True
                        )
                    )
                    full_texts.append(
                        processor.apply_chat_template(
                            full_msgs, tokenize=False, add_generation_prompt=False
                        )
                    )
                else:
                    prompt = f"Question: {item['question']}\nAnswer:"
                    prompt_texts.append(prompt)
                    full_texts.append(f"{prompt} {item['answer']}")

            encoding = processor(
                images=images,
                text=full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )
            prompt_enc = processor(
                images=images,
                text=prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )

            labels = encoding["input_ids"].clone()
            tokenizer = getattr(processor, "tokenizer", processor)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            padding_side = getattr(tokenizer, "padding_side", "right")

            # Mask user+image prompt tokens and padding tokens with -100
            for idx in range(labels.size(0)):
                prompt_non_pad = int(prompt_enc["attention_mask"][idx].sum().item())
                if padding_side == "left":
                    full_pad = int((encoding["attention_mask"][idx] == 0).sum().item())
                    labels[idx, : full_pad + prompt_non_pad] = -100
                else:
                    labels[idx, :prompt_non_pad] = -100
                labels[idx, encoding["attention_mask"][idx] == 0] = -100

            if pad_id is not None:
                labels[labels == pad_id] = -100

            encoding["labels"] = labels
            return dict(encoding)

        return collate_fn
