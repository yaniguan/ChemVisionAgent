#!/usr/bin/env python3
"""Evaluate zero-shot base VLM vs LoRA fine-tuned VLM on held-out test.jsonl."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def _extract_first_float(s: str) -> float | None:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def score_prediction(pred: str, truth: str) -> bool:
    """Match exact normalized text, token containment for short labels, or <=3% numeric error."""
    p_norm = _normalize_text(pred)
    t_norm = _normalize_text(truth)
    if not p_norm:
        return False
    if p_norm == t_norm or t_norm in p_norm:
        return True
    t_num = _extract_first_float(t_norm)
    p_num = _extract_first_float(p_norm)
    if t_num is not None and p_num is not None:
        # Integer counts (rings, heavy atoms) require exact match; continuous values allow 3% tol
        if re.fullmatch(r"\d+", t_norm):
            return abs(p_num - t_num) < 1e-6
        tol = max(0.03 * abs(t_num), 0.15)
        return abs(p_num - t_num) <= tol
    return False


def evaluate_model(
    model: Any,
    processor: Any,
    records: list[Any],
    device: str = "cuda",
) -> dict[str, Any]:
    import torch
    from PIL import Image as PILImage

    model.eval()
    correct_total = 0
    by_domain: dict[str, list[bool]] = defaultdict(list)
    samples_out: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for rec in records:
        img = PILImage.open(rec.image_path).convert("RGB")
        user_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            "Answer the following scientific figure question concisely "
                            f"and accurately.\n{rec.question}"
                        ),
                    },
                ],
            }
        ]
        prompt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
        inputs = processor(images=[img], text=[prompt], return_tensors="pt").to(device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        trimmed = gen_ids[0, inputs["input_ids"].shape[1] :]
        pred_str = processor.decode(trimmed, skip_special_tokens=True).strip()

        ok = score_prediction(pred_str, rec.answer)
        correct_total += int(ok)
        dom = str(rec.domain)
        by_domain[dom].append(ok)
        if len(samples_out) < 15:
            samples_out.append(
                {
                    "id": rec.id,
                    "domain": dom,
                    "question": rec.question,
                    "ground_truth": rec.answer,
                    "prediction": pred_str,
                    "correct": ok,
                }
            )

    elapsed = time.perf_counter() - t0
    domain_acc = {
        dom: round(sum(vals) / max(len(vals), 1), 4) for dom, vals in sorted(by_domain.items())
    }
    return {
        "n_test": len(records),
        "accuracy": round(correct_total / max(len(records), 1), 4),
        "domain_accuracy": domain_acc,
        "eval_time_s": round(elapsed, 2),
        "examples": samples_out,
    }


def main() -> None:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoProcessor

    from chemvision.data.schema import ImageRecord

    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA VLM on test.jsonl.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument(
        "--adapter_dir", type=Path, default=Path("checkpoints/qwen2vl-chemvision-lora")
    )
    parser.add_argument("--test_jsonl", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument(
        "--out_json", type=Path, default=Path("benchmarks/results/vlm_lora_results.json")
    )
    args = parser.parse_args()

    records = [
        ImageRecord.model_validate_json(line)
        for line in args.test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[eval_lora_vlm] Loaded {len(records)} held-out test QA records from {args.test_jsonl}")

    proc_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if "qwen" in args.base_model.lower():
        proc_kwargs["min_pixels"] = 128 * 28 * 28
        proc_kwargs["max_pixels"] = 512 * 28 * 28
    processor = AutoProcessor.from_pretrained(args.base_model, **proc_kwargs)

    cls_loader = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
        transformers, "AutoModelForVision2Seq", None
    )
    if cls_loader is None:
        from transformers import AutoModelForCausalLM as cls_loader  # type: ignore[assignment]
    vlm_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    base = cls_loader.from_pretrained(
        args.base_model,
        torch_dtype=vlm_dtype,
        trust_remote_code=True,
    ).to("cuda")

    print("[eval_lora_vlm] Evaluating Zero-Shot Base VLM ...")
    zero_shot = evaluate_model(base, processor, records, device="cuda")
    print(
        f"  Zero-shot accuracy: {zero_shot['accuracy']:.1%} | "
        f"domains={zero_shot['domain_accuracy']}"
    )

    print(f"[eval_lora_vlm] Loading LoRA adapter from {args.adapter_dir} ...")
    lora_model = PeftModel.from_pretrained(base, str(args.adapter_dir)).to("cuda")
    lora_res = evaluate_model(lora_model, processor, records, device="cuda")
    print(
        f"  LoRA-tuned accuracy: {lora_res['accuracy']:.1%} | domains={lora_res['domain_accuracy']}"
    )

    train_metrics_path = args.adapter_dir / "train_metrics.json"
    train_metrics = (
        json.loads(train_metrics_path.read_text(encoding="utf-8"))
        if train_metrics_path.exists()
        else {}
    )

    summary = {
        "base_model": args.base_model,
        "adapter_dir": str(args.adapter_dir),
        "n_test_records": len(records),
        "zero_shot": zero_shot,
        "lora_finetuned": lora_res,
        "accuracy_gain_abs": round(lora_res["accuracy"] - zero_shot["accuracy"], 4),
        "training_summary": {k: v for k, v in train_metrics.items() if k != "log_history"},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval_lora_vlm] Saved VLM evaluation receipt to {args.out_json}")


if __name__ == "__main__":
    main()
