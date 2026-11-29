#!/usr/bin/env python3
"""Run real VLM CapabilityMatrix (domain x difficulty) & DegradationTester on GPU.

Compares Zero-Shot Qwen2-VL-2B-Instruct vs ChemVision LoRA-adapted Qwen2-VL-2B-Instruct:
  1. Domain x Difficulty (easy / medium / hard) accuracy matrix
  2. 5-axis image degradation robustness curve (noise, blur, JPEG, low-res, contrast)

Outputs JSON receipt to benchmarks/results/vlm_capability_audit.json and heatmap PNG.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_lora_vlm import score_prediction


def _predict_single(model: Any, processor: Any, pil_img: Any, question: str, device: str) -> str:
    import torch

    user_msg = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "Answer the following scientific figure question concisely "
                        f"and accurately.\n{question}"
                    ),
                },
            ],
        }
    ]
    prompt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
    inputs = processor(images=[pil_img.convert("RGB")], text=[prompt], return_tensors="pt").to(
        device
    )
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    trimmed = gen_ids[0, inputs["input_ids"].shape[1] :]
    return str(processor.decode(trimmed, skip_special_tokens=True).strip())


def run_matrix_and_degradation(
    model: Any,
    processor: Any,
    records: list[Any],
    deg_subset: list[Any],
    device: str = "cuda",
) -> dict[str, Any]:
    from PIL import Image as PILImage

    from chemvision.audit.degradation import DegradationTester

    model.eval()
    matrix_counts: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    t0 = time.perf_counter()

    for rec in records:
        img = PILImage.open(rec.image_path).convert("RGB")
        pred = _predict_single(model, processor, img, rec.question, device)
        ok = score_prediction(pred, rec.answer)
        dom = str(rec.domain)
        diff = str(rec.difficulty or "medium")
        matrix_counts[dom][diff].append(ok)

    matrix_summary: dict[str, dict[str, float]] = {}
    for dom, diff_map in sorted(matrix_counts.items()):
        matrix_summary[dom] = {}
        all_dom: list[bool] = []
        for diff in ("easy", "medium", "hard"):
            vals = diff_map.get(diff, [])
            all_dom.extend(vals)
            matrix_summary[dom][diff] = round(sum(vals) / len(vals), 4) if vals else float("nan")
        matrix_summary[dom]["overall"] = (
            round(sum(all_dom) / len(all_dom), 4) if all_dom else float("nan")
        )

    # 5-axis visual degradation sweep using DegradationTester's exact transforms
    deg_specs = [
        ("gaussian_noise", DegradationTester._apply_gaussian_noise, [0.0, 20.0, 50.0, 80.0]),
        ("jpeg_compression", DegradationTester._apply_jpeg_compression, [95.0, 40.0, 15.0, 5.0]),
        ("occlusion", DegradationTester._apply_occlusion, [0.0, 0.15, 0.35, 0.55]),
        ("downsampling", DegradationTester._apply_downsampling, [1.0, 0.5, 0.3, 0.15]),
        ("color_shift", DegradationTester._apply_color_shift, [0.0, 25.0, 50.0, 80.0]),
    ]
    degradation_curves: dict[str, dict[str, float]] = {}

    for dtype, fn, levels in deg_specs:
        degradation_curves[dtype] = {}
        for idx_l, param_val in enumerate(levels):
            hits = 0
            for rec in deg_subset:
                img = PILImage.open(rec.image_path).convert("RGB")
                deg_img = img if idx_l == 0 else fn(img, param_val)
                pred = _predict_single(model, processor, deg_img, rec.question, device)
                hits += int(score_prediction(pred, rec.answer))
            degradation_curves[dtype][f"{param_val:g}"] = round(hits / max(len(deg_subset), 1), 4)

    return {
        "capability_matrix": matrix_summary,
        "degradation_curves": degradation_curves,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoProcessor

    from chemvision.data.schema import ImageRecord

    parser = argparse.ArgumentParser(description="Run VLM capability & degradation audit on GPU.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument(
        "--adapter_dir", type=Path, default=Path("checkpoints/qwen2vl-chemvision-lora")
    )
    parser.add_argument("--test_jsonl", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument(
        "--out_json", type=Path, default=Path("benchmarks/results/vlm_capability_audit.json")
    )
    args = parser.parse_args()

    records = [
        ImageRecord.model_validate_json(line)
        for line in args.test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    deg_subset = records[:24]
    print(
        f"[run_vlm_audit] Auditing {len(records)} held-out records "
        f"(degradation subset={len(deg_subset)})..."
    )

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

    print("[run_vlm_audit] Running Zero-Shot Base VLM Matrix + Degradation Audit ...")
    zero_audit = run_matrix_and_degradation(base, processor, records, deg_subset, device="cuda")

    print("[run_vlm_audit] Running LoRA-Adapted VLM Matrix + Degradation Audit ...")
    lora_model = PeftModel.from_pretrained(base, str(args.adapter_dir)).to("cuda")
    lora_audit = run_matrix_and_degradation(
        lora_model, processor, records, deg_subset, device="cuda"
    )

    out_payload = {
        "base_model": args.base_model,
        "adapter_dir": str(args.adapter_dir),
        "n_test_records": len(records),
        "n_degradation_subset": len(deg_subset),
        "zero_shot": zero_audit,
        "lora_finetuned": lora_audit,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[run_vlm_audit] Saved VLM audit receipt to {args.out_json}")


if __name__ == "__main__":
    main()
