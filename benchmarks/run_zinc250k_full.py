#!/usr/bin/env python3
"""Full-Scale ZINC250K (249,455 molecules) SELFIES Generator + CFG Guidance Sweep.

Addresses the subsampled-ZINC250K limitation from Wave 1:
  1. Trains a 6-layer (embed_dim=256, n_heads=8) SELFIES Transformer on the FULL
     ZINC250K training split (~199,564 molecules) using mixed-precision AMP + cosine LR.
  2. Sweeps Classifier-Free Guidance scale g in {0.0, 0.5, 1.0, 1.5, 2.0} across
     1,000 generated molecules per setting to quantify the Pareto trade-off between
     distribution fidelity (FCD, FCD_proxy, Mean QED) and target property alignment
     (QED Pearson r, QED MAE, Hit Rate +/-0.10).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from chemvision.core.reproducibility import set_global_seed
from chemvision.data.zinc250k import load_zinc250k, zinc250k_splits
from chemvision.eval.moses_metrics import compute_moses_metrics
from chemvision.generation.selfies_gen import (
    _BOS,
    _EOS,
    _PAD,
    SELFIESGenConfig,
    SELFIESGenerator,
    _SELFIESTransformer,
    build_vocabulary,
    smiles_to_selfies_tokens,
)


def evaluate_alignment(gen_smiles: list[str | None], tgt_props: np.ndarray) -> dict[str, float]:
    from rdkit import Chem
    from rdkit.Chem import QED, Descriptors

    pred_qed, tgt_qed, pred_logp, tgt_logp = [], [], [], []
    for s, row in zip(gen_smiles, tgt_props):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        pred_logp.append(float(Descriptors.MolLogP(m)))
        tgt_logp.append(float(row[0]))
        pred_qed.append(float(QED.qed(m)))
        tgt_qed.append(float(row[1]))
    if len(pred_qed) < 3:
        return {
            "qed_mae": float("nan"),
            "qed_pearson": float("nan"),
            "qed_hit_rate": 0.0,
            "logp_mae": float("nan"),
            "logp_pearson": float("nan"),
        }
    pq, tq = np.asarray(pred_qed), np.asarray(tgt_qed)
    pl, tl = np.asarray(pred_logp), np.asarray(tgt_logp)
    rq, _ = pearsonr(pq, tq)
    rl, _ = pearsonr(pl, tl)
    return {
        "qed_mae": round(float(np.mean(np.abs(pq - tq))), 4),
        "qed_pearson": round(float(rq), 4),
        "qed_hit_rate": round(float(np.mean(np.abs(pq - tq) < 0.10)), 4),
        "logp_mae": round(float(np.mean(np.abs(pl - tl))), 4),
        "logp_pearson": round(float(rl), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full ZINC250K AMP training + CFG sweep.")
    parser.add_argument("--max_molecules", type=int, default=250000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--n_gen", type=int, default=1000)
    args = parser.parse_args()

    set_global_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(
        f"[run_zinc250k_full] Device={dev} | AMP={use_amp} ({amp_dtype}) | max={args.max_molecules}"
    )

    smiles_all, props_all = load_zinc250k(max_molecules=args.max_molecules)
    splits = zinc250k_splits(smiles_all, props_all, seed=42)
    train_smiles, train_props = splits["train"]
    test_smiles, test_props = splits["test"]
    print(f"  Full ZINC250K splits: train={len(train_smiles)}, test={len(test_smiles)}")

    cfg = SELFIESGenConfig(
        cond_dim=train_props.shape[1],  # [LogP, QED, SAS]
        embed_dim=256,
        n_heads=8,
        n_layers=6,
        max_len=96,
        dropout=0.1,
        learning_rate=4e-4,
        prop_loss_weight=0.15,
        guidance_scale=1.0,
        cfg_drop_prob=0.1,
        seed=42,
    )
    gen = SELFIESGenerator(cfg)
    t_tok = time.perf_counter()
    gen.vocab = build_vocabulary(train_smiles, max_vocab=250)
    gen.inv_vocab = {v: k for k, v in gen.vocab.items()}
    pad_id, bos_id, eos_id = gen.vocab[_PAD], gen.vocab[_BOS], gen.vocab[_EOS]

    sequences: list[list[int]] = []
    valid_props: list[np.ndarray] = []
    for smi, pv in zip(train_smiles, train_props):
        toks = smiles_to_selfies_tokens(smi)
        if toks is None:
            continue
        ids = [bos_id] + [gen.vocab.get(t, pad_id) for t in toks] + [eos_id]
        if len(ids) > cfg.max_len:
            ids = ids[: cfg.max_len]
        ids += [pad_id] * (cfg.max_len - len(ids))
        sequences.append(ids)
        valid_props.append(pv)
    tok_sec = time.perf_counter() - t_tok
    print(
        f"  Tokenized {len(sequences)}/{len(train_smiles)} molecules in {tok_sec:.1f}s "
        f"(vocab_size={len(gen.vocab)})"
    )

    tokens_tensor = torch.tensor(sequences, dtype=torch.long, device=dev)
    gen._cond_mean = np.mean(valid_props, axis=0)
    gen._cond_std = np.std(valid_props, axis=0) + 1e-8
    props_norm = (np.asarray(valid_props, dtype=np.float32) - gen._cond_mean) / gen._cond_std
    cond_tensor = torch.tensor(props_norm, dtype=torch.float32, device=dev)

    gen.model = _SELFIESTransformer(len(gen.vocab), cfg).to(dev)
    n_params = sum(p.numel() for p in gen.model.parameters())
    print(f"  Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(gen.model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=2e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    loss_history: list[float] = []
    prop_loss_history: list[float] = []
    t_train = time.perf_counter()
    gen.model.train()

    for epoch in range(args.epochs):
        perm = torch.randperm(len(tokens_tensor), device=dev)
        ep_ce, ep_pr, nb = 0.0, 0.0, 0
        for s in range(0, len(tokens_tensor), args.batch_size):
            idx = perm[s : s + args.batch_size]
            toks = tokens_tensor[idx]
            cond_orig = cond_tensor[idx]
            drop_mask = (torch.rand(cond_orig.size(0), 1, device=dev) < cfg.cfg_drop_prob).float()
            cond = cond_orig * (1.0 - drop_mask)

            inp, tgt = toks[:, :-1], toks[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, prop_pred = gen.model(inp, cond)
                ce_loss = F.cross_entropy(
                    logits.reshape(-1, len(gen.vocab)),
                    tgt.reshape(-1),
                    ignore_index=pad_id,
                )
                pr_loss = F.mse_loss(prop_pred, cond_orig)
                total_loss = ce_loss + cfg.prop_loss_weight * pr_loss

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(gen.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_ce += ce_loss.item()
            ep_pr += pr_loss.item()
            nb += 1

        scheduler.step()
        avg_ce = ep_ce / max(nb, 1)
        avg_pr = ep_pr / max(nb, 1)
        loss_history.append(round(avg_ce, 4))
        prop_loss_history.append(round(avg_pr, 4))
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(
                f"  Epoch {epoch:2d}/{args.epochs} | ce_loss={avg_ce:.4f} | "
                f"prop_loss={avg_pr:.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    train_sec = time.perf_counter() - t_train
    ckpt_path = REPO_ROOT / "checkpoints" / "selfies_gen_full250k.pt"
    gen.save(ckpt_path)
    print(f"  Saved full-250K checkpoint ({n_params:,} params) -> {ckpt_path} in {train_sec:.1f}s")

    # Guidance scale Pareto sweep across 1,000 test targets
    rng = np.random.RandomState(42)
    n_targets = min(args.n_gen, len(test_props))
    t_idx = rng.choice(len(test_props), n_targets, replace=False)
    targets = test_props[t_idx]
    train_ref_sample = train_smiles[:25000]

    sweep_results: dict[str, dict[str, float]] = {}
    for gs in [0.0, 0.5, 1.0, 1.5, 2.0]:
        t_g = time.perf_counter()
        gen_out = gen.generate(
            targets,
            n_per_target=1,
            temperature=0.85,
            top_p=0.92,
            guidance_scale=gs,
        )
        gen_sec = time.perf_counter() - t_g
        gen_smi = [g.smiles for g in gen_out]
        moses = compute_moses_metrics(gen_smi, train_ref_sample)
        align = evaluate_alignment(gen_smi, targets)
        key = f"cfg_{gs:.1f}"
        sweep_results[key] = {
            "guidance_scale": gs,
            "validity": round(moses.validity, 4),
            "uniqueness": round(moses.uniqueness, 4),
            "novelty": round(moses.novelty, 4),
            "int_div_1": round(moses.int_div_1, 4),
            "scaffold_diversity": round(moses.scaffold_diversity, 4),
            "fcd": round(moses.fcd, 4),
            "fcd_proxy": round(moses.fcd_proxy, 4),
            "qed_mean": round(moses.qed_mean, 4),
            "mw_mean": round(moses.mw_mean, 2),
            **align,
            "gen_time_s": round(gen_sec, 2),
        }
        print(f"  [CFG={gs:.1f}] {sweep_results[key]}", flush=True)

    payload = {
        "training": {
            "dataset": "zinc250k_full",
            "n_total_loaded": len(smiles_all),
            "n_train_valid": len(sequences),
            "n_test": len(test_smiles),
            "vocab_size": len(gen.vocab),
            "n_parameters": n_params,
            "embed_dim": cfg.embed_dim,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "final_ce_loss": loss_history[-1],
            "final_prop_loss": prop_loss_history[-1],
            "loss_history": loss_history,
            "train_time_s": round(train_sec, 1),
            "device": str(dev),
        },
        "cfg_guidance_sweep": sweep_results,
    }
    out_json = REPO_ROOT / "benchmarks" / "results" / "zinc250k_full_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[run_zinc250k_full] Saved full-250K results to {out_json}")


if __name__ == "__main__":
    main()
