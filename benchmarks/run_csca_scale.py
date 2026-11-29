#!/usr/bin/env python3
"""Large-Scale CSCA & GIN-CSCA Contrastive Retrieval Benchmark on ZINC250K.

Scales cross-modal Property <-> Structure alignment from 200 molecules to 50,000
ZINC250K molecules with a 2,000-molecule held-out retrieval gallery (random R@1 = 0.05%).

Compares:
  1. Random Projection
  2. PCA (linear unsupervised)
  3. MLP Autoencoder (nonlinear unsupervised)
  4. ECFP4-CSCA (2048-d Morgan FP <-> 6-d RDKit properties, symmetric InfoNCE)
  5. GIN-CSCA (end-to-end Graph Isomorphism Network <-> 6-d properties, symmetric InfoNCE)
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
from sklearn.decomposition import PCA
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from chemvision.core.reproducibility import set_global_seed
from chemvision.data.zinc250k import load_zinc250k, zinc250k_splits
from chemvision.models.csca import CSCAConfig, CSCATrainer
from chemvision.models.gnn import GINEncoder, batch_graphs, smiles_to_graph
from chemvision.models.mol_encoder import MolecularEncoder


def compute_6d_props(smiles_list: list[str]) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import QED as QED_mod
    from rdkit.Chem import Descriptors, Lipinski

    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            rows.append(
                [
                    Descriptors.MolWt(mol),
                    Descriptors.MolLogP(mol),
                    Descriptors.TPSA(mol),
                    float(Lipinski.NumHDonors(mol)),
                    float(Lipinski.NumHAcceptors(mol)),
                    QED_mod.qed(mol),
                ]
            )
        else:
            rows.append([0.0] * 6)
    return np.asarray(rows, dtype=np.float32)


def retrieval_metrics(
    query_emb: np.ndarray, db_emb: np.ndarray, ks: tuple[int, ...] = (1, 5, 10, 50)
) -> dict[str, float]:
    q = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-9)
    d = db_emb / (np.linalg.norm(db_emb, axis=1, keepdims=True) + 1e-9)
    sim = q @ d.T
    ranks = np.argsort(-sim, axis=1)
    n = len(q)
    gt = np.arange(n)[:, None]
    pos = np.argmax(ranks == gt, axis=1)  # 0-indexed rank of true match
    out = {f"R@{k}": round(float(np.mean(pos < k)), 4) for k in ks}
    out["MRR"] = round(float(np.mean(1.0 / (pos + 1.0))), 4)
    out["median_rank"] = float(np.median(pos + 1))
    return out


class GINCSCA(nn.Module):
    """End-to-end Graph Isomorphism Network + Property MLP with symmetric InfoNCE."""

    def __init__(self, prop_dim: int = 6, latent_dim: int = 256) -> None:
        super().__init__()
        self.gin = GINEncoder(embed_dim=latent_dim, n_layers=4, dropout=0.1)
        self.prop_enc = nn.Sequential(
            nn.Linear(prop_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, latent_dim),
        )
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / 0.07)))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None,
        props: torch.Tensor,
    ) -> torch.Tensor:
        z_g = F.normalize(self.gin(x, edge_index, batch, edge_attr=edge_attr), dim=-1)
        z_p = F.normalize(self.prop_enc(props), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (z_g @ z_p.T)
        labels = torch.arange(len(props), device=props.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def main() -> None:
    parser = argparse.ArgumentParser(description="50k ZINC250K CSCA & GIN-CSCA benchmark.")
    parser.add_argument("--n_molecules", type=int, default=50000)
    parser.add_argument("--n_gallery", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    set_global_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[run_csca_scale] Device={dev} | n_molecules={args.n_molecules} | gallery={args.n_gallery}"
    )

    smiles_all, raw_props = load_zinc250k(max_molecules=args.n_molecules)
    splits = zinc250k_splits(smiles_all, raw_props, seed=42)
    train_smi, _ = splits["train"]
    test_smi, _ = splits["test"]
    test_smi = test_smi[: args.n_gallery]

    print(
        f"[run_csca_scale] Computing 6D descriptors & 2048-bit ECFP4 (train={len(train_smi)}, test={len(test_smi)})..."
    )
    props_tr = compute_6d_props(train_smi)
    props_te = compute_6d_props(test_smi)
    p_mean = props_tr.mean(0)
    p_std = props_tr.std(0) + 1e-8
    props_tr_n = (props_tr - p_mean) / p_std
    props_te_n = (props_te - p_mean) / p_std

    mol_enc = MolecularEncoder()
    fps_tr = mol_enc.encode_batch(train_smi)
    fps_te = mol_enc.encode_batch(test_smi)

    results: dict[str, object] = {
        "n_train": len(train_smi),
        "n_gallery": len(test_smi),
        "device": str(dev),
    }

    # 1. Random baseline
    rng = np.random.RandomState(42)
    rp_fp = rng.randn(2048, 256).astype(np.float32)
    rp_pr = rng.randn(6, 256).astype(np.float32)
    results["random"] = retrieval_metrics(props_te_n @ rp_pr, fps_te @ rp_fp)
    print("  Random      :", results["random"])

    # 2. PCA baseline
    pca_fp = PCA(n_components=6, random_state=42).fit(fps_tr[:10000])
    pca_pr = PCA(n_components=6, random_state=42).fit(props_tr_n)
    results["pca"] = retrieval_metrics(pca_pr.transform(props_te_n), pca_fp.transform(fps_te))
    print("  PCA         :", results["pca"])

    # 3. Autoencoder baseline
    ae_fp = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 2048)).to(dev)
    ae_pr = nn.Sequential(nn.Linear(6, 256), nn.ReLU(), nn.Linear(256, 6)).to(dev)
    opt_ae = torch.optim.AdamW(list(ae_fp.parameters()) + list(ae_pr.parameters()), lr=1e-3)
    t_fp_tr = torch.tensor(fps_tr, device=dev)
    t_pr_tr = torch.tensor(props_tr_n, device=dev)
    for _ in range(25):
        perm = torch.randperm(len(t_fp_tr), device=dev)
        for s in range(0, len(t_fp_tr), 512):
            idx = perm[s : s + 512]
            loss = F.mse_loss(ae_fp(t_fp_tr[idx]), t_fp_tr[idx]) + F.mse_loss(
                ae_pr(t_pr_tr[idx]), t_pr_tr[idx]
            )
            opt_ae.zero_grad()
            loss.backward()
            opt_ae.step()
    with torch.no_grad():
        zf_ae = ae_fp[:2](torch.tensor(fps_te, device=dev)).cpu().numpy()
        zp_ae = ae_pr[:2](torch.tensor(props_te_n, device=dev)).cpu().numpy()
    results["autoencoder"] = retrieval_metrics(zp_ae, zf_ae)
    print("  Autoencoder :", results["autoencoder"])

    # 4. ECFP4-CSCA (256-d latent, 512-d hidden)
    t0 = time.perf_counter()
    csca_cfg = CSCAConfig(
        fp_dim=2048,
        prop_dim=6,
        latent_dim=256,
        hidden_dim=512,
        learning_rate=1e-3,
        seed=42,
    )
    csca_trainer = CSCATrainer(csca_cfg)
    csca_res = csca_trainer.train(
        fps_tr, props_tr, epochs=args.epochs, batch_size=512, patience=15, verbose=True
    )
    csca_sec = time.perf_counter() - t0
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    csca_trainer.save(ckpt_dir / "csca_50k.pt")
    with torch.no_grad():
        zf_csca = (
            csca_trainer.model.encode_fingerprint(torch.tensor(fps_te, device=dev)).cpu().numpy()
        )
        zp_csca = (
            csca_trainer.model.encode_properties(torch.tensor(props_te_n, device=dev)).cpu().numpy()
        )
    results["ecfp4_csca"] = {
        **retrieval_metrics(zp_csca, zf_csca),
        "structure_to_prop": retrieval_metrics(zf_csca, zp_csca),
        "epochs": csca_res.epochs,
        "final_loss": round(csca_res.final_loss, 4),
        "train_time_s": round(csca_sec, 1),
    }
    print("  ECFP4-CSCA  :", results["ecfp4_csca"])

    # 5. End-to-End GIN-CSCA (train on 20k subset of graphs for speed + evaluate on full 2k gallery)
    gin_n = min(20000, len(train_smi))
    print(f"[run_csca_scale] Pre-building molecular graphs for GIN-CSCA (n={gin_n})...")
    tr_graphs = []
    for smi, pv in zip(train_smi[:gin_n], props_tr_n[:gin_n]):
        g = smiles_to_graph(smi)
        if g is not None:
            tr_graphs.append((g, pv))

    t0 = time.perf_counter()
    gin_csca = GINCSCA(prop_dim=6, latent_dim=256).to(dev)
    opt_g = torch.optim.AdamW(gin_csca.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=40)
    rng_g = np.random.RandomState(42)
    final_gin_loss = float("inf")
    gin_csca.train()
    for ep in range(40):
        perm_g = rng_g.permutation(len(tr_graphs))
        ep_l = 0.0
        nb = 0
        for s in range(0, len(perm_g), 256):
            items = [tr_graphs[k] for k in perm_g[s : s + 256]]
            if len(items) < 16:
                continue
            bg = batch_graphs([it[0] for it in items])
            p_b = torch.tensor(np.array([it[1] for it in items], dtype=np.float32), device=dev)
            x = torch.tensor(bg["x"], device=dev)
            ei = torch.tensor(bg["edge_index"], device=dev)
            b = torch.tensor(bg["batch"], device=dev)
            ea = torch.tensor(bg["edge_attr"], device=dev) if bg["edge_attr"].size > 0 else None
            loss = gin_csca(x, ei, b, ea, p_b)
            opt_g.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gin_csca.parameters(), 1.0)
            opt_g.step()
            ep_l += loss.item()
            nb += 1
        sched_g.step()
        final_gin_loss = ep_l / max(nb, 1)
    gin_sec = time.perf_counter() - t0
    torch.save(gin_csca.state_dict(), ckpt_dir / "gin_csca_50k.pt")

    gin_csca.eval()
    with torch.no_grad():
        zg_te = gin_csca.gin.encode_smiles_batch(test_smi)
        zp_gin = (
            F.normalize(gin_csca.prop_enc(torch.tensor(props_te_n, device=dev)), dim=-1)
            .cpu()
            .numpy()
        )
    results["gin_csca"] = {
        **retrieval_metrics(zp_gin, zg_te),
        "structure_to_prop": retrieval_metrics(zg_te, zp_gin),
        "n_graph_train": len(tr_graphs),
        "epochs": 40,
        "final_loss": round(final_gin_loss, 4),
        "train_time_s": round(gin_sec, 1),
    }
    print("  GIN-CSCA    :", results["gin_csca"])

    out_path = REPO_ROOT / "benchmarks" / "results" / "csca_scale_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[run_csca_scale] Saved to {out_path}")


if __name__ == "__main__":
    main()
