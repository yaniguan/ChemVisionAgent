#!/usr/bin/env python3
"""Build a multi-domain, image-disjoint scientific VQA dataset for VLM LoRA training.

Domains generated:
  1. crystal_structure : Multi-view ASE crystal projections + lattice/density/Bravais QA
  2. spectroscopy      : Cu K-alpha TiO2 XRD diffractograms + phase/Scherrer grain-size QA
  3. molecular_diagram : RDKit 2D molecular depictions + formula/ring/Lipinski/MW QA

Splits are strictly disjoint by image file (80% train / 10% val / 10% test) so no
figure ever appears across train and evaluation splits.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from chemvision.data.schema import ImageDomain, ImageRecord
from chemvision.data.synthetic import ParsedStructure, SyntheticGenerator
from chemvision.data.synthetic_generator import XRDImageGenerator


def _build_crystal_records(img_dir: Path, seed: int = 42) -> list[ImageRecord]:
    from ase.build import bulk

    img_dir.mkdir(parents=True, exist_ok=True)
    gen = SyntheticGenerator(seed=seed)

    prototypes = [
        ("Cu", "fcc", 3.615, None),
        ("Ag", "fcc", 4.085, None),
        ("Au", "fcc", 4.078, None),
        ("Al", "fcc", 4.050, None),
        ("Ni", "fcc", 3.524, None),
        ("Pt", "fcc", 3.924, None),
        ("Pd", "fcc", 3.890, None),
        ("Fe", "bcc", 2.866, None),
        ("W", "bcc", 3.165, None),
        ("Mo", "bcc", 3.147, None),
        ("Cr", "bcc", 2.910, None),
        ("V", "bcc", 3.030, None),
        ("Si", "diamond", 5.431, None),
        ("Ge", "diamond", 5.658, None),
        ("C", "diamond", 3.567, None),
        ("NaCl", "rocksalt", 5.640, None),
        ("MgO", "rocksalt", 4.212, None),
        ("LiF", "rocksalt", 4.026, None),
        ("TiN", "rocksalt", 4.242, None),
        ("GaAs", "zincblende", 5.653, None),
        ("ZnS", "zincblende", 5.409, None),
        ("Ti", "hcp", 2.951, 4.686),
        ("Mg", "hcp", 3.209, 5.211),
        ("Zn", "hcp", 2.665, 4.947),
    ]

    records: list[ImageRecord] = []
    idx = 0
    for formula, crystal, a_val, c_val in prototypes:
        for supercell_tag, rep in [("prim", (1, 1, 1)), ("sc2", (2, 2, 1))]:
            kwargs: dict[str, object] = {"crystalstructure": crystal, "a": a_val, "cubic": True}
            if crystal == "hcp":
                kwargs = {"crystalstructure": "hcp", "a": a_val, "c": c_val}
            atoms = bulk(formula, **kwargs) * rep
            stem = f"cryst_{formula}_{crystal}_{supercell_tag}"
            ps = ParsedStructure(
                atoms=atoms,
                source_format="vasp",
                source_path=img_dir / f"{stem}.vasp",
                total_energy=-3.85 * len(atoms),
            )
            png_path = gen._render_structure(ps, img_dir)
            qa_pairs = gen._generate_qa_pairs(ps, n_per_difficulty=2)
            for qa in qa_pairs:
                idx += 1
                records.append(
                    ImageRecord(
                        id=f"crystal_{idx:04d}",
                        image_path=png_path,
                        domain=ImageDomain.CRYSTAL_STRUCTURE,
                        question=qa.question,
                        answer=qa.answer,
                        difficulty=qa.difficulty,
                        source="synthetic_ase_crystal",
                        metadata={"formula": ps.chemical_formula, "crystal": crystal},
                    )
                )
    return records


def _build_xrd_records(img_dir: Path, seed: int = 42) -> list[ImageRecord]:
    img_dir.mkdir(parents=True, exist_ok=True)
    temperatures = [float(t) for t in range(180, 781, 15)]  # 41 temperatures
    records: list[ImageRecord] = []
    idx = 0

    for series_idx, t_trans in enumerate([480.0, 520.0]):
        sub_dir = img_dir / f"series_{series_idx}"
        xrd_gen = XRDImageGenerator(seed=seed + series_idx, transition_temp=t_trans)
        samples = xrd_gen.generate_temperature_series(temperatures, output_dir=sub_dir, dpi=110)
        for sample in samples:
            assert sample.image_path is not None
            qa_items: list[tuple[str, str, str]] = [
                (
                    "What is the dominant TiO2 polymorph phase shown in this XRD pattern?",
                    sample.dominant_phase,
                    "easy",
                ),
                (
                    "At what annealing temperature (in °C) was this TiO2 XRD pattern recorded?",
                    f"{sample.temperature_c:.0f} °C",
                    "easy",
                ),
                (
                    "What is the estimated Scherrer crystallite size D (in nm) reported for this XRD diffractogram?",
                    f"{sample.grain_size_nm:.1f} nm",
                    "medium",
                ),
                (
                    "Does this XRD pattern show predominantly anatase (main peak near 25.3°) or rutile (main peak near 27.5°)?",
                    "anatase" if sample.anatase_fraction >= 0.5 else "rutile",
                    "hard",
                ),
            ]
            for q, a, diff in qa_items:
                idx += 1
                records.append(
                    ImageRecord(
                        id=f"xrd_{idx:04d}",
                        image_path=sample.image_path,
                        domain=ImageDomain.SPECTROSCOPY,
                        question=q,
                        answer=a,
                        difficulty=diff,  # type: ignore[arg-type]
                        source="synthetic_xrd",
                        metadata={
                            "temperature_c": sample.temperature_c,
                            "grain_size_nm": round(sample.grain_size_nm, 2),
                            "dominant_phase": sample.dominant_phase,
                        },
                    )
                )
    return records


def _build_molecular_records(
    img_dir: Path, n_molecules: int = 80, seed: int = 42
) -> list[ImageRecord]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Draw, Lipinski, rdMolDescriptors

    from chemvision.data.zinc250k import load_zinc250k

    img_dir.mkdir(parents=True, exist_ok=True)
    smiles_list, _ = load_zinc250k(max_molecules=n_molecules * 2)

    records: list[ImageRecord] = []
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(smiles_list))
    kept = 0
    idx = 0

    for m_idx in perm:
        if kept >= n_molecules:
            break
        smi = smiles_list[int(m_idx)]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        kept += 1
        png_path = (img_dir / f"mol_{kept:04d}.png").resolve()
        pil_img = Draw.MolToImage(mol, size=(384, 384), legend=f"Compound #{kept}")
        pil_img.save(png_path)

        formula = rdMolDescriptors.CalcMolFormula(mol)
        n_rings = int(rdMolDescriptors.CalcNumRings(mol))
        n_arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        heavy = int(mol.GetNumHeavyAtoms())
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        ro5_ok = (mw <= 500.0) and (logp <= 5.0) and (hbd <= 5) and (hba <= 10)

        qa_items: list[tuple[str, str, str]] = [
            (
                "How many total rings are present in this 2D molecular structure?",
                str(n_rings),
                "easy",
            ),
            (
                "How many aromatic rings does this molecule contain?",
                str(n_arom),
                "medium",
            ),
            (
                "How many heavy (non-hydrogen) atoms are shown in this molecular graph?",
                str(heavy),
                "medium",
            ),
            (
                "Does this molecule satisfy Lipinski's Rule of Five (yes or no)?",
                "yes" if ro5_ok else "no",
                "hard",
            ),
        ]
        for q, a, diff in qa_items:
            idx += 1
            records.append(
                ImageRecord(
                    id=f"mol_{idx:04d}",
                    image_path=png_path,
                    domain=ImageDomain.MOLECULAR_DIAGRAM,
                    question=q,
                    answer=a,
                    difficulty=diff,  # type: ignore[arg-type]
                    source="zinc250k_rdkit_2d",
                    metadata={"smiles": smi, "formula": formula, "mw": round(mw, 2)},
                )
            )
    return records


def split_by_image(
    records: list[ImageRecord],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[ImageRecord]]:
    """Split records into train/val/test grouped by unique image_path (zero image leakage)."""
    by_domain_images: dict[str, list[Path]] = {}
    img_to_records: dict[Path, list[ImageRecord]] = {}
    for rec in records:
        img_to_records.setdefault(rec.image_path, []).append(rec)
        dom = str(rec.domain)
        if rec.image_path not in by_domain_images.setdefault(dom, []):
            by_domain_images[dom].append(rec.image_path)

    rng = random.Random(seed)
    splits: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    for _dom, imgs in sorted(by_domain_images.items()):
        imgs_shuf = imgs.copy()
        rng.shuffle(imgs_shuf)
        n = len(imgs_shuf)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        for p in imgs_shuf[:n_train]:
            splits["train"].extend(img_to_records[p])
        for p in imgs_shuf[n_train : n_train + n_val]:
            splits["val"].extend(img_to_records[p])
        for p in imgs_shuf[n_train + n_val :]:
            splits["test"].extend(img_to_records[p])

    for split_recs in splits.values():
        rng.shuffle(split_recs)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-domain VLM VQA dataset.")
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--n_molecules", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir: Path = args.output_dir.resolve()
    images_root = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build_vlm_dataset] Generating multi-domain figures under {images_root} ...")
    crystal_recs = _build_crystal_records(images_root / "crystal", seed=args.seed)
    print(f"  Crystal records   : {len(crystal_recs)}")
    xrd_recs = _build_xrd_records(images_root / "xrd", seed=args.seed)
    print(f"  XRD records       : {len(xrd_recs)}")
    mol_recs = _build_molecular_records(
        images_root / "molecular", n_molecules=args.n_molecules, seed=args.seed
    )
    print(f"  Molecular records : {len(mol_recs)}")

    all_records = crystal_recs + xrd_recs + mol_recs
    splits = split_by_image(all_records, seed=args.seed)

    # Verify zero image overlap
    train_imgs = {r.image_path for r in splits["train"]}
    val_imgs = {r.image_path for r in splits["val"]}
    test_imgs = {r.image_path for r in splits["test"]}
    assert not (train_imgs & val_imgs), "Image leakage between train and val!"
    assert not (train_imgs & test_imgs), "Image leakage between train and test!"
    assert not (val_imgs & test_imgs), "Image leakage between val and test!"

    for split_name, split_recs in splits.items():
        jsonl_file = out_dir / f"{split_name}.jsonl"
        with open(jsonl_file, "w", encoding="utf-8") as fh:
            for r in split_recs:
                fh.write(r.model_dump_json() + "\n")
        print(
            f"  Wrote {split_name:5s}: {len(split_recs):4d} QA records "
            f"across {len({r.image_path for r in split_recs}):3d} disjoint images -> {jsonl_file}"
        )


if __name__ == "__main__":
    main()
