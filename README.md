<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chemvision_mark_dark.svg">
  <img src="assets/chemvision_mark_light.svg" alt="ChemVisionAgent logo" width="88">
</picture>

# ChemVisionAgent

**Turn scientific figures into typed, physics-checked data and valid candidate molecules.**

[![CI](https://github.com/yaniguan/ChemVisionAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/yaniguan/ChemVisionAgent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Typed Skills](https://img.shields.io/badge/typed_skills-9-196e69.svg)](#the-9-composable-skills)
[![Surfaces](https://img.shields.io/badge/surfaces-SDK_%7C_CLI_%7C_FastAPI_%7C_Streamlit-245c9c.svg)](#quickstart)

</div>

## What it does

Prompting a general vision-language model directly on an XRD diffractogram, SEM micrograph, crystal structure, or reaction scheme produces unstructured prose, uncalibrated confidence scores, and frequent crystallographic or valence hallucinations.

**ChemVisionAgent** wraps multimodal perception inside a **four-stage scientific workbench** that connects figure reading to deterministic physical validation and downstream molecular design:

1. **Typed Multimodal Perception (`chemvision.agent`, `chemvision.skills`):** A tool-use ReAct planner dispatches across **9 composable skills** that parse spectroscopy (`XRD`, `Raman`, `XPS`, `IR`/`NMR`), microscopy (`SEM`, `TEM`, `STEM`, `AFM`), crystal lattices, reaction schemes, molecular diagrams, multi-image phase diffs, and figure–caption consistency into validated Pydantic schemas.
2. **Deterministic Physics & Retrieval Guardrails (`chemvision.physics`, `chemvision.retrieval`):** Extracted lattices, Bragg peaks, and SMILES strings are grounded locally against `spglib` space-group / Wyckoff symmetry rules (`#1–230`), Cu Kα Scherrer crystallite sizing ($D = K\lambda / (\beta \cos\theta)$), PubChem PUG-REST cross-checks, and cosine / HNSW fingerprint retrieval.
3. **Capability & Reliability Auditing (`chemvision.audit`, `chemvision.eval`):** A `5 × 3` task-by-difficulty `CapabilityMatrix`, a 5-axis binary-search `DegradationTester` (locating critical noise, blur, JPEG, and zoom failure thresholds), and isotonic / Platt `ConfidenceCalibrator` quantify where a vision backend fails and flag low-confidence steps (`low_confidence_flag`).
4. **Molecular Representation & Inverse Design (`chemvision.models`, `chemvision.generation`):** Extracted or user-supplied scaffolds feed directly into InfoNCE contrastive structure–property retrieval (`CSCA`), `ECFP4` / `GIN` / `SchNet` graph encoders, RDKit + optional `MACE-MP-0` property scoring, multi-objective UCB1 `ParetoMCTS` lead optimization, and a FiLM + classifier-free-guided (`CFG`) `SELFIES` Transformer guaranteeing **100% chemically valid** candidate generation.

### Positioning & Execution Boundary

| Subsystem | Core Modules | External VLM / API Key? | Hardware | Role in Workbench |
|---|---|---|---|---|
| **Figure Perception & ReAct Agent** | `ChemVisionAgent`, `AgentPlanner`, 8 visual skills | **Yes** (`ANTHROPIC_API_KEY` default, or local `LLaVA-1.6` / `InternVL2` / `Qwen2-VL`) | Cloud API (CPU) or local GPU | Multi-step scientific figure extraction into typed Pydantic schemas |
| **Physics & Database Grounding** | `CrystalSymmetryAnalyzer` (`spglib`), `ScherrerAnalyzer`, `PubChemClient`, `MoleculeVectorStore` | **No** (physics & vector search run offline; PubChem uses public REST) | **CPU (`<10 ms`)** | Rejects unphysical lattices, computes crystallite size, grounds structures |
| **Audit & Calibration** | `CapabilityMatrix`, `DegradationTester`, `ConfidenceCalibrator` | **No** (perturbations & calibration fit locally) | **CPU** | Maps visual breakdown envelopes & calibrates raw VLM confidence |
| **Molecular Retrieval & Design** | `CSCAModel`, `GINEncoder`, `SchNetEncoder`, `PropertyPredictor`, `ParetoMCTS`, `SELFIESGenerator` | **No** (`PropertyPredictionSkill` also accepts `smiles=` directly) | **CPU** (optional GPU for `MACE-MP-0` / large training) | Contrastive retrieval, Pareto analogue search, 100%-valid `SELFIES` generation |

> **Scope within the broader scientific stack:** `ChemVisionAgent` is a **multi-figure agentic orchestration, physical verification, and lead-optimization workbench** spanning spectra, microscopy, crystal lattices, and reaction schemes. For dedicated rotation-equivariant single-molecule 2D-to-stereo-SMILES neural OCSR (`C8` steerable CNN + 3D MACE Boltzmann rescue), use **[`ouroboros-ocsr`](https://github.com/yaniguan/ouroboros-ocsr)**.

## Quickstart

Install on Python 3.11+ with `uv` (recommended) or standard `pip` — **no C/C++ or Fortran compiler required on Windows, macOS, or Linux**:

```bash
git clone https://github.com/yaniguan/ChemVisionAgent.git && cd ChemVisionAgent
uv sync --extra dev          # or: pip install -e ".[dev]"
```

### 1. Offline physics, lead optimization & generation (no API key, CPU only)

Every physics solver, cheminformatics encoder, multi-objective optimizer, and `SELFIES` generator runs locally on CPU without credentials:

```python
from chemvision.physics.symmetry import CrystalSymmetryAnalyzer
from chemvision.physics.scherrer import ScherrerAnalyzer
from chemvision.generation.property_predictor import PropertyPredictor
from chemvision.generation.pareto_mcts import Objective, ParetoMCTS

# 1) Hard crystallography & XRD physics checks (spglib + Cu Kα Scherrer)
sym = CrystalSymmetryAnalyzer().analyze(
    lattice=[[3.615, 0, 0], [0, 3.615, 0], [0, 0, 3.615]],
    positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    atomic_numbers=[29, 29, 29, 29],
)
grain_nm = ScherrerAnalyzer().mean_grain_size_nm([(25.28, 0.42), (48.05, 0.51)])
print(sym.summary, f"| Mean TiO2 grain size: {grain_nm:.1f} nm")

# 2) Multi-objective Pareto MCTS analogue search around Aspirin
pred = PropertyPredictor(use_mace=False)
mcts = ParetoMCTS(
    [
        Objective("qed", fn=lambda s: pred.predict(s).qed or 0.0, direction="max"),
        Objective("sa", fn=lambda s: pred.predict(s).sa_score or 10.0, direction="min"),
    ],
    seed=42,
)
front = mcts.search("CC(=O)Oc1ccccc1C(=O)O", n_iterations=60)
print(f"Rank-0 Pareto front: {len(front)} valid analogues | top SMILES: {front[0].smiles}")
```

Train the property-conditioned `SELFIES` Transformer or score generated SMILES directly from the CLI:

```bash
uv run chemvision train --dataset zinc250k --max-molecules 2000 --epochs 20 --output-dir checkpoints/selfies
uv run chemvision evaluate generated_smiles.txt --training train_smiles.txt --output markdown
```

### 2. Multimodal ReAct agent (CLI, Python SDK, FastAPI & Streamlit)

Set `ANTHROPIC_API_KEY` for the default cloud planner/vision backend (or pass a local HuggingFace `ModelConfig` to `LLaVAWrapper` / `QwenVLWrapper` for air-gapped GPU inference):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

# Generate synthetic Cu Kα TiO2 XRD series (200 °C / 400 °C / 600 °C) if needed
uv run python scripts/gen_demo_images.py

# CLI single- or multi-step ReAct reasoning with live Thought/Action/Observation trace
uv run chemvision reason demo_images/xrd_200C.png \
  --question "What crystal phase dominates this XRD pattern, and what are the major peak positions?" \
  --output markdown --verbose

# Interactive 5-workspace Streamlit workbench (Agent, Molecular Lab, Crystal Lab, RAG, Audit)
uv run streamlit run demo/app.py

# FastAPI REST service (OpenAPI docs at http://localhost:8000/docs)
uv run chemvision serve --port 8000
```

Embed the agent in Python with confidence gating and custom skills:

```python
from chemvision import AgentConfig, ChemVisionAgent

agent = ChemVisionAgent(
    AgentConfig(
        confidence_threshold=0.75,  # sets report.low_confidence_flag if any skill < 0.75
        max_steps=8,
        use_extended_thinking=False,
    )
)
report = agent.run(
    question="Compare the TiO2 XRD patterns across 200, 400, and 600 °C and identify the phase transition.",
    image_paths=[
        "demo_images/xrd_200C.png",
        "demo_images/xrd_400C.png",
        "demo_images/xrd_600C.png",
    ],
)
print(report.final_answer)
print("Low-confidence flag:", report.low_confidence_flag, "| Steps:", report.num_steps)
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
  <img src="assets/architecture_light.svg" alt="ChemVisionAgent four-stage pipeline from scientific figures through ReAct skills and physics guardrails to molecular inverse design" width="100%">
</picture>

### The 9 Composable Skills

Every skill inherits from [`BaseSkill`](chemvision/skills/base.py), accepts one or more `PIL.Image` inputs plus typed keyword arguments, and returns a validated [`SkillResult`](chemvision/skills/outputs.py) subclass with per-call confidence tracking:

| # | Planner Tool | Registry Name | Modality | Typed Output Schema | Grounding & Downstream Hook |
|---:|---|---|---|---|---|
| 1 | `extract_spectrum` | `extract_spectrum_data` | XRD, Raman, XPS diffractograms & spectra | `SpectrumData` (`Peak[position, intensity, assignment, fwhm]`, `snr`) | Feeds `(2θ, FWHM)` into `ScherrerAnalyzer` ($D = K\lambda / (\beta \cos\theta)$) |
| 2 | `analyze_structure` | `analyze_structure` | Crystal structure renderings & high-res lattices | `StructureAnalysis` (`LatticeParams`, `symmetry`, `DefectLocation[]`) | Validated by `CrystalSymmetryAnalyzer` (`spglib` space groups `#1–230`) |
| 3 | `analyze_microscopy` | `analyze_microscopy` | SEM, TEM, STEM, AFM, optical micrographs | `MicroscopyAnalysis` (`ScaleBar`, `MorphologyInfo`, `SizeStatistics`) | Scale-bar pixel calibration (`nm_per_pixel`) + distribution classification |
| 4 | `identify_molecule` | `molecular_structure` | 2D skeletal, 3D ball-and-stick, hand-drawn diagrams | `MolecularStructureData` (`smiles`, `iupac_name`, `FunctionalGroup[]`, `StereocenterInfo[]`) | Canonicalized & descriptor-checked via RDKit (`MolecularEncoder`) |
| 5 | `extract_reaction` | `extract_reaction` | Synthesis schemes, conditions tables, retrosyntheses | `ReactionData` (`reaction_type`, `Molecule[role, smiles]`, `ReactionConditions`) | Role-typed reactants/catalysts/products + yield/solvent parsing |
| 6 | `compare_structures` | `compare_structures` | Temperature/time series (`2..N` images) | `StructureComparison` (`DiffRegion[]`, `QuantitativeChange[]`, `trend`) | Side-by-side composite diffing for phase transitions & sintering |
| 7 | `validate_caption` | `validate_figure_caption` | Manuscript figure + caption text | `CaptionValidation` (`consistency_score`, `contradictions[]`) | Catches figure–caption mismatches before synthesis or indexing |
| 8 | `detect_anomaly` | `detect_anomaly` | Coatings, diffraction patterns, micrographs | `AnomalyReport` (`Anomaly[x, y, severity]`, `recommendations[]`) | Normalized `[0, 1]` defect coordinates + severity triage |
| 9 | `predict_properties` | `property_prediction` | Molecular image **or** explicit `smiles=` string | `PropertyPredictionResult` (`PropertyResult`, `OptimisedCandidate[]`) | Chains `PubChemClient` → `MolecularEncoder` → `PropertyPredictor` → `ParetoMCTS` |

Full stage-by-stage data schemas, REST endpoints, LoRA configuration (`configs/lora_train.yaml`), and latency/memory budgets are documented in **[`docs/PIPELINE.md`](docs/PIPELINE.md)**.

## Measured Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results_dark.svg">
  <img src="assets/results_light.svg" alt="Measured ChemVisionAgent benchmark results on ZINC250K molecular generation, CSCA contrastive retrieval, and confidence calibration" width="100%">
</picture>

All numbers below are reproducible from committed benchmark scripts (`benchmarks/run_zinc250k_full.py`, `benchmarks/run_zinc250k.py`, `benchmarks/run_baselines.py`, `benchmarks/run_conditioning_ablation.py`, `benchmarks/run_csca_scale.py`, `benchmarks/run_all.py`, `scripts/train_lora.py`, `scripts/eval_lora_vlm.py`, `scripts/run_vlm_audit.py`) executed on UCLA Hoffman2 GPU nodes and persisted as JSON receipts under [`benchmarks/results/`](benchmarks/results/).

### 1. Conditioned Molecular Generation & Supervised GNN Encoders on Full `ZINC250K` (`249,455` molecules)

Trained on NVIDIA RTX PRO 6000 Blackwell (`6.48M` parameters, `embed_dim=256`, `6` layers, `8` heads, `vocab_size=106`, mixed-precision `AMP`, `25` epochs in `375.9 s`, `final_ce_loss=0.7045`, `final_prop_loss=0.0148`) over the **full `ZINC250K` training split (`n_train = 199,564`)** and evaluated across `n_gen = 1,000` held-out test targets (`FCD_proxy` denotes $\|\mu_{\text{train}} - \mu_{\text{gen}}\|_2$ over `2048`-bit Morgan ECFP4 vectors; lower is closer to the training distribution):

| Method / Guidance Setting | Validity ↑ | Uniqueness ↑ | Novelty ↑ | IntDiv1 ↑ | `FCD_proxy` ↓ | `QED` Pearson $r$ ↑ (`MAE` ↓) | `LogP` Pearson $r$ ↑ (`MAE` ↓) | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Ceiling (0% novel):* `Train Resample` | `100.0%` | `98.4%` | `0.0%` | `0.878` | `0.198` | — | — | [`zinc250k_results.json`](benchmarks/results/zinc250k_results.json) |
| *Baseline:* `SMILES Augmentation` | `100.0%` | `97.4%` | `0.0%` | `0.881` | `0.191` | — | — | [`baseline_results.json`](benchmarks/results/baseline_results.json) |
| *Baseline:* `Random SELFIES` | `100.0%` | `86.9%` | `100.0%` | `0.982` | `3.021` | — | — | [`zinc250k_results.json`](benchmarks/results/zinc250k_results.json) |
| *Baseline:* `BRICS Fragment Recombination` | `100.0%` | `98.1%` | `100.0%` | `0.911` | `1.419` | — | — | [`baseline_results.json`](benchmarks/results/baseline_results.json) |
| *Baseline:* `CharRNN` (2-layer SMILES LSTM, 20 ep) | `79.5%` | `100.0%` | `100.0%` | `0.858` | `0.647` | — | — | [`baseline_results.json`](benchmarks/results/baseline_results.json) |
| **Ours (`Full-250K` `SELFIESGenerator`, `CFG = 0.0`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.877` | `0.619` | `0.641` (**`0.107`**, `60.3%` hit) | `0.874` (`0.575`) | [`zinc250k_full_results.json`](benchmarks/results/zinc250k_full_results.json) |
| **Ours (`Full-250K` `SELFIESGenerator`, `CFG = 0.5`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.889` | **`0.587`** | `0.689` (`0.109`, `58.8%` hit) | `0.906` (**`0.555`**) | [`zinc250k_full_results.json`](benchmarks/results/zinc250k_full_results.json) |
| **Ours (`Full-250K` `SELFIESGenerator`, `CFG = 1.0`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.894` | `0.649` | **`0.733`** (`0.118`, `58.0%` hit) | **`0.912`** (`0.567`) | [`zinc250k_full_results.json`](benchmarks/results/zinc250k_full_results.json) |
| **Ours (`Full-250K` `SELFIESGenerator`, `CFG = 1.5`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.899` | `0.741` | `0.723` (`0.128`, `53.6%` hit) | `0.897` (`0.635`) | [`zinc250k_full_results.json`](benchmarks/results/zinc250k_full_results.json) |
| **Ours (`Full-250K` `SELFIESGenerator`, `CFG = 2.0`)** | **`100.0%`** | `99.2%` | **`100.0%`** | **`0.904`** | `0.834` | `0.727` (`0.141`, `52.3%` hit) | `0.880` (`0.673`) | [`zinc250k_full_results.json`](benchmarks/results/zinc250k_full_results.json) |

- **CFG Pareto Sweet Spot & Throughput:** Scaling from the `21,600`-molecule fast-repro subset (`FCD_proxy = 1.341`, [`zinc250k_results.json`](benchmarks/results/zinc250k_results.json)) to the full `199,564`-molecule split lowers `FCD_proxy` to **`0.587` (`CFG = 0.5`)**, outperforming `CharRNN` (`0.647`) while guaranteeing **`100.0%` validity, `100.0%` uniqueness, and `100.0%` novelty** at `~395 molecules/s` (`2.53 s` per `1,000` molecules). Guidance `CFG ∈ [0.5, 1.0]` maximizes joint distribution fidelity and property alignment (`LogP r = 0.912`, `QED r = 0.733`).
- **Multi-Seed FiLM + Aux + CFG Conditioning Ablation (`4 variants × 3 seeds × 40 epochs`, `n_train = 9,600`, [`conditioning_ablation.json`](benchmarks/results/conditioning_ablation.json)):** All 12 trained models achieve `100.0% ± 0.0%` validity, `100.0% ± 0.0%` uniqueness, and `100.0% ± 0.0%` novelty. Adding classifier-free guidance (`film_aux_cfg`, `scale=1.5`) raises target–generated `QED` Pearson correlation from `0.331 ± 0.092` (`baseline`) to **`0.415 ± 0.067`** (`+25.5%`), while `film_only` achieves `QED MAE = 0.177 ± 0.010`.
- **Supervised GPU Graph Encoders (`chemvision/models/gnn.py`, `n = 5,000` train / `400` test, `30` epochs, [`zinc250k_results.json`](benchmarks/results/zinc250k_results.json)):** Pure-PyTorch `128`-d `GINEncoder` (`10.3 s` GPU train) achieves **`kNN QED MAE = 0.0614`** (`-36.3%` error vs `2048`-bit `Morgan ECFP4` at `0.0964`), and `128`-d `SchNetEncoder` achieves **`0.0714`** (`-25.9%` vs `Morgan ECFP4`).

### 2. Large-Scale Contrastive Retrieval (`CSCA` / `GIN-CSCA`), `ParetoMCTS`, & Confidence Calibration

Measured via `benchmarks/run_csca_scale.py` ([`csca_scale_results.json`](benchmarks/results/csca_scale_results.json)) and `benchmarks/run_all.py` ([`benchmark_results.json`](benchmarks/results/benchmark_results.json)):

| Benchmark Task | Protocol | Baseline(s) | ChemVisionAgent (`Ours`) |
|---|---|---|---|
| **50k `CSCA` / `GIN-CSCA` Retrieval (`2,000`-Mol Gallery)** | `50,000` `ZINC250K` split (`40k` ECFP4 / `20k` molecular graphs ↔ `6`-d RDKit properties, `2,000`-molecule test gallery; random `R@1 = 0.05%`) | Random `R@1=0.0%, R@5=0.2%` (`med=1040.5`) · PCA `R@1=0.0%, R@5=0.05%` · Autoencoder `R@1=0.0%, R@5=0.25%` | **`ECFP4-CSCA`: `R@1 = 56.4%`, `R@5 = 83.3%`, `MRR = 0.683`** · **`GIN-CSCA`: `R@1 = 87.5%` (`1,750×` random), `R@5 = 99.3%`, `R@10 = 99.7%`, `MRR = 0.928`** (`S→P R@1 = 89.6%`) |
| **Small-Scale `CSCA` Retrieval (`20`-Mol Gallery)** | `200`-molecule paired ECFP4 (`2048`-d) ↔ `8`-d RDKit property split (`107` epochs, symmetric InfoNCE, `loss=0.0525`) | Random `R@1=0%, R@5=20%` · PCA `R@1=0%, R@5=25%` · Autoencoder `R@1=5%, R@5=20%` | **`R@1 = 75.0%`**, **`R@5 = 100.0%`**, **`R@10 = 100.0%`** |
| **Multi-Objective Lead Search (`ParetoMCTS`)** | Aspirin seed (`100` UCB1 iterations over `QED ↑`, `1/MW ↑`, `-|LogP - 2| ↑`; covalent RDKit-sanitized edits) | Random mutation: `8` rank-0 (`HV = 0.00443`) · Single-obj Greedy: `7` rank-0 (`HV = 0.00443`) | **`25` rank-0 Pareto-optimal analogues** in `2.4 s` (**`HV = 0.00491`**, `+11.0%` 2D `QED × 1/MW` hypervolume) |
| **Confidence Calibration (`ConfidenceCalibrator`)** | Synthetic overconfident stream (`n=300`: `200` fit / `100` test, `Uniform[0.65, 0.99]` vs `55%` accuracy) | Uncalibrated `ECE = 0.316` (`Brier = 0.357`) · Temp. scaling `ECE = 0.085` | **Platt scaling `ECE = 0.032`** (`-89.9%`, `Brier = 0.251`) · Isotonic `ECE = 0.105` |

### 3. Multimodal Scientific VLM PEFT LoRA Fine-Tuning & 5-Axis Robustness Audit (`Qwen/Qwen2-VL-2B-Instruct`)

Trained on NVIDIA RTX PRO 6000 Blackwell / L40S (`bfloat16`, prompt-masked assistant token loss) across **strictly image-disjoint** 3-domain (`706` train / `84` val / `98` test QA pairs; [`vlm_lora_results.json`](benchmarks/results/vlm_lora_results.json)) and **5-domain** (`1,042` train / `124` val / `142` test QA pairs across `315` non-overlapping crystal projections, Cu Kα TiO₂ XRD patterns, 2D molecules, calibrated SEM nanoparticle micrographs, and RDKit reaction schemes; [`vlm_lora_5domain_results.json`](benchmarks/results/vlm_lora_5domain_results.json)) splits:

| Model / Split | Held-Out `eval_loss` ↓ | Overall Acc ↑ | Crystal ↑ | Spectroscopy (XRD) ↑ | Microscopy (SEM) ↑ | Reaction Schemes ↑ | 2D Molecular ↑ | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Zero-Shot Base (`3-Domain`, `n=98`)* | `0.8982` | `56.1%` | `56.7%` | `94.4%` | — | — | `12.5%` | [`vlm_lora_results.json`](benchmarks/results/vlm_lora_results.json) |
| **LoRA v1 (`r=16, α=32`, `3-Domain`, `n=98`)** | **`0.0958`** (`-89.3%`) | **`84.7%` (`+28.6 pp`)** | **`93.3%`** | **`100.0%`** | — | — | **`59.4%`** | [`vlm_lora_results.json`](benchmarks/results/vlm_lora_results.json) |
| *Zero-Shot Base (`5-Domain`, `n=142`)* | `0.7188` | `71.1%` | `56.7%` | `94.4%` | `100.0%` | `100.0%` | `18.8%` | [`vlm_lora_5domain_results.json`](benchmarks/results/vlm_lora_5domain_results.json) |
| **LoRA v2 (`r=32, α=64`, `5-Domain`, `n=142`)** | **`0.0754`** (`-89.5%`) | **`91.6%` (`+20.4 pp`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`62.5%`** | [`vlm_lora_5domain_results.json`](benchmarks/results/vlm_lora_5domain_results.json) |

- **Capability Matrix & 5-Axis Degradation Audit (`scripts/run_vlm_audit.py`, [`vlm_capability_audit.json`](benchmarks/results/vlm_capability_audit.json)):** On hard-tier questions, LoRA lifts crystal Bravais classification from `0.0% → 66.7%` and Lipinski Rule-of-Five molecular compliance from `0.0% → 100.0%`. Under severe `DegradationTester` perturbations (`n=24`), LoRA consistently outperforms the zero-shot base VLM across heavy Gaussian noise (`σ=80`: `70.8% → 87.5%`), aggressive JPEG compression (`q=5`: `70.8% → 91.7%`), `35%` patch occlusion (`58.3% → 83.3%`), `0.3×` downsampling (`66.7% → 91.7%`), and extreme color shift (`Δ=80`: `62.5% → 91.7%`).

## Repository Layout

```text
ChemVisionAgent/
├── chemvision/
│   ├── agent/          # ReAct orchestrator (ChemVisionAgent), Anthropic tool-use planner, trace & report
│   ├── skills/         # 9 Pydantic-typed skills + SkillRegistry + custom register_skill() hook
│   ├── physics/        # CrystalSymmetryAnalyzer (spglib #1–230) & Cu Kα ScherrerAnalyzer
│   ├── retrieval/      # PubChemClient (PUG-REST) & MoleculeVectorStore (HNSW / cached BLAS / ChromaDB)
│   ├── audit/          # 5×3 CapabilityMatrix, 5-axis binary-search DegradationTester, Markdown reports
│   ├── eval/           # MOSES generation metrics, Platt/isotonic ConfidenceCalibrator, LatencyProfiler
│   ├── models/         # CSCAModel (InfoNCE), GINEncoder, SchNetEncoder, LLaVA / InternVL2 / Qwen2-VL, LoRA
│   ├── generation/     # FiLM+CFG SELFIESGenerator, UCB1 ParetoMCTS, RDKit/MACE-MP-0 PropertyPredictor
│   ├── data/           # ZINC250K loader, arXiv/DOI figure scraper, VASP/LAMMPS & TiO2 XRD synthesizers
│   ├── core/           # ExperimentTracker, SHA-256 ModelRegistry, deterministic seed & structured logs
│   ├── api.py          # FastAPI service (/analyze, /audit, /health)
│   └── cli.py          # Typer CLI (serve, reason, audit, train, evaluate, version)
├── assets/             # Dark/light SVG project mark, architecture diagram & benchmark charts
├── demo/               # 5-workspace Streamlit workbench (demo/app.py) + sample XRD images (demo_images/)
├── notebooks/          # 7 end-to-end walkthrough notebooks (01_molecular_lab .. 07_eval_and_quality)
├── benchmarks/         # Reproducible benchmark harnesses & measured JSON/figure receipts
├── scripts/            # LoRA fine-tuning (train_lora.py), demo XRD generator, pipeline diagram script
├── configs/            # PEFT LoRA training configuration (lora_train.yaml)
├── docs/               # Full stage-by-stage architecture & schema specification (PIPELINE.md)
└── tests/              # 420+ offline unit & end-to-end tests (pytest, ruff, mypy --strict)
```

## Limitations & Status

- **Binary model weights kept out of Git.** Large binary checkpoints (`adapter_model.safetensors`, `selfies_gen_full250k.pt`, `gin_csca_50k.pt`) remain outside Git history to keep clones lightweight; full training & evaluation JSON receipts are version-controlled under [`benchmarks/results/`](benchmarks/results/).
- **Programmatically rendered VQA benchmark figures.** While all VQA splits enforce strict image-level disjointness (`0` shared figures across `train`/`val`/`test`), the 5-domain figures are programmatically synthesized via ASE, RDKit, and Matplotlib (`scripts/build_vlm_dataset.py`). Real scanned multi-panel journal PDF figures (annotated overlays, hand-drawn arrows, background clutter) remain substantially harder—especially fine-grained 2D molecular atom/ring counting (`62.5%` after LoRA; pair with [`ouroboros-ocsr`](https://github.com/yaniguan/ouroboros-ocsr) for exact graph OCSR).
- **Fingerprint-space Fréchet distance.** `chemvision/eval/moses_metrics.py` computes exact Gaussian Fréchet distance (`fcd`) and mean-shift norm (`fcd_proxy`) over `2048`-bit Morgan fingerprints rather than upstream `fcd_torch` ChemNet penultimate activations, keeping evaluation pure-RDKit/SciPy.
- **Synthetic calibration & XRD demo series.** Committed calibration numbers benchmark Platt/isotonic scaling on a controlled overconfident stream (`n=300`), and `demo_images/` contains synthetic Cu Kα TiO₂ anatase→rutile patterns (`XRDImageGenerator`). Frozen real-figure VLM accuracy tables across literature XRD/SEM corpora are in progress.
- **Experimental fingerprint Flow Matcher quarantined.** `chemvision/generation/_experimental/flow_matcher.py` trains continuous flow matching in binary fingerprint space, which lacks an invertible decoder back to SMILES (`0%` string validity); use `SELFIESGenerator` for molecular generation.

## Citation

```bibtex
@misc{chemvisionagent2026,
  title  = {ChemVisionAgent: A Physics- and Cheminformatics-Grounded Workbench for Scientific Figure Reasoning and Molecular Design},
  author = {Guan, Yani},
  year   = {2026},
  url    = {https://github.com/yaniguan/ChemVisionAgent},
  note   = {Version 0.3.0}
}
```

## License

MIT. See [LICENSE](LICENSE).
