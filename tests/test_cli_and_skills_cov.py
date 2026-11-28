"""Offline unit tests for CLI commands, newer vision skills, ZINC250K loader, and AuditRunner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image as PILImage
from typer.testing import CliRunner

from chemvision.agent.report import AnalysisReport
from chemvision.agent.tool_log import ToolCallLog
from chemvision.audit.config import AuditConfig
from chemvision.audit.runner import AuditRunner
from chemvision.cli import app
from chemvision.data.schema import ImageDomain, ImageRecord
from chemvision.data.zinc250k import load_zinc250k, zinc250k_splits
from chemvision.skills.extract_reaction import ExtractReactionSkill
from chemvision.skills.microscopy import MicroscopySkill
from chemvision.skills.molecular import MolecularStructureSkill

runner = CliRunner()


class TestCLICommands:
    def test_version_subcommand_and_flag(self) -> None:
        res1 = runner.invoke(app, ["version"])
        assert res1.exit_code == 0
        assert "0.3.0" in res1.output

        res2 = runner.invoke(app, ["--version"])
        assert res2.exit_code == 0
        assert "0.3.0" in res2.output

    def test_audit_json_and_markdown(self, tmp_path: Path) -> None:
        res_json = runner.invoke(
            app, ["audit", "--output-dir", str(tmp_path / "aud_j"), "--format", "json"]
        )
        assert res_json.exit_code == 0
        assert (tmp_path / "aud_j" / "audit_report.json").exists()

        res_md = runner.invoke(
            app, ["audit", "--output-dir", str(tmp_path / "aud_m"), "--format", "markdown"]
        )
        assert res_md.exit_code == 0
        assert (tmp_path / "aud_m" / "audit_report.md").exists()

        res_bad = runner.invoke(
            app, ["audit", "--output-dir", str(tmp_path / "aud_b"), "--format", "xml"]
        )
        assert res_bad.exit_code == 1

    def test_evaluate_formats(self, tmp_path: Path) -> None:
        gen_file = tmp_path / "gen.smi"
        train_file = tmp_path / "train.smi"
        gen_file.write_text("CCO\nCC(=O)O\nc1ccccc1\nCC(=O)Oc1ccccc1C(=O)O\n")
        train_file.write_text("CCO\nCCCC\n")

        for fmt in ("json", "text", "markdown"):
            res = runner.invoke(
                app,
                ["evaluate", str(gen_file), "--training", str(train_file), "--output", fmt],
            )
            assert res.exit_code == 0, res.output

    def test_train_on_local_csv(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "tiny.csv"
        rows = ["smiles,logP,qed,SAS"] + [
            f"{smi},1.2,0.7,2.1"
            for smi in [
                "CCO",
                "CC(=O)O",
                "c1ccccc1",
                "CCN",
                "CCCO",
                "CC(C)O",
                "CCCC",
                "c1ccncc1",
                "C1CCCCC1",
                "CC(=O)N",
                "CCOC(=O)C",
                "c1ccc(O)cc1",
            ]
        ]
        csv_file.write_text("\n".join(rows))
        out_dir = tmp_path / "ckpt"

        res = runner.invoke(
            app,
            [
                "train",
                "--dataset",
                str(csv_file),
                "--max-molecules",
                "12",
                "--epochs",
                "2",
                "--output-dir",
                str(out_dir),
            ],
        )
        assert res.exit_code == 0, res.output
        assert (out_dir / "train_info.json").exists()

    def test_reason_command_with_mocked_agent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        img_path = tmp_path / "sample.png"
        PILImage.new("RGB", (32, 32), color=(120, 120, 120)).save(img_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

        fake_report = AnalysisReport.build(
            question="What phase?",
            image_paths=[str(img_path)],
            final_answer="Anatase TiO2",
            tool_logs=[
                ToolCallLog(
                    skill_name="extract_spectrum",
                    inputs={},
                    output_summary="Peaks at 25.3 deg",
                    confidence=0.60,
                    raw_output="{}",
                )
            ],
            num_steps=2,
            confidence_threshold=0.75,
        )

        with patch("chemvision.agent.agent.ChemVisionAgent.run", return_value=fake_report):
            for fmt in ("json", "text", "markdown"):
                res = runner.invoke(
                    app,
                    [
                        "reason",
                        str(img_path),
                        "--question",
                        "What phase?",
                        "--skills",
                        "extract_spectrum",
                        "--output",
                        fmt,
                    ],
                )
                assert res.exit_code == 0, res.output


class TestNewerTypedSkills:
    def test_molecular_structure_skill(self) -> None:
        img = PILImage.new("RGB", (32, 32))
        model = MagicMock()
        model.generate.return_value = json.dumps(
            {
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "iupac_name": "2-acetyloxybenzoic acid",
                "common_name": "aspirin",
                "molecular_formula": "C9H8O4",
                "molecular_weight": 180.16,
                "functional_groups": [{"name": "ester", "smarts": "C(=O)O", "count": 1}],
                "stereocenters": [{"atom_or_bond": "C2", "descriptor": "R", "confidence": 0.9}],
                "ring_systems": ["benzene"],
                "num_rings": 1,
                "confidence": 0.94,
            }
        )
        out = MolecularStructureSkill()(img, model)
        assert out.smiles == "CC(=O)Oc1ccccc1C(=O)O"
        assert len(out.functional_groups) == 1
        assert len(out.stereocenters) == 1
        assert out.confidence == pytest.approx(0.94)

    def test_extract_reaction_skill(self) -> None:
        img = PILImage.new("RGB", (32, 32))
        model = MagicMock()
        model.generate.return_value = json.dumps(
            {
                "reaction_type": "Suzuki coupling",
                "arrow_type": "single-step",
                "molecules": [
                    {"name": "aryl bromide", "smiles": "Brc1ccccc1", "role": "reactant"},
                    {"name": "Pd(PPh3)4", "smiles": None, "role": "catalyst"},
                    {"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1", "role": "product"},
                ],
                "conditions": {
                    "temperature": "80 °C",
                    "pressure": "1 atm",
                    "solvent": "THF/H2O",
                    "time": "12 h",
                    "atmosphere": "N2",
                    "yield_percent": 92.0,
                },
                "confidence": 0.91,
            }
        )
        out = ExtractReactionSkill()(img, model)
        assert out.reaction_type == "Suzuki coupling"
        assert len(out.molecules) == 3
        assert out.conditions is not None
        assert out.conditions.yield_percent == pytest.approx(92.0)

    def test_microscopy_skill(self) -> None:
        img = PILImage.new("RGB", (64, 64))
        model = MagicMock()
        model.generate.return_value = json.dumps(
            {
                "scale_bar": {"value": 100, "unit": "nm", "pixel_length": 50, "nm_per_pixel": 2.0},
                "imaging_modality": "SEM",
                "magnification": "50000x",
                "morphology": {
                    "shape": "spherical",
                    "surface_texture": "smooth",
                    "aggregation": "dispersed",
                    "description": "Uniform nanoparticles.",
                },
                "particles": [
                    {
                        "diameter": 42.0,
                        "aspect_ratio": 1.05,
                        "shape": "spherical",
                        "location_x": 0.4,
                        "location_y": 0.5,
                    }
                ],
                "size_statistics": {
                    "mean_diameter": 42.0,
                    "std_diameter": 3.1,
                    "min_diameter": 38.0,
                    "max_diameter": 47.0,
                    "unit": "nm",
                    "distribution": "monodisperse",
                    "particle_count": 1,
                },
                "confidence": 0.89,
            }
        )
        out = MicroscopySkill()(img, model, imaging_context="SEM of SiO2")
        assert out.imaging_modality == "SEM"
        assert out.scale_bar is not None and out.scale_bar.nm_per_pixel == pytest.approx(2.0)
        assert len(out.particles) == 1
        assert (
            out.size_statistics is not None and out.size_statistics.distribution == "monodisperse"
        )


class TestZincLoaderAndAuditRunner:
    def test_load_zinc250k_cached_and_splits(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "zinc250k.csv"
        lines = ["smiles,logP,qed,SAS"] + [f"C{'C' * (i % 5)}O,1.1,0.6,2.0" for i in range(20)]
        csv_path.write_text("\n".join(lines))

        smiles, props = load_zinc250k(cache_dir=tmp_path, max_molecules=10, seed=42)
        assert len(smiles) == 10
        assert props.shape == (10, 3)

        splits = zinc250k_splits(smiles, props, seed=42)
        assert len(splits["train"][0]) == 8
        assert len(splits["val"][0]) == 1
        assert len(splits["test"][0]) == 1

    def test_audit_runner_executes_registered_probe(self, tmp_path: Path) -> None:
        img_path = tmp_path / "probe.png"
        PILImage.new("RGB", (32, 32)).save(img_path)

        rec = ImageRecord(
            id="r1",
            image_path=img_path,
            domain=ImageDomain.SPECTROSCOPY,
            question="What peak?",
            answer="anatase",
        )
        bench_dir = tmp_path / "bench"
        bench_dir.mkdir()
        (bench_dir / "val.jsonl").write_text(rec.model_dump_json() + "\n")

        fake_model = MagicMock()
        fake_model.generate.return_value = (
            '{"peaks": [], "spectrum_type": "XRD", "assignment": "anatase"}'
        )

        from chemvision.skills.registry import register_skill
        from chemvision.skills.spectrum import SpectrumReadingSkill

        register_skill(SpectrumReadingSkill())
        cfg = AuditConfig(
            model_name="mock-vlm",
            benchmark_dir=bench_dir,
            output_dir=tmp_path / "out",
            skill_names=["spectrum_reading"],
        )
        report = AuditRunner(cfg, fake_model).run()
        assert report.overall_accuracy == pytest.approx(1.0)
        assert (tmp_path / "out" / "audit_report.json").exists()

    def test_exception_hierarchy_and_data_stats(self, tmp_path: Path) -> None:
        from chemvision.core.exceptions import (
            ChemVisionError,
            ConfigurationError,
            DataLoadError,
            EvaluationError,
            ModelInferenceError,
            MoleculeParsingError,
        )
        from chemvision.data.builder import DatasetBuilder
        from chemvision.data.data_stats import print_stats
        from chemvision.data.schema import DatasetConfig

        for sub in (
            MoleculeParsingError,
            ModelInferenceError,
            DataLoadError,
            ConfigurationError,
            EvaluationError,
        ):
            assert issubclass(sub, ChemVisionError)

        img_path = tmp_path / "s.png"
        PILImage.new("RGB", (16, 16)).save(img_path)
        rec = ImageRecord(
            id="s1",
            image_path=img_path,
            domain=ImageDomain.SPECTROSCOPY,
            question="Q?",
            answer="A",
            difficulty="easy",
            source="synthetic",
        )
        builder = DatasetBuilder(DatasetConfig(source_dir=tmp_path, output_dir=tmp_path / "ds"))
        builder.save({"train": [rec], "val": [rec], "test": []})
        print_stats(tmp_path / "ds" / "hf_dataset", sample_size=1)
