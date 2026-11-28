"""Skill: read and interpret spectroscopy images (IR, NMR, UV-Vis, MS)."""

from __future__ import annotations

from typing import Any

from PIL.Image import Image

from chemvision.skills._parse import extract_json, to_float
from chemvision.skills.base import BaseSkill, SkillResult


class SpectrumReadingSkill(BaseSkill):
    """Identify peaks, axes, and spectral features in general spectroscopy plots.

    Supports IR, 1H-NMR, 13C-NMR, UV-Vis, and mass spectrometry images.
    For structured peak-table extraction on XRD / Raman / XPS, prefer
    :class:`~chemvision.skills.extract_spectrum.ExtractSpectrumSkill`.
    """

    name = "spectrum_reading"

    def build_prompt(self, **kwargs: Any) -> str:
        """Return the default spectrum-analysis instruction."""
        return (
            "You are an expert analytical chemist. "
            "Examine this spectrum image and return a valid JSON object with keys: "
            "'spectrum_type', 'peaks' (list of {position, assignment}), "
            "'functional_groups' (list of strings), 'notes' (string), "
            "and 'confidence' (float in [0, 1])."
        )

    def __call__(self, image: Image, model: Any, **kwargs: Any) -> SkillResult:
        """Run general spectrum reading on a single image."""
        prompt = self.build_prompt(**kwargs)
        raw = model.generate(image, prompt)
        data = extract_json(raw) or {}
        raw_conf = to_float(data.get("confidence"))
        confidence = max(0.0, min(1.0, raw_conf)) if raw_conf is not None else None
        return SkillResult(
            skill_name=self.name,
            raw_output=raw,
            parsed=data,
            confidence=confidence,
        )
