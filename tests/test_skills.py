"""Tests for chemvision.skills module and model wrapper interfaces."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image as PILImage
from PIL.Image import Image

from chemvision.models.config import ModelConfig
from chemvision.models.qwen_vl import QwenVLWrapper
from chemvision.skills.base import BaseSkill, SkillResult
from chemvision.skills.registry import get_skill, list_skills, register_skill
from chemvision.skills.spectrum import SpectrumReadingSkill


class _DummySkill(BaseSkill):
    name = "dummy"

    def build_prompt(self, **kwargs: Any) -> str:
        return "dummy prompt"

    def __call__(self, image: Image, model: Any, **kwargs: Any) -> SkillResult:
        return SkillResult(skill_name=self.name, raw_output="ok")


def test_register_and_retrieve() -> None:
    skill = _DummySkill()
    register_skill(skill)
    assert get_skill("dummy") is skill


def test_list_skills_includes_registered() -> None:
    register_skill(_DummySkill())
    assert "dummy" in list_skills()


def test_get_skill_unknown_raises() -> None:
    with pytest.raises(KeyError, match="no_such_skill"):
        get_skill("no_such_skill")


def test_skill_result_schema() -> None:
    result = SkillResult(skill_name="test", raw_output="hello", confidence=0.95)
    assert result.confidence == pytest.approx(0.95)


def test_spectrum_reading_skill_parses_json() -> None:
    img = PILImage.new("RGB", (32, 32), color=(255, 255, 255))
    model = MagicMock()
    model.generate.return_value = (
        '{"spectrum_type": "IR", "peaks": [{"position": 1715, "assignment": "C=O"}], '
        '"functional_groups": ["carbonyl"], "confidence": 0.88}'
    )
    res = SpectrumReadingSkill()(img, model)
    assert res.skill_name == "spectrum_reading"
    assert res.parsed["spectrum_type"] == "IR"
    assert res.confidence == pytest.approx(0.88)


def test_qwen_vl_wrapper_messages_and_guard() -> None:
    img = PILImage.new("RGB", (32, 32), color=(0, 0, 0))
    wrapper = QwenVLWrapper(ModelConfig(model_name_or_path="Qwen/Qwen2-VL-7B-Instruct"))
    msgs = wrapper._build_messages(img, "Identify molecule")
    assert msgs[0]["role"] == "user"
    assert len(msgs[0]["content"]) == 2
    with pytest.raises(RuntimeError, match="load"):
        wrapper.generate(img, "Identify molecule")
