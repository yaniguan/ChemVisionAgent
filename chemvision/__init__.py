"""ChemVision Agent — physics- and cheminformatics-grounded scientific figure workbench."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.3.0"

if TYPE_CHECKING:
    from chemvision.agent.agent import ChemVisionAgent
    from chemvision.agent.config import AgentConfig
    from chemvision.agent.report import AnalysisReport
    from chemvision.skills.base import BaseSkill, SkillResult
    from chemvision.skills.registry import get_skill, list_skills, register_skill
    from chemvision.skills.skill_registry import DEFAULT_REGISTRY, SkillRegistry

__all__ = [
    "DEFAULT_REGISTRY",
    "AgentConfig",
    "AnalysisReport",
    "BaseSkill",
    "ChemVisionAgent",
    "SkillRegistry",
    "SkillResult",
    "__version__",
    "get_skill",
    "list_skills",
    "register_skill",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "ChemVisionAgent": ("chemvision.agent.agent", "ChemVisionAgent"),
    "AgentConfig": ("chemvision.agent.config", "AgentConfig"),
    "AnalysisReport": ("chemvision.agent.report", "AnalysisReport"),
    "BaseSkill": ("chemvision.skills.base", "BaseSkill"),
    "SkillResult": ("chemvision.skills.base", "SkillResult"),
    "SkillRegistry": ("chemvision.skills.skill_registry", "SkillRegistry"),
    "DEFAULT_REGISTRY": ("chemvision.skills.skill_registry", "DEFAULT_REGISTRY"),
    "register_skill": ("chemvision.skills.registry", "register_skill"),
    "get_skill": ("chemvision.skills.registry", "get_skill"),
    "list_skills": ("chemvision.skills.registry", "list_skills"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        import importlib

        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
