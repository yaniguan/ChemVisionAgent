"""Composable vision and cheminformatics skill modules for scientific reasoning.

Each skill is a self-contained callable that accepts an image + optional
kwargs and returns a strongly-typed Pydantic output model.
"""

from chemvision.skills.analyze_structure import AnalyzeStructureSkill
from chemvision.skills.base import BaseSkill, SkillResult
from chemvision.skills.compare_structures import CompareStructuresSkill
from chemvision.skills.detect_anomaly import DetectAnomalySkill
from chemvision.skills.extract_reaction import ExtractReactionSkill
from chemvision.skills.extract_spectrum import ExtractSpectrumSkill
from chemvision.skills.microscopy import MicroscopySkill
from chemvision.skills.molecular import MolecularStructureSkill
from chemvision.skills.outputs import (
    Anomaly,
    AnomalyReport,
    CaptionValidation,
    DefectLocation,
    DiffRegion,
    FunctionalGroup,
    LatticeParams,
    MicroscopyAnalysis,
    MolecularStructureData,
    Molecule,
    MorphologyInfo,
    ParticleMeasurement,
    Peak,
    QuantitativeChange,
    ReactionConditions,
    ReactionData,
    ScaleBar,
    SizeStatistics,
    SpectrumData,
    StereocenterInfo,
    StructureAnalysis,
    StructureComparison,
)
from chemvision.skills.property_prediction import (
    OptimisedCandidate,
    PropertyPredictionResult,
    PropertyPredictionSkill,
)
from chemvision.skills.registry import get_skill, list_skills, register_skill
from chemvision.skills.skill_registry import DEFAULT_REGISTRY, SkillRegistry
from chemvision.skills.spectrum import SpectrumReadingSkill
from chemvision.skills.validate_caption import ValidateCaptionSkill

__all__ = [
    # Base
    "BaseSkill",
    "SkillResult",
    # 9 Core Registered Skills
    "AnalyzeStructureSkill",
    "ExtractSpectrumSkill",
    "CompareStructuresSkill",
    "ValidateCaptionSkill",
    "DetectAnomalySkill",
    "ExtractReactionSkill",
    "MicroscopySkill",
    "MolecularStructureSkill",
    "PropertyPredictionSkill",
    # Auxiliary general spectrum skill
    "SpectrumReadingSkill",
    # Typed outputs
    "StructureAnalysis",
    "LatticeParams",
    "DefectLocation",
    "SpectrumData",
    "Peak",
    "StructureComparison",
    "DiffRegion",
    "QuantitativeChange",
    "CaptionValidation",
    "AnomalyReport",
    "Anomaly",
    "ReactionData",
    "ReactionConditions",
    "Molecule",
    "MolecularStructureData",
    "FunctionalGroup",
    "StereocenterInfo",
    "MicroscopyAnalysis",
    "MorphologyInfo",
    "ParticleMeasurement",
    "SizeStatistics",
    "ScaleBar",
    "PropertyPredictionResult",
    "OptimisedCandidate",
    # Registry
    "SkillRegistry",
    "DEFAULT_REGISTRY",
    "register_skill",
    "get_skill",
    "list_skills",
]
