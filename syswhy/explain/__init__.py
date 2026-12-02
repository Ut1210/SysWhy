"""Explainability layer: contribution decomposition, culprit attribution, narrator."""

from .contributions import (
    FeatureContribution,
    decompose_d2_contributions,
    decompose_q_contributions,
    explain_pca_sample,
)
from .culprit import CulpritProcess, attribute_culprit_processes
from .narrator import narrate_alert

__all__ = [
    "CulpritProcess",
    "FeatureContribution",
    "attribute_culprit_processes",
    "decompose_d2_contributions",
    "decompose_q_contributions",
    "explain_pca_sample",
    "narrate_alert",
]
