"""fateweight: inverse-probability weighted graph absorption for cell-fate prediction."""

from .absorb import AbsorptionResult, reach_any_end, solve_absorption
from .api import fate_probabilities
from .cellrank import (
    reweight_transition_matrix,
    weighted_connectivity_kernel,
    weighted_dpt,
    weighted_pseudotime_kernel,
)
from .datasets import load_synthetic_bifurcation, make_synthetic_bifurcation
from .diagnostic import SelectionDiagnosticResult, diagnose_selection, gate_boundary_depth
from .embed import weighted_pca
from .graph import WeightedGraph, build_weighted_graph, knn_distances, weight_cut_graph
from .weights import inclusion_weights, validate_weights, weights_from_gate_proportions

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "AbsorptionResult",
    "SelectionDiagnosticResult",
    "WeightedGraph",
    "build_weighted_graph",
    "diagnose_selection",
    "fate_probabilities",
    "gate_boundary_depth",
    "inclusion_weights",
    "knn_distances",
    "load_synthetic_bifurcation",
    "make_synthetic_bifurcation",
    "reach_any_end",
    "reweight_transition_matrix",
    "solve_absorption",
    "validate_weights",
    "weight_cut_graph",
    "weighted_connectivity_kernel",
    "weighted_dpt",
    "weighted_pca",
    "weighted_pseudotime_kernel",
    "weights_from_gate_proportions",
]
