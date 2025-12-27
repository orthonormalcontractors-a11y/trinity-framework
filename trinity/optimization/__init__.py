"""Optimization layer for inverse design solvers."""

from trinity.optimization.inverse_design import InverseDesignSolver
from trinity.optimization.solvers import (
    GradientSolver,
    VariationalSolver,
    SensitivityAnalyzer,
)
from trinity.optimization.manifold_optimization import (
    HealthyManifoldLearner,
    ManifoldConstrainedOptimizer,
)
from trinity.optimization.constraints import (
    ConstraintManager,
    NormBoundConstraint,
    SparsityConstraint,
    StabilityConstraint,
)

__all__ = [
    "InverseDesignSolver",
    "GradientSolver",
    "VariationalSolver",
    "SensitivityAnalyzer",
    "ConstraintManager",
    "NormBoundConstraint",
    "SparsityConstraint",
    "StabilityConstraint",
    "HealthyManifoldLearner",
    "ManifoldConstrainedOptimizer",
]

