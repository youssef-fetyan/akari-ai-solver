"""Akari solver implementations and algorithm registry."""

from __future__ import annotations

from akari.solvers.backtracking import solve_backtracking
from akari.solvers.genetic import run_ga, solve_ga, weighted_error
from akari.solvers.memetic import solve_ma

ALGORITHMS = {
    "Backtracking": solve_backtracking,
    "GA": solve_ga,
    "MA": solve_ma,
}

__all__ = [
    "ALGORITHMS",
    "run_ga",
    "solve_backtracking",
    "solve_ga",
    "solve_ma",
    "weighted_error",
]
