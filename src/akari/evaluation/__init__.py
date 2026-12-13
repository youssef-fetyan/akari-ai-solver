"""Benchmarking, unified solver execution, CSV export, and plotting helpers."""

from __future__ import annotations

from akari.evaluation.benchmark import (
    ALGORITHMS,
    CSV_COLUMNS,
    DEFAULT_OUTPUT_PATH,
    SolverLoadError,
    SolverUnavailableError,
    is_available,
    plot_convergence,
    run_benchmark,
    run_one,
)

__all__ = [
    "ALGORITHMS",
    "CSV_COLUMNS",
    "DEFAULT_OUTPUT_PATH",
    "SolverLoadError",
    "SolverUnavailableError",
    "is_available",
    "plot_convergence",
    "run_benchmark",
    "run_one",
]
