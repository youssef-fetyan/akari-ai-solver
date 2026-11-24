"""
solver_types.py
===============
Purpose:
    Shared data types that cross solver boundaries: the flat solver
    configuration, the result record, and the status constants.

Owner: Maya (every member reviews; changes after the freeze need a PR)

Imports / dependencies:
    Standard library only. Imports NO other project file.

Used by: backtracking.py, genetic_algorithm.py, memetic_algorithm.py,
         benchmark.py, interface.py.

Planned contents (names only; see CONTRACTS.md C5):
    - SolverConfig
    - SolverResult
    - Status constants: SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND
"""

"""Shared configuration, result, and status types for the Akari solvers.

This module intentionally has no project imports so every solver can depend on it
without creating circular imports. Coordinates in placements are (row, col).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SOLVED = "SOLVED"
PROVEN_UNSOLVABLE = "PROVEN_UNSOLVABLE"
TIMEOUT = "TIMEOUT"
NOT_FOUND = "NOT_FOUND"

VALID_STATUSES = frozenset({
    SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND
})


@dataclass
class SolverConfig:
   
    time_limit: float
    seed: Optional[int] = None
    record_history: bool = False

    population_size: Optional[int] = None
    crossover_rate: Optional[float] = None
    mutation_rate: Optional[float] = None
    max_generations: Optional[int] = None
    weights: tuple[float, float, float] = (1, 1, 1)
    repair_rate: Optional[float] = None

    max_nodes: Optional[int] = None

    def __post_init__(self) -> None:
        if self.time_limit <= 0:
            raise ValueError("time_limit must be greater than zero")
        if self.population_size is not None and self.population_size < 1:
            raise ValueError("population_size must be at least 1")
        if self.max_generations is not None and self.max_generations < 1:
            raise ValueError("max_generations must be at least 1")
        if self.max_nodes is not None and self.max_nodes < 1:
            raise ValueError("max_nodes must be at least 1")
        if len(self.weights) != 3:
            raise ValueError("weights must contain exactly three values")


@dataclass
class SolverResult:
    """Standard output returned by every solver.

    ``elapsed_seconds`` and ``validated`` are finalized by benchmark.run_one.
    Solvers should fill the remaining fields they can measure.
    """
    algorithm: str
    puzzle: str
    seed: Optional[int]
    status: str
    placement: set[tuple[int, int]] = field(default_factory=set)

    unlit: int = 0
    conflicts: int = 0
    deviation: int = 0
    weighted_error: Optional[float] = None

    elapsed_seconds: float = 0.0
    validated: Optional[bool] = None

    nodes: int = 0
    backtracks: int = 0
    generations: int = 0
    evaluations: int = 0

    history: list[float] = field(default_factory=list)
    message: str = ""

    def __post_init__(self) -> None:
        self.placement = set(self.placement)
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Unknown solver status {self.status!r}; "
                f"expected one of {sorted(VALID_STATUSES)}"
            )
