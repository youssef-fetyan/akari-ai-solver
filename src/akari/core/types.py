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

Contents (see CONTRACTS.md C5):
    - SolverConfig
    - SolverResult
    - Status constants: SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND

This module intentionally has no project imports so every solver can depend on it
without creating circular imports. Coordinates in placements are (row, col).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

SOLVED = "SOLVED"
PROVEN_UNSOLVABLE = "PROVEN_UNSOLVABLE"
TIMEOUT = "TIMEOUT"
NOT_FOUND = "NOT_FOUND"

VALID_STATUSES = frozenset({
    SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND
})

# Operator names accepted by the GA / MA (first entry = the default).
PARENT_SELECTIONS = ("tournament", "roulette", "rank")
CROSSOVER_TYPES = ("two_point", "single_point", "uniform")
MUTATION_TYPES = ("bit_flip", "swap")
SURVIVOR_SELECTIONS = ("generational", "mu_plus_lambda")


@dataclass
class SolverConfig:
    """Flat configuration object shared by all solvers.

    Every solver reads only the fields relevant to it; unused fields are
    ignored. All rate fields (crossover_rate, mutation_rate, repair_rate) must
    be in [0.0, 1.0] when provided. Weights must be non-negative. The operator
    names (parent_selection, crossover_type, mutation_type, survivor_selection)
    must come from the tuples above and ``elite_count`` must be an int >= 0
    (the GA clamps it to ``population_size - 1``).
    """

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

    # GA / MA operator options. The defaults reproduce the original behaviour
    # exactly (same PRNG stream), so existing code never needs to set them.
    parent_selection: str = "tournament"
    crossover_type: str = "two_point"
    mutation_type: str = "bit_flip"
    survivor_selection: str = "generational"
    elite_count: int = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.time_limit, bool)
            or not isinstance(self.time_limit, (int, float))
            or not math.isfinite(self.time_limit)
            or not (self.time_limit > 0)
        ):
            raise ValueError("time_limit must be a finite number greater than zero")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError(f"seed must be an integer or None, got {self.seed!r}")
        for _name, _val in (
            ("population_size", self.population_size),
            ("max_generations", self.max_generations),
            ("max_nodes", self.max_nodes),
        ):
            if _val is not None:
                if isinstance(_val, bool) or not isinstance(_val, int):
                    raise ValueError(f"{_name} must be an integer, got {_val!r}")
                if _val < 1:
                    raise ValueError(f"{_name} must be at least 1")
        if len(self.weights) != 3:
            raise ValueError("weights must contain exactly three values")
        for w in self.weights:
            if (
                isinstance(w, bool)
                or not isinstance(w, (int, float))
                or not math.isfinite(w)
                or not (w >= 0)
            ):
                raise ValueError(
                    f"weights must all be finite non-negative numbers, got {w!r}"
                )
        for _name, _val, _allowed in (
            ("parent_selection", self.parent_selection, PARENT_SELECTIONS),
            ("crossover_type", self.crossover_type, CROSSOVER_TYPES),
            ("mutation_type", self.mutation_type, MUTATION_TYPES),
            ("survivor_selection", self.survivor_selection, SURVIVOR_SELECTIONS),
        ):
            if not isinstance(_val, str) or _val not in _allowed:
                raise ValueError(
                    f"{_name} must be one of {list(_allowed)}, got {_val!r}"
                )
        if (
            isinstance(self.elite_count, bool)
            or not isinstance(self.elite_count, int)
            or self.elite_count < 0
        ):
            raise ValueError(
                f"elite_count must be an integer >= 0, got {self.elite_count!r}"
            )
        for _name, _val in (
            ("crossover_rate", self.crossover_rate),
            ("mutation_rate", self.mutation_rate),
            ("repair_rate", self.repair_rate),
        ):
            if _val is not None:
                if (
                    isinstance(_val, bool)
                    or not isinstance(_val, (int, float))
                    or not math.isfinite(_val)
                    or not (0.0 <= _val <= 1.0)
                ):
                    raise ValueError(
                        f"{_name} must be a finite number in [0.0, 1.0], got {_val!r}"
                    )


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

    unlit: Optional[int] = None
    conflicts: Optional[int] = None
    deviation: Optional[int] = None
    weighted_error: Optional[float] = None

    elapsed_seconds: float = 0.0
    validated: Optional[bool] = None

    nodes: int = 0
    backtracks: int = 0
    generations: int = 0
    evaluations: int = 0

    history: list[float] = field(default_factory=list)
    mean_history: list[float] = field(default_factory=list)
    message: str = ""

    def __post_init__(self) -> None:
        self.placement = set(self.placement)
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Unknown solver status {self.status!r}; "
                f"expected one of {sorted(VALID_STATUSES)}"
            )
