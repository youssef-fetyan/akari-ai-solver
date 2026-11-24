"""
benchmark.py
============
Purpose:
    Single shared "run, time, validate" code path used by BOTH the GUI and the
    batch runner. Holds the ALGORITHMS dictionary, run_one, the batch runner,
    CSV export and optional convergence plots.

Owner: Maya

Imports / dependencies:
    puzzle_engine, validator, solver_types, backtracking, genetic_algorithm,
    memetic_algorithm (plus standard library: csv, pathlib, time).
    matplotlib is OPTIONAL and must be imported lazily inside plot code only.

Used by: interface.py (ALGORITHMS, run_one), main.py (run_benchmark).

Planned contents (names only; see CONTRACTS.md C8):
    - ALGORITHMS              (dict: "Backtracking" / "GA" / "MA" -> solver function)
    - run_one                 (sets elapsed_seconds and validated)
    - run_benchmark           (recursive scan of puzzles/, repeatable seeds, CSV output)
    - plot_convergence        (optional, matplotlib)
    - CSV column list constant
"""
"""Algorithm registry, single-run validation, batch CSV export, and plots.

Solver modules are imported lazily/defensively so this file can be used while
teammates are still implementing their solver files. Replace the temporary
fallbacks automatically by adding the corresponding solver module.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from puzzle_engine import Puzzle, evaluate, load_puzzle
from solver_types import (
    NOT_FOUND, SolverConfig, SolverResult,
)
from validator import validate_solution

SolverFunction = Callable[[Puzzle, SolverConfig], SolverResult]


def _unavailable_solver(label: str) -> SolverFunction:
    def solve(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
        return SolverResult(
            algorithm=label,
            puzzle=puzzle.name,
            seed=config.seed,
            status=NOT_FOUND,
            message=f"{label} solver module is not available yet.",
        )
    return solve


def _load_solver(module_name: str, function_name: str, label: str) -> SolverFunction:
    try:
        module = __import__(module_name, fromlist=[function_name])
        function = getattr(module, function_name)
        if not callable(function):
            raise TypeError(f"{function_name} is not callable")
        return function
    except (ImportError, AttributeError):
        return _unavailable_solver(label)


ALGORITHMS: dict[str, SolverFunction] = {
    "Backtracking": _load_solver(
        "backtracking", "solve_backtracking", "Backtracking"
    ),
    "GA": _load_solver("genetic_algorithm", "solve_ga", "GA"),
    "MA": _load_solver("memetic_algorithm", "solve_ma", "MA"),
}

CSV_COLUMNS = [
    "puzzle", "size", "difficulty", "expected status", "algorithm", "seed",
    "status", "validated", "elapsed seconds", "bulbs", "weighted error",
    "unlit", "conflicts", "deviation", "generations", "evaluations",
    "nodes", "backtracks",
]


def run_one(
    puzzle: Puzzle,
    algorithm_name: str,
    config: SolverConfig,
) -> SolverResult:
    if algorithm_name not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm {algorithm_name!r}. "
            f"Choose from: {', '.join(ALGORITHMS)}"
        )

    solver = ALGORITHMS[algorithm_name]
    started = time.perf_counter()
    result = solver(puzzle, config)
    measured_elapsed = time.perf_counter() - started

    if not isinstance(result, SolverResult):
        raise TypeError(
            f"{algorithm_name} must return SolverResult, "
            f"not {type(result).__name__}"
        )

    result.elapsed_seconds = measured_elapsed
    report = validate_solution(puzzle, result.placement)
    result.validated = bool(report.valid)

    try:
        breakdown = evaluate(puzzle, result.placement)
    except (TypeError, ValueError):
        result.unlit = 0
        result.conflicts = 0
        result.deviation = 0
        result.message = (
            f"{result.message} Placement could not be evaluated."
        ).strip()
    else:
        result.unlit = breakdown.unlit
        result.conflicts = breakdown.conflicts
        result.deviation = breakdown.deviation

    if result.status == "SOLVED" and not result.validated:
        result.status = NOT_FOUND
        detail = "Solver returned SOLVED, but independent validation failed."
        result.message = f"{result.message} {detail}".strip()

    return result


def _result_row(puzzle: Puzzle, result: SolverResult) -> dict:
    return {
        "puzzle": puzzle.name,
        "size": f"{puzzle.rows}x{puzzle.cols}",
        "difficulty": puzzle.difficulty,
        "expected status": puzzle.expected,
        "algorithm": result.algorithm,
        "seed": result.seed,
        "status": result.status,
        "validated": result.validated,
        "elapsed seconds": f"{result.elapsed_seconds:.6f}",
        "bulbs": len(result.placement),
        "weighted error": result.weighted_error,
        "unlit": result.unlit,
        "conflicts": result.conflicts,
        "deviation": result.deviation,
        "generations": result.generations,
        "evaluations": result.evaluations,
        "nodes": result.nodes,
        "backtracks": result.backtracks,
    }


def run_benchmark(
    puzzles_folder: str | Path = "puzzles",
    algorithms: Optional[Iterable[str]] = None,
    config: Optional[SolverConfig] = None,
    runs: int = 1,
    base_seed: int = 0,
    output_path: str | Path = "benchmark_results.csv",
) -> Path:
    """Run selected algorithms over every .txt puzzle found recursively.

    Run i for each puzzle/algorithm receives seed ``base_seed + i``.
    Returns the path of the generated CSV file.
    """
    folder = Path(puzzles_folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Puzzle folder does not exist: {folder}")
    if runs < 1:
        raise ValueError("runs must be at least 1")

    selected = list(algorithms) if algorithms is not None else list(ALGORITHMS)
    unknown = [name for name in selected if name not in ALGORITHMS]
    if unknown:
        raise ValueError(f"Unknown algorithm(s): {', '.join(unknown)}")

    base_config = config or SolverConfig(time_limit=10.0)
    puzzle_paths = sorted(folder.rglob("*.txt"))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for puzzle_path in puzzle_paths:
            puzzle = load_puzzle(puzzle_path)
            for algorithm_name in selected:
                for run_index in range(runs):
                    run_config = SolverConfig(
                        time_limit=base_config.time_limit,
                        seed=base_seed + run_index,
                        record_history=base_config.record_history,
                        population_size=base_config.population_size,
                        crossover_rate=base_config.crossover_rate,
                        mutation_rate=base_config.mutation_rate,
                        max_generations=base_config.max_generations,
                        weights=base_config.weights,
                        repair_rate=base_config.repair_rate,
                        max_nodes=base_config.max_nodes,
                    )
                    result = run_one(puzzle, algorithm_name, run_config)
                    writer.writerow(_result_row(puzzle, result))

    return output


def plot_convergence(
    results: Iterable[SolverResult],
    output_folder: Optional[str | Path] = None,
):
    """Create one matplotlib convergence figure per result with history.

    Matplotlib is optional. Returns the list of figures; raises a clear
    ImportError if plotting was requested without matplotlib installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Convergence plots require matplotlib. Install it with "
            "'pip install matplotlib'."
        ) from exc

    figures = []
    destination = Path(output_folder) if output_folder is not None else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)

    for index, result in enumerate(results, start=1):
        if not result.history:
            continue
        figure, axis = plt.subplots()
        axis.plot(range(1, len(result.history) + 1), result.history)
        axis.set_title(f"{result.algorithm} - {result.puzzle}")
        axis.set_xlabel("Generation")
        axis.set_ylabel("Best weighted error")
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        if destination is not None:
            safe_name = "".join(
                char if char.isalnum() or char in "-_" else "_"
                for char in f"{index}_{result.algorithm}_{result.puzzle}"
            )
            figure.savefig(destination / f"{safe_name}.png")
        figures.append(figure)
    return figures
