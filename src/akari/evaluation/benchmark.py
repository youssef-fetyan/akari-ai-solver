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

Contents (see CONTRACTS.md C8):
    - ALGORITHMS              (dict: "Backtracking" / "GA" / "MA" -> solver function)
    - run_one                 (sets elapsed_seconds and validated)
    - run_benchmark           (recursive scan of puzzles/, repeatable seeds, CSV output)
    - plot_convergence        (optional, matplotlib)
    - CSV column list constant

Solver modules are imported lazily/defensively so this file can be used while
teammates are still implementing their solver files. A solver that is not
implemented yet is registered as a placeholder that raises
SolverUnavailableError when called; it never returns a fake SolverResult.
"""
from __future__ import annotations

import csv
import importlib
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Optional

from akari.core.engine import Puzzle, PuzzleFormatError, evaluate, load_puzzle
from akari.core.types import (
    NOT_FOUND, PROVEN_UNSOLVABLE, SOLVED, SolverConfig, SolverResult,
)
from akari.core.validator import validate_solution

logger = logging.getLogger(__name__)

SolverFunction = Callable[[Puzzle, SolverConfig], SolverResult]

DEFAULT_OUTPUT_PATH = Path("results") / "benchmark_results.csv"


class SolverUnavailableError(RuntimeError):
    """The solver is not implemented yet (module or function is missing).

    This is NOT a solver failure: no solver ran, so no result exists.
    """


class SolverLoadError(RuntimeError):
    """The solver module exists but raised ImportError while loading.

    The original exception is chained as ``__cause__``.
    """


def _placeholder_solver(
    label: str,
    error_type: type,
    reason: str,
    cause: Optional[BaseException] = None,
) -> SolverFunction:
    """Registry entry for a solver that could not be loaded.

    Calling it raises ``error_type`` (it never returns a fake SolverResult), so
    a missing solver cannot be mistaken for a solver that ran and found nothing.
    """
    def solve(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
        raise error_type(f"{label}: {reason}") from cause

    solve.unavailable_error = error_type
    solve.unavailable_reason = f"{label}: {reason}"
    return solve


def _load_solver(module_name: str, function_name: str, label: str) -> SolverFunction:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return _placeholder_solver(
                label, SolverUnavailableError,
                f"module '{module_name}' was not found.",
            )
        return _placeholder_solver(
            label, SolverLoadError,
            f"module '{module_name}' failed to import: {exc}", exc,
        )
    except ImportError as exc:
        return _placeholder_solver(
            label, SolverLoadError,
            f"module '{module_name}' failed to import: {exc}", exc,
        )

    function = getattr(module, function_name, None)
    if function is None:
        return _placeholder_solver(
            label, SolverUnavailableError,
            f"module '{module_name}' has no function '{function_name}' yet.",
        )
    if not callable(function):
        raise TypeError(f"{module_name}.{function_name} is not callable")
    return function


ALGORITHMS: dict[str, SolverFunction] = {
    "Backtracking": _load_solver(
        "akari.solvers.backtracking", "solve_backtracking", "Backtracking"
    ),
    "GA": _load_solver("akari.solvers.genetic", "solve_ga", "GA"),
    "MA": _load_solver("akari.solvers.memetic", "solve_ma", "MA"),
}


def is_available(algorithm_name: str) -> bool:
    """True if ``algorithm_name`` is registered with a real solver loaded."""
    solver = ALGORITHMS.get(algorithm_name)
    return solver is not None and not hasattr(solver, "unavailable_error")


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
    """Run one solver, then time and independently validate its result.

    Raises SolverUnavailableError / SolverLoadError if the solver is not
    available, so that case is never confused with a real solver outcome.
    If evaluate() fails on the returned placement, unlit/conflicts/deviation
    are left as None (not evaluated) and the reason is added to ``message``.

    weighted_error is computed from config.weights and the ErrorBreakdown for
    GA and MA when evaluate() succeeds. For Backtracking (or when evaluate()
    fails), weighted_error is left as None per CONTRACTS.md C5, so None always
    means "not applicable / not evaluated", never "zero errors".
    """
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
    except (TypeError, ValueError) as exc:
        result.unlit = None
        result.conflicts = None
        result.deviation = None
        result.weighted_error = None
        result.message = " ".join(filter(None, [
            result.message,
            f"Placement could not be evaluated: {exc}",
        ]))
    else:
        result.unlit = breakdown.unlit
        result.conflicts = breakdown.conflicts
        result.deviation = breakdown.deviation
        if algorithm_name in ("GA", "MA"):
            w = config.weights
            result.weighted_error = (
                w[0] * breakdown.unlit
                + w[1] * breakdown.conflicts
                + w[2] * breakdown.deviation
            )
        else:
            result.weighted_error = None

    if result.status == SOLVED and not result.validated:
        result.status = NOT_FOUND
        detail = "Solver returned SOLVED, but independent validation failed."
        result.message = " ".join(filter(None, [result.message, detail]))
    elif result.status == PROVEN_UNSOLVABLE and algorithm_name != "Backtracking":
        result.status = NOT_FOUND
        detail = (
            f"Solver {algorithm_name!r} returned PROVEN_UNSOLVABLE, "
            "but only 'Backtracking' may return PROVEN_UNSOLVABLE."
        )
        result.message = " ".join(filter(None, [result.message, detail]))

    return result


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _sanitize_csv_cell(value: object) -> object:
    """Neutralize leading spreadsheet formula characters in string CSV cells."""
    if isinstance(value, str) and value:
        stripped = value.lstrip(" \t\r\n")
        if value[0] in _CSV_FORMULA_PREFIXES or (
            stripped and stripped[0] in _CSV_FORMULA_PREFIXES
        ):
            return "'" + value
    return value


def _result_row(puzzle: Puzzle, result: SolverResult) -> dict:
    return {
        "puzzle": _sanitize_csv_cell(puzzle.name),
        "size": f"{puzzle.rows}x{puzzle.cols}",
        "difficulty": _sanitize_csv_cell(puzzle.difficulty),
        "expected status": _sanitize_csv_cell(puzzle.expected),
        "algorithm": _sanitize_csv_cell(result.algorithm),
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
    base_seed: Optional[int] = None,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    progress: Optional[Callable[[str], None]] = None,
    history_folder: Optional[str | Path] = None,
    exclude_subdirs: Optional[Iterable[str]] = None,
) -> Path:
    """Run selected algorithms over every .txt puzzle found recursively.

    Seed handling:
      - ``base_seed`` is the base for per-run seeds: run *i* uses
        ``base_seed + i``.
      - If ``base_seed`` is not given, it falls back to ``config.seed`` (when
        provided) or 0, so that callers who set ``config.seed`` get the
        expected reproducibility without also having to pass ``base_seed``.

    Puzzle files that cannot be loaded are logged and skipped. Algorithms
    whose solver is not implemented yet are logged and skipped. A solver whose
    module exists but fails to import raises SolverLoadError immediately
    (before any CSV is written).

    If a *running* solver crashes with an unexpected exception, the error is
    logged at ERROR level, a sentinel row (status ``SOLVER_ERROR``) is written
    to the CSV so the file stays well-formed, and the benchmark continues.

    ``progress`` (optional) is called with one text line after every run, so a
    long benchmark can show that it is alive. The CSV is flushed after every
    row, so a partial file survives an interrupted run.

    ``history_folder`` (optional): for every run that recorded a convergence
    history (GA/MA with ``record_history``), save a PNG there. Needs
    matplotlib; if it is missing, a warning is logged and plots are skipped.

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

    runnable = []
    for name in selected:
        solver = ALGORITHMS[name]
        error_type = getattr(solver, "unavailable_error", None)
        if error_type is None:
            runnable.append(name)
        elif error_type is SolverUnavailableError:
            logger.warning("Skipping %s: %s", name, solver.unavailable_reason)
        else:
            logger.error("Failed to load %s: %s", name, solver.unavailable_reason)
            solver(None, None)
    selected = runnable

    base_config = config if config is not None else SolverConfig(time_limit=10.0)

    if base_seed is not None:
        effective_base_seed = base_seed
    elif base_config.seed is not None:
        effective_base_seed = base_config.seed
    else:
        effective_base_seed = 0

    excluded = set(exclude_subdirs) if exclude_subdirs is not None else set()
    puzzle_paths = sorted(
        path for path in folder.rglob("*.txt")
        if not excluded.intersection(path.relative_to(folder).parts[:-1])
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not puzzle_paths:
        logger.warning(
            "No .txt puzzle files found in %s — the output CSV will contain "
            "only the header row.",
            folder,
        )

    total = len(puzzle_paths) * len(selected) * runs
    done = 0
    plots_enabled = history_folder is not None
    used_plot_stems: set[str] = set()

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        csv_file.flush()
        for puzzle_path in puzzle_paths:
            try:
                puzzle = load_puzzle(puzzle_path)
            except (PuzzleFormatError, OSError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Skipping invalid puzzle file %s: %s", puzzle_path, exc
                )
                continue
            for algorithm_name in selected:
                for run_index in range(runs):
                    run_seed = effective_base_seed + run_index
                    run_config = replace(base_config, seed=run_seed)
                    run_started = time.perf_counter()
                    try:
                        result = run_one(puzzle, algorithm_name, run_config)
                    except (SolverUnavailableError, SolverLoadError):
                        raise
                    except Exception as exc:
                        elapsed = time.perf_counter() - run_started
                        logger.error(
                            "Solver %s crashed on puzzle %s run %d (seed %d) "
                            "after %.6fs: %s",
                            algorithm_name,
                            puzzle.name,
                            run_index,
                            run_seed,
                            elapsed,
                            exc,
                            exc_info=True,
                        )
                        crash_row = {col: "" for col in CSV_COLUMNS}
                        crash_row.update({
                            "puzzle": _sanitize_csv_cell(puzzle.name),
                            "size": f"{puzzle.rows}x{puzzle.cols}",
                            "difficulty": _sanitize_csv_cell(puzzle.difficulty),
                            "expected status": _sanitize_csv_cell(puzzle.expected),
                            "algorithm": _sanitize_csv_cell(algorithm_name),
                            "seed": run_seed,
                            "status": "SOLVER_ERROR",
                            "validated": False,
                            "elapsed seconds": f"{elapsed:.6f}",
                            "bulbs": "",
                        })
                        writer.writerow(crash_row)
                        csv_file.flush()
                        done += 1
                        if progress is not None:
                            progress(
                                f"[{done}/{total}] {puzzle.name} "
                                f"{algorithm_name} seed={run_seed}: SOLVER_ERROR"
                            )
                        continue
                    writer.writerow(_result_row(puzzle, result))
                    csv_file.flush()
                    done += 1
                    if progress is not None:
                        progress(
                            f"[{done}/{total}] {puzzle.name} {algorithm_name} "
                            f"seed={run_seed}: {result.status} "
                            f"({result.elapsed_seconds:.2f} s)"
                        )
                    if plots_enabled and result.history:
                        plots_enabled = _save_history_plot(
                            puzzle, result, run_seed, history_folder, used_plot_stems
                        )

    return output


def _save_history_plot(
    puzzle: Puzzle,
    result: SolverResult,
    seed: int,
    folder: str | Path,
    used_stems: Optional[set[str]] = None,
) -> bool:
    """Save one convergence PNG (file name includes the seed).

    Uses matplotlib's Figure without pyplot, so no window or global state is
    created. Returns False if matplotlib is not installed (the caller then
    stops trying), True otherwise.
    """
    try:
        from matplotlib.figure import Figure
    except ImportError:
        logger.warning(
            "matplotlib is not installed: convergence plots are skipped. "
            "Install it with 'pip install matplotlib'."
        )
        return False

    destination = Path(folder)
    destination.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(6.4, 4.0))
    axis = figure.subplots()
    gens = range(1, len(result.history) + 1)
    axis.plot(gens, result.history, label="Best error", linewidth=2)
    if result.mean_history and len(result.mean_history) == len(result.history):
        axis.plot(
            gens, result.mean_history, label="Mean population error",
            linestyle="--", alpha=0.8,
        )
        axis.legend()
    axis.set_title(f"{result.algorithm} - {puzzle.name} (seed {seed})")
    axis.set_xlabel("Generation (1 = initial population)")
    axis.set_ylabel("Weighted error")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    safe_name = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in f"{puzzle.name}_{result.algorithm}_seed{seed}"
    )
    stem = safe_name
    if used_stems is not None:
        suffix = 2
        while stem in used_stems:
            stem = f"{safe_name}_{suffix}"
            suffix += 1
        used_stems.add(stem)
    figure.savefig(destination / f"{stem}.png", dpi=120)
    return True


def plot_convergence(
    results: Iterable[SolverResult],
    output_folder: Optional[str | Path] = None,
):
    """Create one matplotlib convergence figure per result with history.

    Matplotlib is optional. Returns the list of figures; raises a clear
    ImportError if plotting was requested without matplotlib installed.
    """
    try:
        from matplotlib.figure import Figure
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
        figure = Figure()
        axis = figure.subplots()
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
