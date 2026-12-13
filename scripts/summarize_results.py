"""
summarize_results.py
====================
Purpose:
    Turn the benchmark CSV into the tables the report needs, and draw one
    convergence chart that puts GA and MA on the same axes.

Usage (run from the project root):
    python summarize_results.py
        Summary per puzzle size and algorithm from results/benchmark_results.csv.
        Prints a table and writes results/summary.csv and results/summary.md.

    python summarize_results.py --csv results/other_run.csv --out-dir results
        Same, for another CSV.

    python summarize_results.py --overlay puzzles/14x14/gen_14x14_02.txt
        Runs GA and MA once on that puzzle (same seed) and saves one PNG with
        both convergence curves. Options: --seed (default 0), --time-limit
        (default 10). Needs matplotlib.

    python summarize_results.py --performance
        Runs GA and MA on the first few puzzles of each size (default 7x7,
        10x10, 14x14; 3 puzzles x 3 seeds each) and saves TWO figures, one per
        algorithm, with one panel per size: best weighted error per generation
        (each run, mean over runs, best run).
          results/ga_performance_across_generations.png
          results/ma_performance_across_generations.png
        Options: --sizes, --puzzles-per-size, --runs, --puzzles-dir,
        --time-limit (default 10), --seed. Needs matplotlib.

Notes on reading the table:
    * "Success" counts runs with the right verdict: SOLVED (validated) when the
      puzzle is expected to be solvable, PROVEN_UNSOLVABLE when it is expected
      to be unsolvable, and undefined ("-" / empty in CSV) when expected is
      "unknown". Puzzles with different "expected" values are summarised in
      separate rows, so unsolvable edge cases do not drag down a size.
    * "Errors" counts SOLVER_ERROR rows; errored runs are excluded from timing,
      effort, and unsolved-error aggregates so crashes do not distort metrics.
    * "Mean time" includes completed runs that stopped at the time limit, so a
      GA that mostly times out shows a mean close to the limit. Read it
      together with "Success" and "Mean time, solved".
    * "Mean final error (unsolved)" is the weighted error of the best
      placement in completed runs that did not reach SOLVED (GA/MA only).
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_CSV = Path("results") / "benchmark_results.csv"
DEFAULT_OUT_DIR = Path("results")
ALGORITHM_ORDER = ("Backtracking", "GA", "MA")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")

COLUMNS = [
    ("size", "Size"),
    ("expected", "Expected"),
    ("algorithm", "Algorithm"),
    ("runs", "Runs"),
    ("solved", "Solved"),
    ("proved", "Proved unsolvable"),
    ("timeout", "Timeout"),
    ("errors", "Errors"),
    ("success", "Success"),
    ("mean_time", "Mean time (s)"),
    ("median_time", "Median time (s)"),
    ("mean_time_solved", "Mean time, solved (s)"),
    ("median_evals", "Median evals"),
    ("median_gens", "Median gens"),
    ("median_nodes", "Median nodes"),
    ("mean_error_unsolved", "Mean final error (unsolved)"),
]


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"CSV has no result rows: {path}")
    return rows


def _size_key(size: str) -> tuple[int, str]:
    head = size.split("x")[0]
    return (int(head) if head.isdigit() else 10**6, size)


def _algorithm_key(name: str) -> tuple[int, str]:
    if name in ALGORITHM_ORDER:
        return (ALGORITHM_ORDER.index(name), name)
    return (len(ALGORITHM_ORDER), name)


def _mean(values: list[float]):
    return statistics.fmean(values) if values else None


def _median(values: list[float]):
    return statistics.median(values) if values else None


def _numbers(items: list[dict[str, str]], column: str) -> list[float]:
    return [float(row[column]) for row in items if row.get(column, "") != ""]


def _sanitize_csv_cell(value: object) -> object:
    if isinstance(value, str) and value:
        stripped = value.lstrip(" \t\r\n")
        if value[0] in _CSV_FORMULA_PREFIXES or (
            stripped and stripped[0] in _CSV_FORMULA_PREFIXES
        ):
            return "'" + value
    return value


def summarize(rows: list[dict[str, str]]) -> list[dict]:
    """One summary row per (size, expected, algorithm), in a readable order."""
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        expected = row.get("expected status", "") or "unknown"
        groups[(row["size"], expected, row["algorithm"])].append(row)

    summary = []
    for (size, expected, algorithm) in sorted(
        groups,
        key=lambda key: (_size_key(key[0]), key[1], _algorithm_key(key[2])),
    ):
        items = groups[(size, expected, algorithm)]
        error_rows = [r for r in items if r["status"] == "SOLVER_ERROR"]
        completed = [r for r in items if r["status"] != "SOLVER_ERROR"]
        solved = [
            r for r in completed
            if r["status"] == "SOLVED" and r["validated"] == "True"
        ]
        proved = [r for r in completed if r["status"] == "PROVEN_UNSOLVABLE"]
        if expected == "solvable":
            success: Optional[float] = len(solved) / len(items)
        elif expected == "unsolvable":
            success = len(proved) / len(items)
        else:
            success = None
        unsolved = [r for r in completed if r not in solved]
        is_bt = algorithm == "Backtracking"
        summary.append({
            "size": size,
            "expected": expected,
            "algorithm": algorithm,
            "runs": len(items),
            "solved": len(solved),
            "proved": len(proved),
            "timeout": sum(r["status"] == "TIMEOUT" for r in completed),
            "errors": len(error_rows),
            "success": success,
            "mean_time": _mean(_numbers(completed, "elapsed seconds")),
            "median_time": _median(_numbers(completed, "elapsed seconds")),
            "mean_time_solved": _mean(_numbers(solved, "elapsed seconds")),
            "median_evals": None if is_bt else _median(_numbers(completed, "evaluations")),
            "median_gens": None if is_bt else _median(_numbers(completed, "generations")),
            "median_nodes": _median(_numbers(completed, "nodes")) if is_bt else None,
            "mean_error_unsolved": _mean(_numbers(unsolved, "weighted error")),
        })
    return summary


def _text(key: str, value) -> str:
    if value is None:
        return "-"
    if key == "success":
        return f"{100 * value:.0f}%"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _as_text_rows(summary: list[dict]) -> list[list[str]]:
    return [[_text(key, row[key]) for key, _title in COLUMNS] for row in summary]


def _as_csv_rows(summary: list[dict]) -> list[list[object]]:
    csv_rows: list[list[object]] = []
    for row in summary:
        csv_row: list[object] = []
        for key, _title in COLUMNS:
            value = row[key]
            if value is None:
                csv_row.append("")
            elif isinstance(value, str):
                csv_row.append(_sanitize_csv_cell(value))
            else:
                csv_row.append(value)
        csv_rows.append(csv_row)
    return csv_rows


def print_table(summary: list[dict]) -> None:
    header = [title for _key, title in COLUMNS]
    body = _as_text_rows(summary)
    widths = [
        max([len(header[i]), *(len(line[i]) for line in body)])
        for i in range(len(header))
    ]

    def show(cells: list[str]) -> None:
        print("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)))

    show(header)
    show(["-" * width for width in widths])
    for line in body:
        show(line)


def write_summary_files(summary: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    header = [title for _key, title in COLUMNS]
    csv_body = _as_csv_rows(summary)
    md_body = _as_text_rows(summary)

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(csv_body)

    md_path = out_dir / "summary.md"
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(line) + " |" for line in md_body),
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return csv_path, md_path


def plot_overlay(puzzle_path: Path, seed: int, time_limit: float, out_dir: Path) -> Path:
    """Run GA and MA once on one puzzle and plot both convergence curves."""
    try:
        from matplotlib.figure import Figure
    except ImportError:
        raise SystemExit(
            "The overlay chart needs matplotlib. Install it with "
            "'pip install matplotlib'."
        ) from None

    from akari.evaluation.benchmark import run_one
    from akari.core.engine import load_puzzle
    from akari.core.types import SolverConfig

    puzzle = load_puzzle(puzzle_path)
    config = SolverConfig(time_limit=time_limit, seed=seed, record_history=True)
    results = {name: run_one(puzzle, name, config) for name in ("GA", "MA")}

    figure = Figure(figsize=(7.2, 4.4))
    axis = figure.subplots()
    longest = max(len(result.history) for result in results.values())
    for name, result in results.items():
        generations = range(1, len(result.history) + 1)
        axis.plot(
            generations, result.history,
            marker="o" if len(result.history) <= 15 else None,
            label=f"{name}: {result.status}, {result.elapsed_seconds:.2f} s, "
                  f"{result.generations} generations",
        )
    log_x = longest >= 50
    if log_x:
        axis.set_xscale("log")
    axis.set_title(f"GA vs MA on {puzzle.name} (seed {seed})")
    axis.set_xlabel(
        "Generation (log scale; 1 = initial population)" if log_x
        else "Generation (1 = initial population)"
    )
    axis.set_ylabel("Best weighted error")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"convergence_GA_vs_MA_{puzzle.name}_seed{seed}.png"
    figure.savefig(path, dpi=130)
    return path


def plot_separate(
    puzzle_path: Path, seed: int, time_limit: float, out_dir: Path
) -> tuple[Path, Path]:
    """Run GA and MA on one puzzle and save SEPARATE per-generation performance plots."""
    try:
        from matplotlib.figure import Figure
    except ImportError:
        raise SystemExit(
            "Convergence plots need matplotlib. Install it with "
            "'pip install matplotlib'."
        ) from None

    from akari.evaluation.benchmark import run_one
    from akari.core.engine import load_puzzle
    from akari.core.types import SolverConfig

    puzzle = load_puzzle(puzzle_path)
    config = SolverConfig(time_limit=time_limit, seed=seed, record_history=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"GA": ("#1e88e5", "#90caf9"), "MA": ("#43a047", "#a5d6a7")}
    paths: list[Path] = []

    for name in ("GA", "MA"):
        result = run_one(puzzle, name, config)
        figure = Figure(figsize=(7.0, 4.2))
        axis = figure.subplots()
        generations = range(1, len(result.history) + 1)
        primary, secondary = colors[name]
        marker = "o" if len(result.history) <= 20 else None
        axis.plot(
            generations, result.history, color=primary, linewidth=2.0,
            marker=marker, markersize=4, label="Best weighted error",
        )
        if result.mean_history and len(result.mean_history) == len(result.history):
            axis.plot(
                generations, result.mean_history, color=secondary,
                linewidth=1.5, linestyle="--", label="Population mean error",
            )
        axis.set_title(
            f"{name} Performance on {puzzle.name} (seed {seed}) — "
            f"{result.status} in {result.generations} gens ({result.elapsed_seconds:.2f} s)"
        )
        axis.set_xlabel("Generation (1 = initial population)")
        axis.set_ylabel("Weighted error (lower is better)")
        axis.set_ylim(bottom=0)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()

        path = out_dir / f"performance_{name}_{puzzle.name}_seed{seed}.png"
        figure.savefig(path, dpi=140)
        paths.append(path)

    return paths[0], paths[1]


def _carry_forward(histories: list[list[float]]) -> list[list[float]]:
    """Pad every history to the longest one by repeating its final value.

    A run that stopped early (solved, or out of time) keeps its final best
    error from then on, which is what "best so far" means.
    """
    longest = max(len(h) for h in histories)
    return [h + [h[-1]] * (longest - len(h)) for h in histories]


def collect_performance(
    algorithm: str,
    puzzles: list,
    seeds: Sequence[int],
    time_limit: float,
) -> list:
    """Run ``algorithm`` on every (puzzle, seed) with history recording."""
    from akari.evaluation.benchmark import run_one
    from akari.core.types import SolverConfig

    results = []
    for puzzle in puzzles:
        for seed in seeds:
            config = SolverConfig(time_limit=time_limit, seed=seed, record_history=True)
            results.append(run_one(puzzle, algorithm, config))
    return results


def plot_performance_across_generations(
    algorithm: str,
    results_by_size: dict[str, list],
    puzzles_per_size: int,
    out_dir: Path,
    dpi: int = 300,
) -> Path:
    """One figure for ``algorithm``: one panel per puzzle size.

    Each panel shows the best-so-far weighted error per generation for every
    run (thin lines), its mean over the runs of that size, and the best run
    (lowest error at each generation). Generation 1 is the initial population.
    """
    try:
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        raise SystemExit(
            "The performance plots need matplotlib. Install it with "
            "'pip install matplotlib'."
        ) from None

    sizes = list(results_by_size)
    figure = Figure(figsize=(5.4 * len(sizes), 5.2), layout="constrained")
    axes = figure.subplots(1, len(sizes), squeeze=False)[0]
    colour = {"GA": "#1f77b4", "MA": "#d95f02"}.get(algorithm, "#1f77b4")

    for axis, size in zip(axes, sizes):
        results = results_by_size[size]
        histories = _carry_forward([list(r.history) for r in results])
        generations = list(range(1, len(histories[0]) + 1))
        mean = [statistics.fmean(col) for col in zip(*histories)]
        best = [min(col) for col in zip(*histories)]
        solved = sum(r.status == "SOLVED" and r.validated is True for r in results)
        for history in histories:
            axis.plot(generations, history, color=colour, alpha=0.18, linewidth=1.0)
        marker = "o" if len(generations) <= 15 else None
        axis.plot(generations, mean, color=colour, linewidth=2.4, marker=marker)
        axis.plot(generations, best, color="black", linewidth=1.6, linestyle="--",
                  marker=marker, markersize=4)
        if len(generations) >= 50:
            axis.set_xscale("log")
            axis.set_xlabel("Generation (log scale; 1 = initial population)")
        else:
            axis.set_xlabel("Generation (1 = initial population)")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylabel("Best weighted error so far")
        axis.set_ylim(bottom=-0.05 * max(max(h) for h in histories))
        longest = max(r.generations for r in results)
        axis.set_title(
            f"{size}  ({len(results)} runs, {solved} solved,\n"
            f"max {longest} generation{'s' if longest != 1 else ''})",
            fontsize=11,
        )
        axis.grid(True, alpha=0.3)

    figure.legend(
        handles=[
            Line2D([], [], color=colour, alpha=0.4, linewidth=1.0, label="Individual run"),
            Line2D([], [], color=colour, linewidth=2.4, label="Mean over runs"),
            Line2D([], [], color="black", linewidth=1.6, linestyle="--",
                   label="Best run"),
        ],
        loc="outside lower center", ncol=3, frameon=False,
    )
    figure.suptitle(
        f"{algorithm}: weighted error across generations "
        f"({puzzles_per_size} puzzles per size; finished runs keep their final value)",
        fontsize=13,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{algorithm.lower()}_performance_across_generations.png"
    figure.savefig(path, dpi=dpi)
    return path


def plot_performance(
    puzzles_dir: Path,
    sizes: Sequence[str],
    puzzles_per_size: int,
    runs: int,
    seed: int,
    time_limit: float,
    out_dir: Path,
) -> list[Path]:
    """Run GA and MA on the same puzzles/seeds and save one figure for each."""
    from akari.core.engine import load_puzzle

    puzzles_by_size = {}
    for size in sizes:
        folder = puzzles_dir / size
        paths = sorted(folder.glob("*.txt"))[:puzzles_per_size]
        if not paths:
            raise SystemExit(f"No .txt puzzles in {folder}")
        puzzles_by_size[size] = [load_puzzle(path) for path in paths]

    seeds = range(seed, seed + runs)
    saved = []
    for algorithm in ("GA", "MA"):
        results_by_size = {
            size: collect_performance(algorithm, puzzles, seeds, time_limit)
            for size, puzzles in puzzles_by_size.items()
        }
        for size, results in results_by_size.items():
            solved = sum(r.status == "SOLVED" and r.validated is True for r in results)
            print(f"{algorithm} {size}: {solved}/{len(results)} solved")
        saved.append(plot_performance_across_generations(
            algorithm, results_by_size, puzzles_per_size, out_dir,
        ))
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarise a benchmark CSV, or draw GA/MA convergence charts."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="Benchmark CSV to summarise.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Where summary.csv, summary.md and charts go.")
    parser.add_argument("--overlay", type=Path, default=None, metavar="PUZZLE",
                        help="Puzzle file: run GA and MA on it and plot both curves on one chart.")
    parser.add_argument("--separate", type=Path, default=None, metavar="PUZZLE",
                        help="Puzzle file: run GA and MA and save separate GA and MA plots.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for --overlay / --separate / --performance (default 0).")
    parser.add_argument("--time-limit", type=float, default=10.0,
                        help="Time limit in seconds per run for --overlay / --separate / --performance (default 10).")
    parser.add_argument("--performance", action="store_true",
                        help="Run GA and MA on several puzzles per size and save the "
                             "two performance-across-generations figures.")
    parser.add_argument("--puzzles-dir", type=Path, default=Path("puzzles") / "generated",
                        help="Folder containing the size sub-folders (default puzzles/generated).")
    parser.add_argument("--sizes", nargs="+", default=["7x7", "10x10", "14x14"],
                        help="Size sub-folders to plot, one panel each.")
    parser.add_argument("--puzzles-per-size", type=int, default=3,
                        help="First N puzzles of each size folder (default 3).")
    parser.add_argument("--runs", type=int, default=3,
                        help="Seeds per puzzle for --performance (default 3).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.separate is not None:
        if not math.isfinite(args.time_limit) or args.time_limit <= 0:
            raise SystemExit("--time-limit must be a finite number greater than zero")
        ga_path, ma_path = plot_separate(args.separate, args.seed, args.time_limit, args.out_dir)
        print(f"Separate charts saved to: {ga_path} and {ma_path}")
        return 0

    if args.performance:
        if not math.isfinite(args.time_limit) or args.time_limit <= 0:
            raise SystemExit("--time-limit must be a finite number greater than zero")
        if args.puzzles_per_size < 1 or args.runs < 1:
            raise SystemExit("--puzzles-per-size and --runs must be at least 1")
        for path in plot_performance(args.puzzles_dir, args.sizes, args.puzzles_per_size,
                                     args.runs, args.seed, args.time_limit, args.out_dir):
            print(f"Chart saved to: {path}")
        return 0

    if args.overlay is not None:
        if not math.isfinite(args.time_limit) or args.time_limit <= 0:
            raise SystemExit("--time-limit must be a finite number greater than zero")
        path = plot_overlay(args.overlay, args.seed, args.time_limit, args.out_dir)
        print(f"Chart saved to: {path}")
        return 0

    summary = summarize(load_rows(args.csv))
    print_table(summary)
    csv_path, md_path = write_summary_files(summary, args.out_dir)
    print()
    print("Mean time includes runs that stopped at the time limit.")
    print(f"Saved: {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
