"""
run_experiments.py
==================
Purpose:
    Parameter study for the report: change ONE setting at a time (all others
    stay at their defaults) and measure how GA / MA behave on the same puzzles
    with the same seeds.

Experiments (name -> what changes):
    population  GA population size: 20, 50, 100 (default), 200, 400
    mutation    GA mutation rate as a multiple of 1/genes: 0.5x, 1x (default), 2x, 5x
    crossover   GA crossover rate: 0.0, 0.4, 0.8 (default), 1.0
    weights     GA fitness weights (unlit, conflicts, deviation):
                (1,1,1) default, (3,1,1), (1,3,1), (1,1,3)
    repair      MA repair rate: 0.0, 0.1, 0.25, 0.5, 1.0 (default).
                0.0 means the MA never repairs, i.e. it behaves like the plain GA.

Usage (run from the project root):
    python run_experiments.py
    python run_experiments.py --only repair population
    python run_experiments.py --limit-puzzles 4 --runs 2 --time-limit 2   # quick

Defaults: puzzles/10x10, 3 runs (seeds 0, 1, 2) per puzzle, 3 s time limit.
The same puzzles and seeds are used for every setting. The default setting is
run once and reused in every table that contains it.

Output (results/experiments/):
    raw_runs.csv         one row per run
    summary.csv          one row per (experiment, value)
    summary.md           the tables, ready to paste into the report

Reading the tables:
    * Success = runs that reached a validated SOLVED within the time limit, so
      it depends on --time-limit. Quote the limit next to any number you report.
    * "Median evals (solved)" only looks at solved runs; "-" means none solved.
    * "Mean violations left (unsolved)" is unlit + conflicts + deviation of the
      best placement in unsolved runs. It is unweighted, so it can be compared
      across different weight settings.
    * With few runs per setting, small differences are noise.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path
from typing import Optional

DEFAULT_PUZZLES = Path("puzzles") / "10x10"
DEFAULT_OUT_DIR = Path("results") / "experiments"

EXPERIMENTS: dict[str, tuple[str, str, list[tuple[str, dict]]]] = {
    "population": ("GA", "GA population size", [
        ("20", {"population_size": 20}),
        ("50", {"population_size": 50}),
        ("100 (default)", {}),
        ("200", {"population_size": 200}),
        ("400", {"population_size": 400}),
    ]),
    "mutation": ("GA", "GA mutation rate (multiple of 1/genes)", [
        ("0.5x", {"mutation_factor": 0.5}),
        ("1x (default)", {}),
        ("2x", {"mutation_factor": 2.0}),
        ("5x", {"mutation_factor": 5.0}),
    ]),
    "crossover": ("GA", "GA crossover rate", [
        ("0.0", {"crossover_rate": 0.0}),
        ("0.4", {"crossover_rate": 0.4}),
        ("0.8 (default)", {}),
        ("1.0", {"crossover_rate": 1.0}),
    ]),
    "weights": ("GA", "GA fitness weights (unlit, conflicts, deviation)", [
        ("(1,1,1) (default)", {}),
        ("(3,1,1)", {"weights": (3, 1, 1)}),
        ("(1,3,1)", {"weights": (1, 3, 1)}),
        ("(1,1,3)", {"weights": (1, 1, 3)}),
    ]),
    "repair": ("MA", "MA repair rate", [
        ("0.0 (plain GA)", {"repair_rate": 0.0}),
        ("0.1", {"repair_rate": 0.1}),
        ("0.25", {"repair_rate": 0.25}),
        ("0.5", {"repair_rate": 0.5}),
        ("1.0 (default)", {}),
    ]),
}

TABLE_COLUMNS = [
    "Value", "Runs", "Solved", "Success",
    "Median evals (solved)", "Mean time (s)", "Mean violations left (unsolved)",
]


def load_puzzles(folder: Path, limit: Optional[int]) -> list:
    from puzzle_engine import load_puzzle

    if not folder.is_dir():
        raise SystemExit(f"Puzzle folder not found: {folder}")
    paths = sorted(folder.glob("*.txt"))
    if not paths:
        raise SystemExit(f"No .txt puzzles in {folder}")
    if limit is not None:
        paths = paths[:limit]
    return [load_puzzle(path) for path in paths]


def build_config(puzzle, overrides: dict, time_limit: float, seed: int):
    from solver_types import SolverConfig

    values = dict(overrides)
    factor = values.pop("mutation_factor", None)
    if factor is not None:
        genes = max(1, len(puzzle.eligible_cells))
        values["mutation_rate"] = min(1.0, factor / genes)
    return SolverConfig(time_limit=time_limit, seed=seed, **values)


def describe(overrides: dict) -> str:
    if not overrides:
        return "default"
    return ";".join(f"{key}={value}" for key, value in sorted(overrides.items()))


def run_setting(puzzles, algorithm: str, overrides: dict, runs: int,
                base_seed: int, time_limit: float) -> list[dict]:
    from benchmark import run_one

    rows = []
    for puzzle in puzzles:
        for index in range(runs):
            seed = base_seed + index
            started = time.perf_counter()
            try:
                config = build_config(puzzle, overrides, time_limit, seed)
                result = run_one(puzzle, algorithm, config)
            except Exception as error:
                rows.append({
                    "algorithm": algorithm, "setting": describe(overrides),
                    "puzzle": puzzle.name, "seed": seed, "status": "SOLVER_ERROR",
                    "solved": False, "seconds": time.perf_counter() - started,
                    "evaluations": "", "generations": "", "violations": "",
                    "message": f"{type(error).__name__}: {error}",
                })
                continue
            parts = (result.unlit, result.conflicts, result.deviation)
            violations = "" if any(p is None for p in parts) else sum(parts)
            rows.append({
                "algorithm": algorithm, "setting": describe(overrides),
                "puzzle": puzzle.name, "seed": seed, "status": result.status,
                "solved": result.status == "SOLVED" and result.validated is True,
                "seconds": result.elapsed_seconds,
                "evaluations": result.evaluations,
                "generations": result.generations,
                "violations": violations, "message": "",
            })
    return rows


def summarise(rows: list[dict]) -> dict:
    solved = [r for r in rows if r["solved"]]
    unsolved = [r for r in rows if not r["solved"] and r["violations"] != ""]
    evals = [r["evaluations"] for r in solved if r["evaluations"] != ""]
    return {
        "runs": len(rows),
        "solved": len(solved),
        "success": len(solved) / len(rows),
        "median_evals": statistics.median(evals) if evals else None,
        "mean_time": statistics.fmean(r["seconds"] for r in rows),
        "mean_violations": (
            statistics.fmean(r["violations"] for r in unsolved) if unsolved else None
        ),
    }


def _cells(label: str, stats: dict) -> list[str]:
    def number(value, fmt):
        return "-" if value is None else format(value, fmt)

    return [
        label,
        str(stats["runs"]),
        str(stats["solved"]),
        f"{100 * stats['success']:.0f}%",
        number(stats["median_evals"], ".3g"),
        number(stats["mean_time"], ".3g"),
        number(stats["mean_violations"], ".3g"),
    ]


def print_table(title: str, lines: list[list[str]]) -> None:
    widths = [
        max(len(TABLE_COLUMNS[i]), *(len(line[i]) for line in lines))
        for i in range(len(TABLE_COLUMNS))
    ]
    print(f"\n{title}")
    print("  ".join(c.ljust(w) for c, w in zip(TABLE_COLUMNS, widths)))
    print("  ".join("-" * w for w in widths))
    for line in lines:
        print("  ".join(c.ljust(w) for c, w in zip(line, widths)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-factor-at-a-time parameter study for GA and MA."
    )
    parser.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS),
                        help="Run only these experiments (default: all).")
    parser.add_argument("--puzzles", type=Path, default=DEFAULT_PUZZLES,
                        help="Folder with .txt puzzles (default puzzles/10x10).")
    parser.add_argument("--limit-puzzles", type=int, default=None,
                        help="Use only the first N puzzles of the folder.")
    parser.add_argument("--runs", type=int, default=3,
                        help="Runs (seeds) per puzzle and setting (default 3).")
    parser.add_argument("--seed", type=int, default=0,
                        help="First seed; run k uses seed + k (default 0).")
    parser.add_argument("--time-limit", type=float, default=3.0,
                        help="Seconds per run (default 3).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    if args.time_limit <= 0:
        raise SystemExit("--time-limit must be greater than zero")
    if args.limit_puzzles is not None and args.limit_puzzles < 1:
        raise SystemExit("--limit-puzzles must be at least 1")

    chosen = args.only or list(EXPERIMENTS)
    puzzles = load_puzzles(args.puzzles, args.limit_puzzles)

    unique: dict[tuple, tuple[str, dict]] = {}
    for name in chosen:
        algorithm, _title, settings = EXPERIMENTS[name]
        for _label, overrides in settings:
            key = (algorithm, describe(overrides))
            unique.setdefault(key, (algorithm, overrides))

    runs_per_setting = len(puzzles) * args.runs
    worst_case = len(unique) * runs_per_setting * args.time_limit
    print(
        f"{len(unique)} settings x {len(puzzles)} puzzles x {args.runs} runs "
        f"= {len(unique) * runs_per_setting} runs, time limit {args.time_limit:g} s."
    )
    print(f"Worst case (every run times out): about {worst_case / 60:.0f} minutes.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "raw_runs.csv"
    raw_columns = ["algorithm", "setting", "puzzle", "seed", "status", "solved",
                   "seconds", "evaluations", "generations", "violations", "message"]
    stats_by_key: dict[tuple, dict] = {}
    started = time.perf_counter()

    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_columns)
        writer.writeheader()
        for number, (key, (algorithm, overrides)) in enumerate(unique.items(), 1):
            rows = run_setting(puzzles, algorithm, overrides, args.runs,
                               args.seed, args.time_limit)
            writer.writerows(rows)
            handle.flush()
            stats_by_key[key] = summarise(rows)
            stats = stats_by_key[key]
            print(
                f"[{number}/{len(unique)}] {algorithm} {describe(overrides)}: "
                f"{stats['solved']}/{stats['runs']} solved "
                f"({time.perf_counter() - started:.0f} s elapsed)",
                flush=True,
            )

    summary_rows = []
    markdown = []
    for name in chosen:
        algorithm, title, settings = EXPERIMENTS[name]
        lines = []
        for label, overrides in settings:
            cells = _cells(label, stats_by_key[(algorithm, describe(overrides))])
            lines.append(cells)
            summary_rows.append([name, algorithm, *cells])
        print_table(title, lines)
        markdown.append(f"### {title}\n")
        markdown.append("| " + " | ".join(TABLE_COLUMNS) + " |")
        markdown.append("|" + "|".join("---" for _ in TABLE_COLUMNS) + "|")
        markdown.extend("| " + " | ".join(line) + " |" for line in lines)
        markdown.append("")

    with (args.out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(["Experiment", "Algorithm", *TABLE_COLUMNS])
        csv_writer.writerows(summary_rows)
    note = (
        f"Puzzles: {args.puzzles} ({len(puzzles)} used), {args.runs} runs each "
        f"(seeds {args.seed}..{args.seed + args.runs - 1}), time limit "
        f"{args.time_limit:g} s per run.\n"
    )
    (args.out_dir / "summary.md").write_text(
        note + "\n" + "\n".join(markdown) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\nSaved: {raw_path}, summary.csv and summary.md in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
