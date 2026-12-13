from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from akari.core.types import (
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    PARENT_SELECTIONS,
    SURVIVOR_SELECTIONS,
)

_BENCHMARK_ONLY_FLAGS = frozenset({
    "--puzzles",
    "--exclude",
    "--algorithms",
    "--runs",
    "--seed",
    "--time-limit",
    "--out",
    "--record-history",
    "--population-size",
    "--crossover-rate",
    "--mutation-rate",
    "--max-generations",
    "--repair-rate",
    "--parent-selection",
    "--tournament-size",
    "--crossover-method",
    "--mutation-method",
    "--survivor-selection",
    "--elite-count",
    "--max-nodes",
    "--weights",
})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Akari puzzle solver: launch the GUI or run benchmarks."
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run batch benchmarks instead of launching the GUI.",
    )
    parser.add_argument(
        "--puzzles", default=None,
        help="Folder containing .txt puzzle files (default: puzzles, excluding edge_cases and custom).",
    )
    parser.add_argument(
        "--exclude", nargs="*", default=None,
        help="Subfolder names to skip when scanning --puzzles (default for omitted --puzzles: edge_cases custom).",
    )
    parser.add_argument(
        "--algorithms", nargs="+",
        choices=("Backtracking", "GA", "MA"),
        default=("Backtracking", "GA", "MA"),
        help="Algorithms to run in benchmark mode.",
    )
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of runs per puzzle and algorithm.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed; run i uses seed + i.")
    parser.add_argument("--time-limit", type=float, default=10.0,
                        help="Time limit in seconds per run.")
    parser.add_argument("--out", default="results/benchmark_results.csv",
                        help="Output CSV path.")
    parser.add_argument("--record-history", action="store_true",
                        help="Ask GA/MA to record convergence history.")
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--crossover-rate", type=float, default=None)
    parser.add_argument("--mutation-rate", type=float, default=None)
    parser.add_argument("--max-generations", type=int, default=None)
    parser.add_argument("--repair-rate", type=float, default=None)
    parser.add_argument("--parent-selection", choices=PARENT_SELECTIONS, default="tournament")
    parser.add_argument("--tournament-size", type=int, default=None)
    parser.add_argument("--crossover-method", choices=CROSSOVER_METHODS, default="two_point")
    parser.add_argument("--mutation-method", choices=MUTATION_METHODS, default="bit_flip")
    parser.add_argument("--survivor-selection", choices=SURVIVOR_SELECTIONS, default="generational")
    parser.add_argument("--elite-count", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--weights", type=float, nargs=3, default=(1, 1, 1),
                        metavar=("UNLIT", "CONFLICTS", "DEVIATION"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)

    if not args.benchmark:
        used_flags: list[str] = []
        for token in raw_argv:
            flag = token.partition("=")[0]
            if flag in _BENCHMARK_ONLY_FLAGS and flag not in used_flags:
                used_flags.append(flag)
        if used_flags:
            parser.error(
                f"Benchmark-only option(s) ({', '.join(used_flags)}) "
                "require --benchmark."
            )

    if args.benchmark:
        if args.runs < 1:
            parser.error("--runs must be at least 1")

        from akari.evaluation.benchmark import run_benchmark
        from akari.core.types import SolverConfig

        try:
            config = SolverConfig(
                time_limit=args.time_limit,
                seed=args.seed,
                record_history=args.record_history,
                population_size=args.population_size,
                crossover_rate=args.crossover_rate,
                mutation_rate=args.mutation_rate,
                max_generations=args.max_generations,
                repair_rate=args.repair_rate,
                parent_selection=args.parent_selection,
                tournament_size=args.tournament_size,
                crossover_method=args.crossover_method,
                mutation_method=args.mutation_method,
                survivor_selection=args.survivor_selection,
                elite_count=args.elite_count,
                max_nodes=args.max_nodes,
                weights=tuple(args.weights),
            )
        except ValueError as exc:
            parser.error(str(exc))

        puzzles_folder = args.puzzles if args.puzzles is not None else "puzzles"
        if args.exclude is not None:
            exclude_subdirs = tuple(args.exclude)
        elif args.puzzles is None:
            exclude_subdirs = ("edge_cases", "custom")
        else:
            exclude_subdirs = ()

        output = run_benchmark(
            puzzles_folder=puzzles_folder,
            algorithms=args.algorithms,
            config=config,
            runs=args.runs,
            base_seed=args.seed,
            output_path=args.out,
            progress=lambda line: print(line, flush=True),
            history_folder=(
                Path(args.out).parent / "convergence" if args.record_history else None
            ),
            exclude_subdirs=exclude_subdirs,
        )
        print(f"Benchmark results saved to: {output}")
        return 0

    from akari.gui import launch_gui
    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
