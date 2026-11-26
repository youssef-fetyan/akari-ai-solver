from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Akari puzzle solver: launch the GUI or run benchmarks."
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run batch benchmarks instead of launching the GUI.",
    )
    parser.add_argument("--puzzles", default="puzzles",
                        help="Folder containing .txt puzzle files.")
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
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--weights", type=float, nargs=3, default=(1, 1, 1),
                        metavar=("UNLIT", "CONFLICTS", "DEVIATION"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    if args.time_limit <= 0:
        raise SystemExit("--time-limit must be greater than zero")

    if args.benchmark:
        from benchmark import run_benchmark
        from solver_types import SolverConfig

        config = SolverConfig(
            time_limit=args.time_limit,
            # seed in config acts as a fallback base seed for run_benchmark
            # when base_seed is not given.  Here we also pass base_seed
            # explicitly so the CLI --seed flag is always respected.
            seed=args.seed,
            record_history=args.record_history,
            population_size=args.population_size,
            crossover_rate=args.crossover_rate,
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            repair_rate=args.repair_rate,
            max_nodes=args.max_nodes,
            weights=tuple(args.weights),
        )
        output = run_benchmark(
            puzzles_folder=args.puzzles,
            algorithms=args.algorithms,
            config=config,
            runs=args.runs,
            base_seed=args.seed,  # explicit: takes priority over config.seed
            output_path=args.out,
        )
        print(f"Benchmark results saved to: {output}")
        return 0

    from interface import launch_gui
    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
