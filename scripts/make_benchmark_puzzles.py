"""
make_benchmark_puzzles.py
=========================
Purpose:
    Generate a reproducible benchmark set of random Akari puzzles and save them
    in the project's puzzle folders (puzzles/7x7, puzzles/10x10, puzzles/14x14),
    ready for ``python main.py --benchmark``.

Every puzzle comes from ``puzzle_generator.generate_grid`` (solvable by
construction) and its planted solution is re-checked with the independent
validator before the file is written. Seeds are fixed, so running this script
again on a clean folder produces the same puzzles.

Usage:
    python make_benchmark_puzzles.py                # 10 puzzles per level
    python make_benchmark_puzzles.py --count 5      # 5 per level
    python make_benchmark_puzzles.py --force        # overwrite existing files

Note: generated puzzles are solvable but are NOT guaranteed to have a unique
solution (published Akari puzzles usually do). Mention this in the report.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from akari.core.generator import LEVELS, generate_grid, grid_to_puzzle, puzzle_to_text
from akari.core.validator import validate_solution

PUZZLES_DIR = Path(__file__).resolve().parent.parent / "puzzles" / "generated"
BASE_SEED = 20260
DEFAULT_DESCRIPTION = (
    "Generate a reproducible benchmark set of random solvable Akari puzzles "
    "in puzzles/generated/7x7, puzzles/generated/10x10, and puzzles/generated/14x14."
)


def build_parser() -> argparse.ArgumentParser:
    doc_parts = (__doc__ or "").split("\n\n")
    description = (
        doc_parts[1].strip()
        if len(doc_parts) > 1 and doc_parts[1].strip()
        else DEFAULT_DESCRIPTION
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--count", type=int, default=10,
                        help="Puzzles per level (default 10).")
    parser.add_argument("--seed", type=int, default=BASE_SEED,
                        help="Base seed; puzzle i of a level uses seed + i.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite files that already exist.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.count < 1:
        raise SystemExit("--count must be at least 1")

    written = skipped = 0
    for level, (rows, cols) in LEVELS.items():
        folder = PUZZLES_DIR / f"{rows}x{cols}"
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(1, args.count + 1):
            name = f"gen_{rows}x{cols}_{index:02d}"
            path = folder / f"{name}.txt"
            if path.exists() and not args.force:
                skipped += 1
                continue
            rng = random.Random(args.seed + rows * 1000 + index)
            grid, planted = generate_grid(rows, cols, rng)
            puzzle = grid_to_puzzle(grid, name, level.lower(), "solvable")
            if not validate_solution(puzzle, planted).valid:
                raise SystemExit(f"{name}: planted solution is not valid")
            text = puzzle_to_text(name, level.lower(), "solvable", grid)
            path.write_text(text, encoding="utf-8", newline="\n")
            written += 1

    print(f"Written: {written}, skipped (already exist): {skipped}")
    print(f"Folder: {PUZZLES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
