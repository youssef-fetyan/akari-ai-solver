"""Verification tests for the public benchmark puzzles in ``puzzles/public/``."""
from __future__ import annotations

from pathlib import Path

import pytest

from akari.solvers.backtracking import solve_backtracking
from akari.core.engine import load_puzzle
from akari.core.types import SOLVED, SolverConfig
from akari.core.validator import validate_solution

PUBLIC_DIR = Path(__file__).resolve().parents[2] / "puzzles" / "public"
PUBLIC_FILES = sorted(PUBLIC_DIR.glob("*.txt"))


def test_public_puzzle_suite_has_five_puzzles_and_sources():
    assert len(PUBLIC_FILES) == 5
    assert (PUBLIC_DIR / "SOURCES.md").is_file()


@pytest.mark.parametrize("puzzle_path", PUBLIC_FILES, ids=lambda p: p.name)
def test_public_puzzle_parses_and_is_solved_and_validated(puzzle_path: Path):
    puzzle = load_puzzle(puzzle_path)
    assert puzzle.expected == "solvable"
    assert (puzzle.rows, puzzle.cols) in {(7, 7), (10, 10), (14, 14)}

    result = solve_backtracking(puzzle, SolverConfig(time_limit=10.0))
    assert result.status == SOLVED

    report = validate_solution(puzzle, result.placement)
    assert report.valid, f"{puzzle_path.name} failed validation: {report.violations}"
