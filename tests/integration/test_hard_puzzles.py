"""Verification tests for the hard benchmark puzzles in ``puzzles/hard/``."""
from __future__ import annotations

from pathlib import Path

import pytest

from akari.solvers.backtracking import solve_backtracking
from akari.core.engine import load_puzzle
from akari.core.types import SOLVED, SolverConfig
from akari.core.validator import validate_solution

HARD_DIR = Path(__file__).resolve().parents[2] / "puzzles" / "hard"
HARD_FILES = sorted(HARD_DIR.glob("*.txt"))


def test_hard_puzzle_suite_has_expected_count():
    assert 6 <= len(HARD_FILES) <= 8


@pytest.mark.parametrize("puzzle_path", HARD_FILES, ids=lambda p: p.name)
def test_hard_puzzle_is_solvable_valid_and_requires_branching(puzzle_path: Path):
    puzzle = load_puzzle(puzzle_path)
    assert puzzle.expected == "solvable"
    assert (puzzle.rows, puzzle.cols) in {(10, 10), (14, 14)}

    result = solve_backtracking(puzzle, SolverConfig(time_limit=10.0))
    assert result.status == SOLVED
    assert result.nodes > 50
    assert result.backtracks > 20

    report = validate_solution(puzzle, result.placement)
    assert report.valid, f"{puzzle_path.name} failed validation: {report.violations}"
