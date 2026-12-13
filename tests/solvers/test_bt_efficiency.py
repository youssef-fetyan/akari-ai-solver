"""
test_bt_efficiency.py
=====================
Efficiency / pruning regression tests for backtracking.py.

Mutation testing showed that deleting the "rule out segment peers after placing
a bulb" step made the search ~18,588x bigger on sample_easy while every
existing test still passed (they only check correctness, not search effort).
These tests pin that behaviour down.

Can be merged into the Backtracking section of test_solvers.py later.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers.backtracking import _BacktrackingSolver, _CellState, solve_backtracking
from akari.core.engine import parse_puzzle
from akari.core.types import NOT_FOUND, SOLVED, SolverConfig
from akari.core.validator import validate_solution

SAMPLE_EASY_TEXT = """name: sample_easy
difficulty: easy
expected: solvable

...1...
.#...0.
.......
1..#..1
.......
.0...#.
...1...
"""

SAMPLE_EASY_NODE_CAP = 20


def _cfg(**kw):
    kw.setdefault("time_limit", 10)
    return SolverConfig(**kw)


def test_sample_easy_solved_within_node_budget():
    """With a hard node limit, correct pruning still reaches SOLVED."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    result = solve_backtracking(puzzle, _cfg(max_nodes=SAMPLE_EASY_NODE_CAP))
    assert result.status == SOLVED, result.message
    assert result.nodes <= SAMPLE_EASY_NODE_CAP
    assert validate_solution(puzzle, result.placement).valid


def test_sample_easy_node_count_is_small_without_a_limit():
    """Same bound without max_nodes (the search must not rely on the limit)."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    result = solve_backtracking(puzzle, _cfg())
    assert result.status == SOLVED
    assert result.nodes <= SAMPLE_EASY_NODE_CAP
    assert result.backtracks <= result.nodes


def test_node_limit_is_respected_and_reports_not_found():
    """max_nodes=1 stops early with NOT_FOUND (never PROVEN_UNSOLVABLE)."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    result = solve_backtracking(puzzle, _cfg(max_nodes=1))
    assert result.status == NOT_FOUND
    assert result.nodes <= 1


def test_placing_a_bulb_rules_out_every_segment_peer():
    """After _place_bulb succeeds, all other cells it sees are RULED_OUT."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    checked = 0
    for cell in puzzle.eligible_cells:
        solver = _BacktrackingSolver(puzzle, _cfg())
        wi = puzzle.white_cells.index(cell)
        if not solver._place_bulb(wi):
            continue
        checked += 1
        assert solver._cell_state[wi] == _CellState.BULB
        for peer in solver._vis_eligible[wi]:
            if peer != wi:
                assert solver._cell_state[peer] == _CellState.RULED_OUT, (
                    f"peer {puzzle.white_cells[peer]} of {cell} not ruled out"
                )
    assert checked > 0


def test_undo_restores_the_exact_initial_state():
    """Place + undo returns every state array to its starting values."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    for cell in puzzle.eligible_cells:
        solver = _BacktrackingSolver(puzzle, _cfg())
        before = (
            list(solver._cell_state),
            list(solver._lit_count),
            solver._unlit_count,
            list(solver._avail_illum),
            list(solver._numbered_placed),
            list(solver._numbered_avail),
            solver._shortfall,
            set(solver._placement),
        )
        solver._place_bulb(puzzle.white_cells.index(cell))
        solver._undo(0)
        after = (
            list(solver._cell_state),
            list(solver._lit_count),
            solver._unlit_count,
            list(solver._avail_illum),
            list(solver._numbered_placed),
            list(solver._numbered_avail),
            solver._shortfall,
            set(solver._placement),
        )
        assert after == before, f"undo did not restore state after {cell}"
