"""
test_phase1_ga_ma.py
====================
Regression tests for Phase 1 GA & MA scientific and algorithmic fixes:
  - PRNG stream parity between solve_ga and solve_ma(repair_rate=0.0)
  - MA static _PuzzleData precomputation (once per solve_ma call)
  - _Board.add / remove / trial_total idempotency & float-epsilon safety
  - MA repair deadline handling
  - GA distinct parent pairing, non-degenerate two-point crossover, and
    stagnation detection / basin restart invariants.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers import genetic as ga
from akari.solvers import memetic as ma
from akari.solvers.genetic import solve_ga
from akari.solvers.memetic import _Board, _PuzzleData, _pick_best, _repair_genes, solve_ma
from akari.core.engine import evaluate, genes_to_placement, load_puzzle, parse_puzzle
from akari.core.types import NOT_FOUND, SolverConfig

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

UNSOLVABLE_TEXT = """name: unsolvable_4
difficulty: easy
expected: unsolvable

.4...
.....
..#..
.....
...1.
"""

TEN_BY_TEN_01 = Path(__file__).resolve().parents[2] / "puzzles" / "generated" / "10x10" / "gen_10x10_01.txt"


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
@pytest.mark.parametrize("puzzle_source", ["sample", "unsolvable", "10x10"])
def test_ma_repair_rate_zero_is_bitwise_identical_to_ga(seed, puzzle_source):
    """solve_ma with repair_rate=0.0 must consume the exact same PRNG stream
    as solve_ga and return identical placement, counters, and history."""
    if puzzle_source == "sample":
        puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    elif puzzle_source == "unsolvable":
        puzzle = parse_puzzle(UNSOLVABLE_TEXT)
    else:
        puzzle = load_puzzle(TEN_BY_TEN_01)

    ga_cfg = SolverConfig(
        time_limit=10.0,
        seed=seed,
        population_size=24,
        max_generations=15,
        record_history=True,
    )
    ma_cfg = SolverConfig(
        time_limit=10.0,
        seed=seed,
        population_size=24,
        max_generations=15,
        repair_rate=0.0,
        record_history=True,
    )

    ga_res = solve_ga(puzzle, ga_cfg)
    ma_res = solve_ma(puzzle, ma_cfg)

    assert ga_res.algorithm == "GA"
    assert ma_res.algorithm == "MA"
    assert ma_res.status == ga_res.status
    assert ma_res.placement == ga_res.placement
    assert (ma_res.unlit, ma_res.conflicts, ma_res.deviation) == (
        ga_res.unlit, ga_res.conflicts, ga_res.deviation
    )
    assert ma_res.weighted_error == ga_res.weighted_error
    assert ma_res.generations == ga_res.generations
    assert ma_res.evaluations == ga_res.evaluations
    assert ma_res.history == ga_res.history


def test_ma_precomputes_puzzle_data_once_per_solve(monkeypatch):
    """_PuzzleData should be constructed once per solve_ma call, not per offspring."""
    puzzle = parse_puzzle(UNSOLVABLE_TEXT)
    builds = []
    real_init = _PuzzleData.__init__

    def counting_init(self, p):
        builds.append(p)
        return real_init(self, p)

    monkeypatch.setattr(_PuzzleData, "__init__", counting_init)

    config = SolverConfig(
        time_limit=10.0,
        seed=3,
        population_size=12,
        max_generations=5,
        repair_rate=1.0,
    )
    result = solve_ma(puzzle, config)
    assert result.status == NOT_FOUND
    assert len(builds) == 1


def test_board_add_and_remove_are_idempotent_and_preserve_counts():
    """Duplicate add() or missing remove() must be no-ops and never corrupt counters."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    cell_a = (0, 0)
    cell_b = (0, 1)
    board = _Board(puzzle, {cell_a})

    # Removing an absent cell is a no-op
    before = (set(board.bulbs), board.unlit, board.conflicts, board.deviation)
    board.remove(cell_b)
    assert (set(board.bulbs), board.unlit, board.conflicts, board.deviation) == before

    # Adding an already-present cell is a no-op
    board.add(cell_a)
    assert (set(board.bulbs), board.unlit, board.conflicts, board.deviation) == before

    # trial_total with duplicate add or absent remove must leave board intact
    board.trial_total(add=cell_a)
    board.trial_total(remove=cell_b)
    board.trial_total(remove=cell_b, add=cell_a)
    assert (set(board.bulbs), board.unlit, board.conflicts, board.deviation) == before

    # Counters still exactly match engine.evaluate
    e = evaluate(puzzle, set(board.bulbs))
    assert (board.unlit, board.conflicts, board.deviation) == (
        e.unlit, e.conflicts, e.deviation
    )


def test_pick_best_respects_float_epsilon_tolerance():
    """Floating-point rounding noise smaller than _EPS must not trigger false improvements."""
    rng = random.Random(0)
    # 0.1 + 0.2 == 0.30000000000000004 in IEEE 754
    current = 0.1 + 0.2
    scored = [(0.3, (0, 0))]
    assert _pick_best(scored, current, rng) is None

    # Genuine improvement beyond _EPS is still picked
    assert _pick_best([(0.299, (0, 1)), (0.3, (0, 0))], current, rng) == (0, 1)


def test_ma_repair_respects_timed_out_predicate():
    """When timed_out() is True immediately, repair stops early without worsening error."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    n = len(puzzle.eligible_cells)
    rng = random.Random(5)
    genes = [1 if rng.random() < 0.3 else 0 for _ in range(n)]
    repaired = _repair_genes(
        puzzle,
        list(genes),
        random.Random(1),
        weights=(1, 1, 1),
        timed_out=lambda: True,
    )
    assert len(repaired) == n
    assert evaluate(puzzle, genes_to_placement(puzzle, list(repaired))).total_error <= (
        evaluate(puzzle, genes_to_placement(puzzle, genes)).total_error
    )


def test_ga_select_parent_pair_avoids_self_crossover():
    """When population > 1, selected parent indices are always distinct."""
    rng = random.Random(17)
    errors = [1.0, 2.0, 3.0, 4.0]
    for _ in range(200):
        idx_a, idx_b = ga._select_parent_pair(errors, 3, rng)
        assert idx_a != idx_b
        assert 0 <= idx_a < len(errors) and 0 <= idx_b < len(errors)
    # Size 1 falls back gracefully to (0, 0)
    assert ga._select_parent_pair([5.0], 3, rng) == (0, 0)


def test_ga_two_point_crossover_always_mixes_complementary_parents():
    """For n >= 2, two-point crossover of all-1 and all-0 parents always contains both."""
    rng = random.Random(9)
    for n in (2, 3, 10, 40):
        parent_a = [1] * n
        parent_b = [0] * n
        for _ in range(100):
            child = ga._two_point_crossover(parent_a, parent_b, rng)
            assert len(child) == n
            assert 0 in child and 1 in child


def test_ga_stagnation_restart_preserves_monotonic_history_and_eval_count():
    """Running past STAGNATION_RESTART_MIN keeps history non-increasing and eval count exact."""
    puzzle = parse_puzzle(UNSOLVABLE_TEXT)
    pop = 12
    gens = 65  # exceeds STAGNATION_RESTART_MIN (45) so at least one restart fires
    result = solve_ga(
        puzzle,
        SolverConfig(
            time_limit=10.0,
            seed=4,
            population_size=pop,
            max_generations=gens,
            record_history=True,
        ),
    )
    assert result.status == NOT_FOUND
    assert result.generations == gens
    assert result.evaluations == pop + gens * (pop - ga.ELITE_COUNT)
    assert len(result.history) == gens + 1
    assert all(a >= b for a, b in zip(result.history, result.history[1:]))
