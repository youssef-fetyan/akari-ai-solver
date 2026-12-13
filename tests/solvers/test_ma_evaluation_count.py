"""
test_ma_evaluation_count.py
===========================
Regression tests for the MA evaluation counter (CONTRACTS.md C6: "count
evaluations, i.e. calls to evaluate"). The repair step must not call
``evaluate`` behind the GA's back, otherwise ``SolverResult.evaluations``
under-reports the real work and GA-vs-MA "equal effort" comparisons are biased.

Can be merged into the MA section of test_solvers.py later.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers import genetic as genetic_algorithm
from akari.solvers import memetic as memetic_algorithm
from akari.core import engine as puzzle_engine
from akari.solvers.memetic import _Board, solve_ma
from akari.core.engine import evaluate, parse_puzzle
from akari.core.types import SolverConfig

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


def _random_placement(puzzle, rng, density):
    return {c for c in puzzle.eligible_cells if rng.random() < density}


@pytest.mark.parametrize("text", [SAMPLE_EASY_TEXT, UNSOLVABLE_TEXT])
def test_board_conflict_pairs_match_engine(text):
    """_Board.conflict_pairs() equals evaluate().conflict_pairs, same order."""
    puzzle = parse_puzzle(text)
    rng = random.Random(12345)
    for _ in range(300):
        placement = _random_placement(puzzle, rng, rng.uniform(0.05, 0.9))
        board = _Board(puzzle, placement)
        expected = list(evaluate(puzzle, placement).conflict_pairs)
        assert board.conflict_pairs() == expected
        assert len(board.conflict_pairs()) == board.conflicts


def test_board_conflict_pairs_follow_add_and_remove():
    """The pair list stays equal to the engine after incremental moves."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    rng = random.Random(7)
    board = _Board(puzzle, set())
    for _ in range(200):
        cell = rng.choice(puzzle.eligible_cells)
        if cell in board.bulbs:
            board.remove(cell)
        else:
            board.add(cell)
        engine_pairs = list(evaluate(puzzle, set(board.bulbs)).conflict_pairs)
        assert board.conflict_pairs() == engine_pairs


@pytest.mark.parametrize("text", [SAMPLE_EASY_TEXT, UNSOLVABLE_TEXT])
def test_ma_reported_evaluations_equal_real_evaluate_calls(monkeypatch, text):
    """result.evaluations == the number of evaluate() calls actually made."""
    puzzle = parse_puzzle(text)
    calls = {"n": 0}

    def counting_evaluate(p, placement):
        calls["n"] += 1
        return evaluate(p, placement)

    for module in (puzzle_engine, genetic_algorithm, memetic_algorithm):
        monkeypatch.setattr(module, "evaluate", counting_evaluate, raising=False)

    config = SolverConfig(
        time_limit=30,
        seed=3,
        population_size=12,
        max_generations=6,
        repair_rate=1.0,
    )
    result = solve_ma(puzzle, config)

    assert result.algorithm == "MA"
    assert calls["n"] > 0
    assert result.evaluations == calls["n"]


WEIGHT_SETS = [
    (1, 1, 1),
    (1, 5, 1),
    (3, 1, 2),
    (1, 1, 10),
    (0.5, 2, 0.25),
    (2, 0, 1),
]


def _weighted(puzzle, genes, weights):
    placement = puzzle_engine.genes_to_placement(puzzle, genes)
    return genetic_algorithm.weighted_error(evaluate(puzzle, placement), weights)


@pytest.mark.parametrize("weights", WEIGHT_SETS)
@pytest.mark.parametrize("text", [SAMPLE_EASY_TEXT, UNSOLVABLE_TEXT])
def test_repair_never_increases_weighted_error(text, weights):
    """Whatever the weights, the repaired vector is never worse (weighted)."""
    puzzle = parse_puzzle(text)
    n = len(puzzle.eligible_cells)
    rng = random.Random(99)
    for _ in range(150):
        density = rng.uniform(0.05, 0.9)
        genes = [1 if rng.random() < density else 0 for _ in range(n)]
        original = list(genes)
        repaired = memetic_algorithm._repair_genes(
            puzzle, genes, rng, weights
        )
        assert genes == original
        assert len(repaired) == n
        assert all(type(g) is int and g in (0, 1) for g in repaired)
        assert (
            _weighted(puzzle, list(repaired), weights)
            <= _weighted(puzzle, original, weights) + 1e-9
        )


def test_default_weights_match_explicit_unit_weights():
    """Calling without weights is the same as (1, 1, 1) (old behaviour)."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    n = len(puzzle.eligible_cells)
    gen = random.Random(5)
    for _ in range(50):
        genes = [1 if gen.random() < 0.3 else 0 for _ in range(n)]
        a = memetic_algorithm._repair_genes(puzzle, genes, random.Random(1))
        b = memetic_algorithm._repair_genes(
            puzzle, genes, random.Random(1), (1, 1, 1)
        )
        assert list(a) == list(b)


def test_board_weighted_matches_weighted_error():
    """_Board.weighted equals genetic_algorithm.weighted_error on the engine."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    rng = random.Random(21)
    for weights in WEIGHT_SETS:
        for _ in range(100):
            placement = _random_placement(puzzle, rng, rng.uniform(0.05, 0.9))
            board = _Board(puzzle, placement, weights)
            expected = genetic_algorithm.weighted_error(
                evaluate(puzzle, placement), weights
            )
            assert board.weighted == pytest.approx(expected)


def test_solve_ma_passes_config_weights_to_repair(monkeypatch):
    """solve_ma builds repair_fn from config.weights, keeping the C7 signature."""
    puzzle = parse_puzzle(UNSOLVABLE_TEXT)
    captured = {}
    real_run_ga = memetic_algorithm.run_ga

    def spy(p, config, repair_fn=None):
        captured["fn"] = repair_fn
        return real_run_ga(p, config, repair_fn=repair_fn)

    monkeypatch.setattr(memetic_algorithm, "run_ga", spy)
    weights = (1, 7, 2)
    config = SolverConfig(
        time_limit=30, seed=2, population_size=6, max_generations=2,
        weights=weights,
    )
    solve_ma(puzzle, config)

    fn = captured["fn"]
    n = len(puzzle.eligible_cells)
    gen = random.Random(8)
    for _ in range(30):
        genes = [1 if gen.random() < 0.4 else 0 for _ in range(n)]
        via_closure = fn(puzzle, list(genes), random.Random(4))
        direct = memetic_algorithm._repair_genes(
            puzzle, list(genes), random.Random(4), weights
        )
        assert list(via_closure) == list(direct)
