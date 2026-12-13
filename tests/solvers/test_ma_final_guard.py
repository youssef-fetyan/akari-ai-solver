"""
test_ma_final_guard.py
======================
Tests for the final guard of ``memetic_algorithm._repair_genes``:

    if board.weighted > start_total:
        return list(genes)

Mutation testing showed no test ever reached this line (it never fired in 3000
random repairs), because forced bulbs usually lower the error. The puzzle below
makes it fire on purpose.

Puzzle (row 0 / row 1):

    1#1
    ...

Each "1" has exactly one white neighbour, so the 4-block rule (saturated
numbered cell) forces a bulb on (1,0) and on (1,2). Both sit in the same row
segment, so forcing them creates a conflict, and the puzzle is unsolvable.

Can be merged into the MA section of test_solvers.py later.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers.genetic import weighted_error
from akari.solvers.memetic import _repair_genes
from akari.core.engine import evaluate, genes_to_placement, parse_puzzle

FORCED_CONFLICT_TEXT = """name: forced_conflict
difficulty: easy
expected: unsolvable

1#1
...
"""


def _setup():
    puzzle = parse_puzzle(FORCED_CONFLICT_TEXT)
    assert puzzle.eligible_cells == ((1, 0), (1, 1), (1, 2))
    return puzzle


def _weighted(puzzle, genes, weights):
    return weighted_error(
        evaluate(puzzle, genes_to_placement(puzzle, genes)), weights
    )


def test_guard_fires_when_forced_bulbs_raise_the_weighted_error():
    """Conflicts weigh 5: forcing both bulbs (error 5) is worse than the input
    (error 1), so the original genes must be returned unchanged."""
    puzzle = _setup()
    weights = (1, 5, 1)
    genes = [1, 0, 0]
    assert _weighted(puzzle, genes, weights) == 1

    result = _repair_genes(puzzle, list(genes), random.Random(0), weights)

    assert list(result) == genes
    assert _weighted(puzzle, list(result), weights) <= _weighted(
        puzzle, genes, weights
    )


def test_guard_does_not_fire_when_error_is_not_worse():
    """Same puzzle, unit weights: forced bulbs give error 1 == start error 1.
    The guard is a strict '>' check, so the repaired vector is kept."""
    puzzle = _setup()
    genes = [1, 0, 0]

    result = _repair_genes(puzzle, list(genes), random.Random(0), (1, 1, 1))

    assert list(result) == [1, 0, 1]
    assert _weighted(puzzle, list(result), (1, 1, 1)) == 1


def test_guard_never_returns_a_worse_vector_for_any_input():
    """Exhaustive over all 8 gene vectors and several weight sets."""
    puzzle = _setup()
    for weights in [(1, 1, 1), (1, 5, 1), (1, 10, 1), (3, 1, 2), (1, 1, 10)]:
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    genes = [a, b, c]
                    result = _repair_genes(
                        puzzle, list(genes), random.Random(1), weights
                    )
                    assert (
                        _weighted(puzzle, list(result), weights)
                        <= _weighted(puzzle, genes, weights) + 1e-9
                    ), (genes, weights, list(result))
