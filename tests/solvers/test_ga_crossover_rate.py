"""
test_ga_crossover_rate.py
=========================
Tests for the meaning of ``SolverConfig.crossover_rate`` in the GA loop.

Mutation testing showed that inverting the crossover condition in
genetic_algorithm.py kept every existing test green, so the rate itself was
never actually tested. These tests count how often the two-point crossover
operator runs.

Can be merged into the GA section of test_solvers.py later.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers import genetic as ga
from akari.solvers.genetic import ELITE_COUNT, run_ga
from akari.core.engine import parse_puzzle
from akari.core.types import NOT_FOUND, SolverConfig

UNSOLVABLE_TEXT = """name: unsolvable_4
difficulty: easy
expected: unsolvable

.4...
.....
..#..
.....
...1.
"""

POP = 21
GENERATIONS = 20
OFFSPRING = (POP - ELITE_COUNT) * GENERATIONS


def _count_crossovers(monkeypatch, **cfg):
    """Run the GA and return (how many times crossover ran, result)."""
    calls = {"n": 0}
    real = ga._two_point_crossover

    def spy(parent_a, parent_b, rng):
        calls["n"] += 1
        return real(parent_a, parent_b, rng)

    monkeypatch.setattr(ga, "_two_point_crossover", spy)
    config = SolverConfig(
        time_limit=60,
        seed=11,
        population_size=POP,
        max_generations=GENERATIONS,
        **cfg,
    )
    result = run_ga(parse_puzzle(UNSOLVABLE_TEXT), config)
    assert result.status == NOT_FOUND
    assert result.generations == GENERATIONS
    return calls["n"], result


def test_crossover_rate_zero_never_crosses_over(monkeypatch):
    n, _ = _count_crossovers(monkeypatch, crossover_rate=0.0)
    assert n == 0


def test_crossover_rate_one_always_crosses_over(monkeypatch):
    n, _ = _count_crossovers(monkeypatch, crossover_rate=1.0)
    assert n == OFFSPRING


def test_crossover_rate_half_crosses_over_about_half_the_time(monkeypatch):
    n, _ = _count_crossovers(monkeypatch, crossover_rate=0.5)
    assert 0.35 * OFFSPRING < n < 0.65 * OFFSPRING


def test_default_crossover_rate_is_point_eight(monkeypatch):
    assert ga.DEFAULT_CROSSOVER_RATE == 0.8
    n, _ = _count_crossovers(monkeypatch)
    assert 0.65 * OFFSPRING < n < 0.95 * OFFSPRING


def test_rate_zero_without_mutation_copies_existing_individuals(monkeypatch):
    """No crossover + no mutation: nothing new can appear in the population.

    The best error can therefore never improve after the initial population.
    """
    _, result = _count_crossovers(
        monkeypatch, crossover_rate=0.0, mutation_rate=0.0, record_history=True
    )
    assert len(set(result.history)) == 1
