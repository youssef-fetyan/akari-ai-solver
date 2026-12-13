"""Tests for configurable GA/MA operators (parent selection, crossover, mutation,
survivor selection, elitism) and per-generation mean error history.
"""
from __future__ import annotations

import pytest

from akari.core.engine import parse_puzzle
from akari.core.types import (
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    NOT_FOUND,
    PARENT_SELECTIONS,
    SOLVED,
    SURVIVOR_SELECTIONS,
    SolverConfig,
)
from akari.core.validator import validate_solution
from akari.gui import FIELD_SPECS, build_config
from akari.solvers.genetic import solve_ga
from akari.solvers.memetic import solve_ma

SAMPLE_EASY = parse_puzzle(
    """name: sample_easy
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
)

UNSOLVABLE = parse_puzzle(
    """name: unsolvable_4
difficulty: easy
expected: unsolvable

.4...
.....
..#..
.....
...1.
"""
)


@pytest.mark.parametrize("parent_selection", PARENT_SELECTIONS)
def test_ga_parent_selection_approaches_run_cleanly(parent_selection):
    cfg = SolverConfig(
        time_limit=5.0,
        seed=0,
        population_size=24,
        max_generations=15,
        parent_selection=parent_selection,
        tournament_size=4 if parent_selection == "tournament" else None,
        record_history=True,
    )
    res = solve_ga(UNSOLVABLE, cfg)
    assert res.status == NOT_FOUND
    assert res.generations == 15
    assert len(res.history) == 16
    assert len(res.mean_history) == 16
    assert all(m >= b - 1e-9 for b, m in zip(res.history, res.mean_history))


@pytest.mark.parametrize("crossover_method", CROSSOVER_METHODS)
def test_ga_crossover_approaches_run_cleanly(crossover_method):
    cfg = SolverConfig(
        time_limit=5.0,
        seed=1,
        population_size=20,
        max_generations=10,
        crossover_method=crossover_method,
        record_history=True,
    )
    res = solve_ga(UNSOLVABLE, cfg)
    assert res.status == NOT_FOUND
    assert res.generations == 10
    assert len(res.history) == 11


@pytest.mark.parametrize("mutation_method", MUTATION_METHODS)
def test_ga_mutation_approaches_run_cleanly(mutation_method):
    cfg = SolverConfig(
        time_limit=5.0,
        seed=2,
        population_size=20,
        max_generations=10,
        mutation_method=mutation_method,
        record_history=True,
    )
    res = solve_ga(UNSOLVABLE, cfg)
    assert res.status == NOT_FOUND
    assert res.generations == 10
    assert len(res.history) == 11


@pytest.mark.parametrize("survivor_selection", SURVIVOR_SELECTIONS)
@pytest.mark.parametrize("elite_count", [0, 1, 4])
def test_ga_survivor_selection_and_elitism(survivor_selection, elite_count):
    cfg = SolverConfig(
        time_limit=5.0,
        seed=3,
        population_size=20,
        max_generations=12,
        survivor_selection=survivor_selection,
        elite_count=elite_count,
        record_history=True,
    )
    res = solve_ga(UNSOLVABLE, cfg)
    assert res.status == NOT_FOUND
    assert res.generations == 12
    assert len(res.history) == 13
    assert len(res.mean_history) == 13


def test_ma_solves_sample_easy_with_alternative_operators():
    cfg = SolverConfig(
        time_limit=5.0,
        seed=0,
        population_size=20,
        parent_selection="rank",
        crossover_method="uniform",
        mutation_method="swap",
        survivor_selection="mu_plus_lambda",
        elite_count=2,
        record_history=True,
    )
    res = solve_ma(SAMPLE_EASY, cfg)
    assert res.status == SOLVED
    assert validate_solution(SAMPLE_EASY, res.placement).valid
    assert len(res.mean_history) == len(res.history)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parent_selection": "bogus"},
        {"crossover_method": "bogus"},
        {"mutation_method": "bogus"},
        {"survivor_selection": "bogus"},
        {"tournament_size": 0},
        {"tournament_size": True},
        {"elite_count": -1},
        {"elite_count": False},
    ],
)
def test_solver_config_validates_new_operator_fields(kwargs):
    with pytest.raises(ValueError):
        SolverConfig(time_limit=1.0, **kwargs)


def test_gui_build_config_parses_operator_fields():
    fields = {key: default for key, _label, default, _hint in FIELD_SPECS}
    fields.update(
        parent_selection="roulette",
        tournament_size="5",
        crossover_method="uniform",
        mutation_method="inversion",
        survivor_selection="steady_state",
        elite_count="0",
    )
    cfg = build_config(fields)
    assert cfg.parent_selection == "roulette"
    assert cfg.tournament_size == 5
    assert cfg.crossover_method == "uniform"
    assert cfg.mutation_method == "inversion"
    assert cfg.survivor_selection == "steady_state"
    assert cfg.elite_count == 0
