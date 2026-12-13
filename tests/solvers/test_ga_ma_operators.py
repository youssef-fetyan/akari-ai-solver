"""
test_ga_ma_operators.py
=======================
Tests for the configurable GA / MA operators added to ``SolverConfig``:

    parent_selection    tournament (default) | roulette | rank
    crossover_type      two_point (default)  | single_point | uniform
    mutation_type       bit_flip (default)   | swap
    survivor_selection  generational (default) | mu_plus_lambda
    elite_count         1 (default); 0, 2, ... (clamped to population_size - 1)

Covers: validation of the new fields, each operator in isolation, every option
end-to-end on both GA and MA (results checked with ``validator.py``), and a
golden regression proving the default configuration still reproduces the
exact output (PRNG stream) of the original implementation.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers import genetic as ga
from akari.evaluation.benchmark import run_one
from akari.solvers.genetic import run_ga
from akari.solvers.memetic import solve_ma
from akari.core.engine import load_puzzle, parse_puzzle
from akari.core.types import (
    CROSSOVER_TYPES,
    MUTATION_TYPES,
    NOT_FOUND,
    PARENT_SELECTIONS,
    SOLVED,
    SURVIVOR_SELECTIONS,
    SolverConfig,
)
from akari.core.validator import validate_solution

ROOT = Path(__file__).resolve().parents[2]

UNSOLVABLE_TEXT = """name: unsolvable_4
difficulty: easy
expected: unsolvable

.4...
.....
..#..
.....
...1.
"""

OPTIONS = [
    {"parent_selection": "roulette"},
    {"parent_selection": "rank"},
    {"crossover_type": "single_point"},
    {"crossover_type": "uniform"},
    {"mutation_type": "swap"},
    {"survivor_selection": "mu_plus_lambda"},
    {"elite_count": 0},
    {"elite_count": 1},
    {"elite_count": 2},
    {
        "parent_selection": "rank",
        "crossover_type": "uniform",
        "mutation_type": "swap",
        "survivor_selection": "mu_plus_lambda",
        "elite_count": 2,
    },
]


def _option_id(option):
    return "+".join(f"{k}={v}" for k, v in option.items())


@pytest.fixture(scope="module")
def easy():
    return load_puzzle(ROOT / "puzzles" / "generated" / "7x7" / "sample_easy.txt")


@pytest.fixture(scope="module")
def unsolvable():
    return parse_puzzle(UNSOLVABLE_TEXT)


@pytest.fixture(scope="module")
def mid():
    return load_puzzle(ROOT / "puzzles" / "generated" / "10x10" / "gen_10x10_01.txt")


def _config(**kw):
    params = dict(time_limit=60, seed=3, population_size=20, max_generations=30,
                  record_history=True)
    params.update(kw)
    return SolverConfig(**params)


def _signature(result):
    return (result.status, result.generations, result.evaluations,
            result.weighted_error, sorted(result.placement), result.history)


# --------------------------------------------------------------------------
# SolverConfig validation
# --------------------------------------------------------------------------

def test_new_fields_default_to_original_behaviour():
    config = SolverConfig(time_limit=1)
    assert config.parent_selection == "tournament"
    assert config.crossover_type == "two_point"
    assert config.mutation_type == "bit_flip"
    assert config.survivor_selection == "generational"
    assert config.elite_count == 1
    assert ga.ELITE_COUNT == config.elite_count


def test_every_documented_name_is_accepted():
    for name in PARENT_SELECTIONS:
        SolverConfig(time_limit=1, parent_selection=name)
    for name in CROSSOVER_TYPES:
        SolverConfig(time_limit=1, crossover_type=name)
    for name in MUTATION_TYPES:
        SolverConfig(time_limit=1, mutation_type=name)
    for name in SURVIVOR_SELECTIONS:
        SolverConfig(time_limit=1, survivor_selection=name)
    assert set(PARENT_SELECTIONS) == {"tournament", "roulette", "rank"}
    assert set(CROSSOVER_TYPES) == {"two_point", "single_point", "uniform"}
    assert set(MUTATION_TYPES) == {"bit_flip", "swap"}
    assert set(SURVIVOR_SELECTIONS) == {"generational", "mu_plus_lambda"}


@pytest.mark.parametrize("field", [
    "parent_selection", "crossover_type", "mutation_type", "survivor_selection",
])
@pytest.mark.parametrize("bad", ["bogus", "", "Tournament", None, 3])
def test_unknown_operator_names_raise_value_error(field, bad):
    with pytest.raises(ValueError, match=field):
        SolverConfig(time_limit=1, **{field: bad})


@pytest.mark.parametrize("bad", [-1, -100, 1.5, "1", None, True])
def test_invalid_elite_count_raises_value_error(bad):
    with pytest.raises(ValueError, match="elite_count"):
        SolverConfig(time_limit=1, elite_count=bad)


def test_run_ga_rejects_names_changed_after_construction(unsolvable):
    config = _config()
    config.parent_selection = "bogus"
    with pytest.raises(ValueError):
        run_ga(unsolvable, config)
    config = _config()
    config.elite_count = -1
    with pytest.raises(ValueError):
        solve_ma(unsolvable, config)


# --------------------------------------------------------------------------
# Individual operators
# --------------------------------------------------------------------------

def test_single_point_crossover_splices_both_parents():
    a, b = [0] * 12, [1] * 12
    rng = random.Random(0)
    seen_cuts = set()
    for _ in range(200):
        child = ga._single_point_crossover(a, b, rng)
        cut = child.index(1)
        assert child == [0] * cut + [1] * (12 - cut)
        assert 1 <= cut <= 11
        seen_cuts.add(cut)
    assert len(seen_cuts) > 5
    assert a == [0] * 12 and b == [1] * 12


def test_single_point_crossover_tiny_vectors_copy_parent_a():
    rng = random.Random(0)
    parent = [1]
    child = ga._single_point_crossover(parent, [0], rng)
    assert child == [1] and child is not parent
    assert ga._single_point_crossover([], [], rng) == []


def test_uniform_crossover_takes_every_gene_from_a_parent():
    rng = random.Random(1)
    a, b = [0] * 200, [1] * 200
    child = ga._uniform_crossover(a, b, rng)
    assert len(child) == 200
    assert 60 < sum(child) < 140  # roughly half from each parent
    assert a == [0] * 200 and b == [1] * 200
    same = [1, 0, 1, 1, 0]
    assert ga._uniform_crossover(same, same, rng) == same


@pytest.mark.parametrize("kind", CROSSOVER_TYPES)
def test_crossover_dispatch_returns_fresh_list_of_same_length(kind):
    rng = random.Random(5)
    a, b = [1, 0, 1, 0, 1, 1], [0, 1, 0, 1, 0, 0]
    child = ga._crossover(kind, a, b, rng)
    assert len(child) == 6 and set(child) <= {0, 1}
    assert child is not a and child is not b
    with pytest.raises(ValueError):
        ga._crossover("bogus", a, b, rng)


def test_swap_mutation_preserves_bulb_count_and_changes_genes():
    rng = random.Random(2)
    genes = [1, 1, 0, 0, 0, 0, 1, 0, 0, 0] * 5
    changed = False
    for _ in range(100):
        child = list(genes)
        ga._swap_mutate(child, 0.1, rng)
        assert sum(child) == sum(genes)
        changed |= child != genes
    assert changed


def test_swap_mutation_rate_zero_is_a_noop():
    rng = random.Random(4)
    genes = [1, 0, 1, 0]
    ga._swap_mutate(genes, 0.0, rng)
    assert genes == [1, 0, 1, 0]


@pytest.mark.parametrize("genes", [[0] * 8, [1] * 8])
def test_swap_mutation_falls_back_cleanly_on_uniform_individuals(genes):
    rng = random.Random(3)
    child = list(genes)
    ga._swap_mutate(child, 1.0, rng)  # no swap possible -> bit-flip fallback
    assert len(child) == 8 and set(child) <= {0, 1}
    assert child != genes
    ga._swap_mutate([], 1.0, rng)  # empty gene vector must not crash


def test_swap_mutation_single_gene_individual():
    rng = random.Random(3)
    for genes in ([0], [1]):
        child = list(genes)
        ga._swap_mutate(child, 1.0, rng)
        assert child in ([0], [1])


def test_mutation_dispatch():
    rng = random.Random(0)
    genes = [0, 1, 0, 0]
    ga._apply_mutation("bit_flip", genes, 1.0, rng)
    assert genes == [1, 0, 1, 1]
    with pytest.raises(ValueError):
        ga._apply_mutation("bogus", genes, 1.0, rng)


def test_roulette_prefers_low_error_individuals():
    errors = [0.0, 10.0, 10.0, 10.0, 10.0]
    selector = ga._roulette_selector(errors)
    rng = random.Random(0)
    counts = [0] * 5
    for _ in range(3000):
        a, b = selector.pair(rng)
        assert a != b
        counts[a] += 1
        counts[b] += 1
    assert counts[0] > 2 * max(counts[1:])


def test_roulette_weights_follow_one_over_one_plus_error():
    selector = ga._roulette_selector([0.0, 1.0, 3.0])
    weights = [1.0, 0.5, 0.25]
    assert selector._cumulative == pytest.approx([1.0, 1.5, 1.75])
    assert selector._total == pytest.approx(sum(weights))


def test_rank_selection_is_linear_in_rank_and_ignores_error_magnitude():
    # Errors differ by huge amounts but only the ordering matters.
    errors = [1e6, 0.0, 5.0]
    order = sorted(range(3), key=errors.__getitem__)  # [1, 2, 0]
    selector = ga._rank_selector(order)
    assert selector._cumulative == [3.0, 5.0, 6.0]
    rng = random.Random(0)
    counts = [0, 0, 0]
    for _ in range(6000):
        a, _b = selector.pair(rng)
        counts[a] += 1
    assert counts[1] > counts[2] > counts[0]


@pytest.mark.parametrize("make", [
    lambda e: ga._roulette_selector(e),
    lambda e: ga._rank_selector(sorted(range(len(e)), key=e.__getitem__)),
])
def test_weighted_selectors_handle_one_and_two_individuals(make):
    rng = random.Random(0)
    assert make([4.0]).pair(rng) == (0, 0)
    for _ in range(50):
        a, b = make([1.0, 2.0]).pair(rng)
        assert {a, b} == {0, 1}


# --------------------------------------------------------------------------
# Elitism / survivor selection bookkeeping
# --------------------------------------------------------------------------

@pytest.mark.parametrize("elite", [0, 1, 2, 5])
def test_elite_count_controls_offspring_per_generation(unsolvable, elite):
    pop, gens = 21, 15
    config = _config(population_size=pop, max_generations=gens, elite_count=elite)
    for solver in (run_ga, solve_ma):
        result = solver(unsolvable, config)
        assert result.status == NOT_FOUND
        per_generation = pop - elite
        assert result.generations == gens
        assert result.evaluations >= pop + gens * per_generation
        if solver is run_ga:
            assert result.evaluations == pop + gens * per_generation


def test_elite_count_is_clamped_to_population_minus_one(unsolvable):
    pop, gens = 5, 10
    config = _config(population_size=pop, max_generations=gens, elite_count=999)
    result = run_ga(unsolvable, config)
    assert result.evaluations == pop + gens * 1  # one offspring slot remains
    single = run_ga(unsolvable, _config(population_size=1, max_generations=gens,
                                        elite_count=1))
    assert single.evaluations == 1 + gens * 1


def test_elitism_makes_best_error_non_increasing(mid):
    for elite in (0, 1, 2):
        result = run_ga(mid, _config(elite_count=elite, max_generations=40))
        assert all(x >= y for x, y in zip(result.history, result.history[1:]))


def test_mu_plus_lambda_regenerates_full_population_each_generation(unsolvable):
    pop, gens = 20, 12
    result = run_ga(unsolvable, _config(
        population_size=pop, max_generations=gens,
        survivor_selection="mu_plus_lambda"))
    assert result.evaluations == pop + gens * pop


# --------------------------------------------------------------------------
# Every option end-to-end on GA and MA, checked by the independent validator
# --------------------------------------------------------------------------

@pytest.mark.parametrize("algorithm", ["GA", "MA"])
@pytest.mark.parametrize("option", OPTIONS, ids=_option_id)
def test_option_runs_cleanly_and_result_agrees_with_validator(
    easy, unsolvable, algorithm, option
):
    for puzzle in (easy, unsolvable):
        config = _config(max_generations=40, **option)
        result = run_one(puzzle, algorithm, config)
        eligible = set(puzzle.eligible_cells)

        assert result.algorithm == algorithm
        assert result.status in {SOLVED, NOT_FOUND}
        assert result.placement <= eligible
        assert result.evaluations > 0
        assert len(result.history) == result.generations + 1
        assert all(x >= y for x, y in zip(result.history, result.history[1:]))
        assert result.history[-1] == result.weighted_error

        report = validate_solution(puzzle, result.placement)
        assert result.validated is report.valid
        assert report.valid == (result.status == SOLVED)
        if result.status == SOLVED:
            assert result.weighted_error == 0.0
            assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)


@pytest.mark.parametrize("option", OPTIONS, ids=_option_id)
def test_memetic_algorithm_solves_easy_puzzle_with_every_option(easy, option):
    result = run_one(easy, "MA", _config(max_generations=300, **option))
    assert result.status == SOLVED
    assert result.validated is True
    assert validate_solution(easy, result.placement).valid


@pytest.mark.parametrize("option", [o for o in OPTIONS if o != {"elite_count": 1}],
                         ids=_option_id)
def test_non_default_options_change_the_search_trajectory(mid, option):
    base = _signature(run_ga(mid, _config()))
    other = _signature(run_ga(mid, _config(**option)))
    assert other != base


@pytest.mark.parametrize("algorithm", ["GA", "MA"])
@pytest.mark.parametrize("option", OPTIONS, ids=_option_id)
def test_options_are_deterministic_for_a_fixed_seed(mid, algorithm, option):
    config = _config(**option)
    assert _signature(run_one(mid, algorithm, config)) == _signature(
        run_one(mid, algorithm, config))


def test_ma_with_repair_rate_zero_matches_ga_for_every_option(mid):
    from dataclasses import replace

    for option in OPTIONS:
        config = _config(repair_rate=0.0, **option)
        ga_result = run_ga(mid, config)
        ma_result = solve_ma(mid, replace(config))
        assert _signature(ga_result) == _signature(ma_result)


# --------------------------------------------------------------------------
# Defaults are bit-for-bit identical to the original implementation
# --------------------------------------------------------------------------

DEFAULTS_EXPLICIT = dict(
    parent_selection="tournament", crossover_type="two_point",
    mutation_type="bit_flip", survivor_selection="generational", elite_count=1,
)


@pytest.mark.parametrize("algorithm", ["GA", "MA"])
def test_explicit_defaults_equal_implicit_defaults(mid, algorithm):
    implicit = run_one(mid, algorithm, _config())
    explicit = run_one(mid, algorithm, _config(**DEFAULTS_EXPLICIT))
    assert _signature(implicit) == _signature(explicit)


# Golden values captured from the implementation before the operator options
# existed (pop 20, 30 generations, record_history=True).
GOLDEN_GA = [
    ("unsolvable", 3, NOT_FOUND, 30, 590, 2.0,
     [(0, 0), (0, 2), (1, 1), (1, 3), (3, 2), (4, 4)]),
    ("easy", 3, NOT_FOUND, 30, 590, 1.0,
     [(0, 1), (0, 6), (1, 3), (2, 0), (3, 2), (3, 5), (4, 2), (5, 3), (5, 6),
      (6, 0), (6, 5)]),
    ("easy", 11, NOT_FOUND, 30, 590, 3.0,
     [(0, 0), (0, 4), (1, 2), (2, 6), (4, 0), (5, 3), (6, 6)]),
    ("mid", 11, NOT_FOUND, 30, 590, 6.0,
     [(0, 1), (0, 6), (1, 8), (2, 4), (3, 0), (4, 2), (4, 7), (5, 1), (5, 5),
      (6, 7), (7, 1), (8, 2), (8, 6), (9, 9)]),
]
GOLDEN_MA = [
    ("unsolvable", 3, NOT_FOUND, 30, 1160, 1.0,
     [(0, 0), (0, 2), (1, 1), (2, 3), (3, 2), (4, 4)]),
    ("easy", 3, SOLVED, 1, 26, 0.0,
     [(0, 1), (0, 6), (1, 0), (1, 3), (2, 1), (3, 5), (4, 0), (5, 4), (6, 2),
      (6, 6)]),
    ("mid", 11, SOLVED, 3, 100, 0.0,
     [(0, 1), (0, 5), (1, 0), (1, 7), (2, 4), (3, 9), (4, 0), (4, 2), (5, 1),
      (5, 6), (5, 8), (6, 4), (7, 1), (7, 7), (8, 2), (8, 6), (9, 3)]),
]


@pytest.mark.parametrize("solver,golden", [(run_ga, GOLDEN_GA), (solve_ma, GOLDEN_MA)],
                         ids=["GA", "MA"])
def test_default_config_reproduces_pre_change_results_bit_for_bit(
    solver, golden, easy, unsolvable, mid
):
    puzzles = {"easy": easy, "unsolvable": unsolvable, "mid": mid}
    for name, seed, status, gens, evals, werr, placement in golden:
        result = solver(puzzles[name], _config(seed=seed))
        assert (result.status, result.generations, result.evaluations,
                result.weighted_error, sorted(result.placement)) == (
            status, gens, evals, werr, placement), (name, seed)


# --------------------------------------------------------------------------
# GUI plumbing (pure function; no window needed)
# --------------------------------------------------------------------------

def test_gui_build_config_passes_operator_fields_through():
    interface = pytest.importorskip("akari.gui")
    fields = {key: default for key, _l, default, _h in interface.FIELD_SPECS}
    # Fields missing entirely -> defaults.
    config = interface.build_config(fields)
    assert (config.parent_selection, config.crossover_type, config.mutation_type,
            config.survivor_selection, config.elite_count) == (
        "tournament", "two_point", "bit_flip", "generational", 1)

    fields.update(parent_selection="rank", crossover_type="uniform",
                  mutation_type="swap", survivor_selection="mu_plus_lambda",
                  elite_count="2")
    config = interface.build_config(fields)
    assert config.parent_selection == "rank"
    assert config.crossover_type == "uniform"
    assert config.mutation_type == "swap"
    assert config.survivor_selection == "mu_plus_lambda"
    assert config.elite_count == 2

    fields.update(elite_count="-1")
    with pytest.raises(ValueError):
        interface.build_config(fields)
    fields.update(elite_count="abc")
    with pytest.raises(ValueError, match="Elite count"):
        interface.build_config(fields)
    fields.update(elite_count="1", mutation_type="bogus")
    with pytest.raises(ValueError):
        interface.build_config(fields)


def test_gui_operator_fields_are_used_only_by_ga_and_ma():
    interface = pytest.importorskip("akari.gui")
    keys = set(interface.OPERATOR_DEFAULTS)
    assert keys <= interface.FIELDS_USED["GA"]
    assert keys <= interface.FIELDS_USED["MA"]
    assert not keys & interface.FIELDS_USED["Backtracking"]
    for key, _label, default, allowed in interface.OPERATOR_SPECS:
        assert default in allowed or key == "elite_count"


@pytest.fixture
def gui_app():
    interface = pytest.importorskip("akari.gui")
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk cannot open a window here (no display)")
    root.withdraw()
    window = interface.AkariApp(root)
    yield window
    root.destroy()


def test_gui_panel_has_operator_widgets_that_follow_the_algorithm(gui_app):
    from tkinter import ttk

    for key in ("parent_selection", "crossover_type", "mutation_type",
                "survivor_selection"):
        assert isinstance(gui_app.entries[key], ttk.Combobox)
    assert gui_app.entries["parent_selection"].cget("values") == tuple(PARENT_SELECTIONS)
    assert isinstance(gui_app.entries["elite_count"], ttk.Spinbox)

    gui_app.algo_var.set("Backtracking")
    gui_app._update_field_states()
    assert gui_app.entries["parent_selection"].instate(["disabled"])
    assert gui_app.entries["elite_count"].instate(["disabled"])
    gui_app.algo_var.set("MA")
    gui_app._update_field_states()
    assert gui_app.entries["parent_selection"].instate(["!disabled"])
    assert gui_app.entries["elite_count"].instate(["!disabled"])


def test_gui_collapsed_panel_uses_defaults_and_open_panel_passes_choices(gui_app):
    gui_app.algo_var.set("GA")
    gui_app._update_field_states()
    gui_app.vars["mutation_type"].set("swap")
    gui_app.vars["elite_count"].set("2")
    # Panel collapsed: hidden fields fall back to the defaults.
    config = gui_app._build_ui_config()
    assert (config.mutation_type, config.elite_count) == ("bit_flip", 1)
    gui_app._toggle_advanced()
    gui_app.vars["parent_selection"].set("roulette")
    config = gui_app._build_ui_config()
    assert config.parent_selection == "roulette"
    assert config.mutation_type == "swap"
    assert config.elite_count == 2
