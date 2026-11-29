"""
test_solvers.py
===============
Purpose: Tests for the three solvers, one section each.
Owners: Khudair (Backtracking), Moaz (GA), Zein (MA).
Imports / dependencies: pytest, puzzle_engine, solver_types, backtracking,
    genetic_algorithm, memetic_algorithm.

Planned test areas (names only):
    - Backtracking section (Khudair): solves a small puzzle; proves a tiny unsolvable one
    - GA section (Moaz): identical results for the same seed
    - MA section (Zein): repair never returns a wrong-length vector; repair does not
      increase the errors it claims to fix
"""

# ===========================================================================
# GA SECTION (Moaz) -- START
# Self-contained: imports and fixtures are prefixed/local so this section can
# be merged next to the Backtracking and MA sections without name clashes.
# ===========================================================================
import ast
import inspect
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import genetic_algorithm as ga
from genetic_algorithm import run_ga, solve_ga, weighted_error
from puzzle_engine import (
    evaluate,
    genes_to_placement,
    parse_puzzle,
    placement_to_genes,
)
from solver_types import (
    NOT_FOUND,
    PROVEN_UNSOLVABLE,
    SOLVED,
    TIMEOUT,
    SolverConfig,
    SolverResult,
)
from validator import validate_solution

GA_SAMPLE_EASY_TEXT = """name: sample_easy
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

# Known valid solution (CONTRACTS.md appendix).
GA_SAMPLE_EASY_SOLUTION = {
    (0, 0), (0, 6), (1, 3), (2, 2), (3, 1),
    (3, 5), (4, 4), (5, 3), (6, 0), (6, 6),
}

# "11": two numbered cells and no white cells -> zero eligible cells (empty
# gene vector) and a permanent deviation of 2. Provably never solvable, which
# makes it a deterministic way to exercise NOT_FOUND / TIMEOUT.
GA_UNSOLVABLE_TEXT = "11"


@pytest.fixture
def ga_sample():
    return parse_puzzle(GA_SAMPLE_EASY_TEXT)


@pytest.fixture
def ga_unsolvable():
    return parse_puzzle(GA_UNSOLVABLE_TEXT)


def _ga_cfg(**overrides):
    params = dict(
        time_limit=30.0, seed=0, population_size=20, max_generations=5,
    )
    params.update(overrides)
    return SolverConfig(**params)


def _ga_offspring_per_generation(pop_size):
    return pop_size - min(ga.ELITE_COUNT, pop_size - 1)


def _ga_result_fields(result):
    return (
        result.algorithm, result.puzzle, result.seed, result.status,
        sorted(result.placement), result.unlit, result.conflicts,
        result.deviation, result.weighted_error, result.generations,
        result.evaluations, list(result.history), result.message,
    )


# ---------------------------------------------------------------------------
# weighted_error
# ---------------------------------------------------------------------------

def test_ga_weighted_error_zero_for_known_solution(ga_sample):
    breakdown = evaluate(ga_sample, GA_SAMPLE_EASY_SOLUTION)
    assert weighted_error(breakdown, (1, 1, 1)) == 0
    assert weighted_error(breakdown, (7.5, 3, 11)) == 0


@pytest.mark.parametrize("text, placement, expected", [
    # Only unlit cells (3 of them): weight 0 -> 5*3 = 15
    ("...", set(), 15),
    # Only one conflict: weight 1 -> 7
    ("...", {(0, 0), (0, 2)}, 7),
    # Only deviation 1 (bulbs on both sides of a "1"): weight 2 -> 11
    (".1.", {(0, 0), (0, 2)}, 11),
])
def test_ga_weighted_error_uses_each_weight_for_its_component(text, placement, expected):
    puzzle = parse_puzzle(text)
    breakdown = evaluate(puzzle, placement)
    assert weighted_error(breakdown, (5, 7, 11)) == expected


def test_ga_weighted_error_matches_manual_formula(ga_sample):
    weights = (1.5, 2.0, 3.5)
    breakdown = evaluate(ga_sample, {(0, 0), (2, 2), (2, 3)})
    expected = (
        weights[0] * breakdown.unlit
        + weights[1] * breakdown.conflicts
        + weights[2] * breakdown.deviation
    )
    value = weighted_error(breakdown, weights)
    assert isinstance(value, (int, float))
    assert value == expected
    assert value > 0


def test_ga_weighted_error_rejects_wrong_weight_count(ga_sample):
    breakdown = evaluate(ga_sample, set())
    with pytest.raises(ValueError):
        weighted_error(breakdown, (1, 1))


# ---------------------------------------------------------------------------
# Basic correctness / SolverResult
# ---------------------------------------------------------------------------

def test_ga_returns_well_formed_result(ga_sample):
    config = _ga_cfg(seed=3, weights=(1.0, 2.0, 3.0))
    result = solve_ga(ga_sample, config)

    assert isinstance(result, SolverResult)
    assert result.algorithm == "GA"
    assert result.puzzle == "sample_easy"
    assert result.seed == 3
    assert result.status in {SOLVED, TIMEOUT, NOT_FOUND}
    assert result.status != PROVEN_UNSOLVABLE
    assert isinstance(result.placement, set)
    eligible = set(ga_sample.eligible_cells)
    for cell in result.placement:
        assert isinstance(cell, tuple) and len(cell) == 2
        assert all(type(v) is int for v in cell)
        assert cell in eligible

    # The reported errors are exactly what the engine says about the placement.
    breakdown = evaluate(ga_sample, result.placement)
    assert result.unlit == breakdown.unlit
    assert result.conflicts == breakdown.conflicts
    assert result.deviation == breakdown.deviation
    assert result.weighted_error == weighted_error(breakdown, config.weights)
    # elapsed_seconds / validated are finalized by benchmark.run_one, not here.
    assert result.elapsed_seconds == 0.0
    assert result.validated is None
    assert result.message


@pytest.mark.parametrize("text, bulbs", [
    ("...", 1),  # exactly one bulb lights a 1x3 strip without a conflict
    ("#", 0),    # nothing to light: solved by the very first individual
])
def test_ga_solves_trivial_puzzles(text, bulbs):
    puzzle = parse_puzzle(text)
    result = solve_ga(puzzle, _ga_cfg(max_generations=50))
    assert result.status == SOLVED
    assert result.weighted_error == 0
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert validate_solution(puzzle, result.placement).valid
    assert len(result.placement) == bulbs


def test_ga_solves_small_board_and_validator_agrees():
    puzzle = parse_puzzle("...\n.#.\n...")
    result = solve_ga(puzzle, _ga_cfg(max_generations=100))
    assert result.status == SOLVED
    assert validate_solution(puzzle, result.placement).valid
    assert evaluate(puzzle, result.placement).total_error == 0


def test_ga_solves_sample_easy_with_fixed_seed_regression(ga_sample):
    # Deterministic for a fixed seed (not luck): seed 4 solves quickly.
    # If the operators are ever retuned, pick another solving seed.
    result = solve_ga(ga_sample, SolverConfig(
        time_limit=30.0, seed=4, population_size=100, max_generations=300,
    ))
    assert result.status == SOLVED
    assert validate_solution(ga_sample, result.placement).valid
    assert evaluate(ga_sample, result.placement).total_error == 0
    assert result.weighted_error == 0


def test_ga_zero_weighted_error_means_valid_and_vice_versa(ga_sample):
    rng = random.Random(1)
    n = len(ga_sample.eligible_cells)
    for _ in range(40):
        genes = [rng.randint(0, 1) for _ in range(n)]
        placement = genes_to_placement(ga_sample, genes)
        werr = weighted_error(evaluate(ga_sample, placement), (1, 1, 1))
        assert (werr == 0) == validate_solution(ga_sample, placement).valid
    solution_genes = placement_to_genes(ga_sample, GA_SAMPLE_EASY_SOLUTION)
    assert weighted_error(
        evaluate(ga_sample, genes_to_placement(ga_sample, solution_genes)), (1, 1, 1)
    ) == 0


def test_ga_solved_decided_by_raw_errors_not_weighted_value():
    # With all-zero weights the weighted error is always 0, but an unsolvable
    # puzzle must still not be reported as SOLVED.
    puzzle = parse_puzzle(GA_UNSOLVABLE_TEXT)
    result = solve_ga(puzzle, _ga_cfg(weights=(0.0, 0.0, 0.0)))
    assert result.status == NOT_FOUND
    assert result.weighted_error == 0
    assert result.deviation == 2


def test_ga_uses_defaults_for_unset_fields(ga_unsolvable):
    # population_size etc. are None -> module defaults (unsolvable puzzle, so
    # the run cannot end early).
    result = solve_ga(ga_unsolvable, SolverConfig(
        time_limit=30.0, seed=1, max_generations=1))
    pop = ga.DEFAULT_POPULATION_SIZE
    assert result.status == NOT_FOUND
    assert result.evaluations == pop + _ga_offspring_per_generation(pop)


# ---------------------------------------------------------------------------
# Determinism / randomness
# ---------------------------------------------------------------------------

def test_ga_same_seed_same_config_identical_results(ga_sample):
    config = _ga_cfg(seed=11, population_size=30, max_generations=15,
                     record_history=True)
    first = solve_ga(ga_sample, config)
    second = solve_ga(ga_sample, config)
    assert _ga_result_fields(first) == _ga_result_fields(second)


def test_ga_different_seeds_explore_differently(ga_sample):
    outcomes = set()
    for seed in range(6):
        result = solve_ga(ga_sample, _ga_cfg(seed=seed, max_generations=3,
                                             record_history=True))
        outcomes.add((tuple(result.history), tuple(sorted(result.placement))))
    # The seed really drives the run: six seeds do not all behave the same.
    assert len(outcomes) > 1


def test_ga_independent_of_and_does_not_touch_global_random_state(ga_sample):
    config = _ga_cfg(seed=5, max_generations=10, record_history=True)

    random.seed(1)
    first = solve_ga(ga_sample, config)
    random.seed(999)
    second = solve_ga(ga_sample, config)
    assert _ga_result_fields(first) == _ga_result_fields(second)

    random.seed(123)
    before = random.getstate()
    solve_ga(ga_sample, config)
    assert random.getstate() == before


def test_ga_source_never_seeds_or_uses_global_random():
    tree = ast.parse(inspect.getsource(ga))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "random":
                assert node.attr in {"Random"}, (
                    f"genetic_algorithm uses random.{node.attr}; "
                    "only a local random.Random instance is allowed"
                )


# ---------------------------------------------------------------------------
# Gene representation / operators
# ---------------------------------------------------------------------------

def _is_gene_vector(genes, n):
    return (
        isinstance(genes, list)
        and len(genes) == n
        and all(type(g) is int and g in (0, 1) for g in genes)
    )


def test_ga_initial_population_shape_and_values():
    rng = random.Random(0)
    for n_genes in (0, 1, 2, 32):
        population = ga._initial_population(n_genes, 7, rng)
        assert len(population) == 7
        assert all(_is_gene_vector(ind, n_genes) for ind in population)
        # Individuals are independent lists.
        assert len({id(ind) for ind in population}) == 7


@pytest.mark.parametrize("n_genes", [0, 1, 2, 3, 40])
def test_ga_crossover_returns_new_valid_child_without_touching_parents(n_genes):
    rng = random.Random(7)
    parent_a = [1] * n_genes
    parent_b = [0] * n_genes
    for _ in range(50):
        child = ga._two_point_crossover(parent_a, parent_b, rng)
        assert _is_gene_vector(child, n_genes)
        assert child is not parent_a and child is not parent_b
        child.extend([1, 1])
        if child:
            child[0] = 1 - child[0]
    assert parent_a == [1] * n_genes
    assert parent_b == [0] * n_genes


def test_ga_crossover_genes_come_from_parents_in_position():
    rng = random.Random(3)
    a = [1, 1, 1, 1, 1, 1]
    b = [0, 0, 0, 0, 0, 0]
    for _ in range(30):
        child = ga._two_point_crossover(a, b, rng)
        # Pattern is a-b-a: ones, then a block of zeros, then ones.
        assert re.fullmatch(r"1*0*1*", "".join(map(str, child)))


def test_ga_mutation_extremes_and_values():
    rng = random.Random(0)
    genes = [0, 1, 0, 1, 1]
    ga._mutate(genes, 0.0, rng)
    assert genes == [0, 1, 0, 1, 1]
    ga._mutate(genes, 1.0, rng)
    assert genes == [1, 0, 1, 0, 0]
    assert _is_gene_vector(genes, 5)
    empty: list[int] = []
    ga._mutate(empty, 1.0, rng)
    assert empty == []


def test_ga_tournament_select_returns_valid_index_and_prefers_better():
    rng = random.Random(0)
    errors = [5.0, 1.0, 9.0, 3.0]
    picks = [ga._tournament_select(errors, 3, rng) for _ in range(200)]
    assert all(0 <= p < len(errors) for p in picks)
    assert picks.count(1) > picks.count(2)
    assert ga._tournament_select([4.0], 3, rng) == 0


def test_ga_all_evaluated_individuals_are_valid_gene_vectors(ga_sample):
    seen = []

    def spy_repair(puzzle, genes, rng):
        seen.append(list(genes))
        return genes

    run_ga(ga_sample, _ga_cfg(repair_rate=1.0, max_generations=4), spy_repair)
    n = len(ga_sample.eligible_cells)
    assert seen
    assert all(_is_gene_vector(g, n) for g in seen)


@pytest.mark.parametrize("text", ["#", "...", GA_UNSOLVABLE_TEXT, ".0.", "...\n.4.\n..."])
@pytest.mark.parametrize("pop_size", [1, 2, 3])
def test_ga_edge_case_puzzles_and_tiny_populations(text, pop_size):
    puzzle = parse_puzzle(text)
    result = solve_ga(puzzle, _ga_cfg(population_size=pop_size, max_generations=6,
                                      record_history=True))
    assert result.status in {SOLVED, NOT_FOUND}
    assert set(result.placement) <= set(puzzle.eligible_cells)
    evaluate(puzzle, result.placement)  # must not raise
    assert len(result.history) == result.generations + 1


def test_ga_placement_never_uses_forbidden_cells(ga_sample):
    result = solve_ga(ga_sample, _ga_cfg(population_size=50, max_generations=20))
    assert not (result.placement & ga_sample.forbidden_cells)


# ---------------------------------------------------------------------------
# Counters and history
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pop_size", [1, 2, 5, 10])
def test_ga_evaluation_count_matches_calls_to_evaluate(ga_unsolvable, monkeypatch, pop_size):
    calls = []
    real_evaluate = ga.evaluate

    def counting_evaluate(puzzle, placement):
        calls.append(1)
        return real_evaluate(puzzle, placement)

    monkeypatch.setattr(ga, "evaluate", counting_evaluate)
    gens = 4
    result = solve_ga(ga_unsolvable, _ga_cfg(population_size=pop_size, max_generations=gens))

    assert result.status == NOT_FOUND
    assert result.generations == gens
    assert result.evaluations == len(calls)
    assert result.evaluations == pop_size + gens * _ga_offspring_per_generation(pop_size)


def test_ga_generations_stop_at_max_generations(ga_sample):
    result = solve_ga(ga_sample, _ga_cfg(max_generations=3, population_size=8))
    assert result.status == NOT_FOUND
    assert result.generations == 3


def test_ga_history_recorded_only_when_requested(ga_sample):
    off = solve_ga(ga_sample, _ga_cfg(record_history=False))
    assert off.history == []
    default = solve_ga(ga_sample, _ga_cfg())
    assert default.history == []

    on = solve_ga(ga_sample, _ga_cfg(record_history=True, max_generations=12))
    assert len(on.history) == on.generations + 1
    assert all(isinstance(v, float) for v in on.history)
    assert all(later <= earlier for earlier, later in zip(on.history, on.history[1:]))
    assert on.history[-1] == on.weighted_error


def test_ga_history_when_solved_ends_at_zero():
    puzzle = parse_puzzle("...\n.#.\n...")
    result = solve_ga(puzzle, _ga_cfg(record_history=True, max_generations=100))
    assert result.status == SOLVED
    assert len(result.history) == result.generations + 1
    assert result.history[-1] == 0


def test_ga_history_complete_after_timeout(ga_unsolvable):
    result = solve_ga(ga_unsolvable, SolverConfig(
        time_limit=1e-9, seed=0, record_history=True))
    assert result.status == TIMEOUT
    assert len(result.history) == result.generations + 1


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------

def test_ga_not_found_at_generation_limit(ga_unsolvable):
    result = solve_ga(ga_unsolvable, _ga_cfg(max_generations=7))
    assert result.status == NOT_FOUND
    assert result.generations == 7
    assert result.status != PROVEN_UNSOLVABLE


def test_ga_timeout_when_time_limit_reached(ga_unsolvable):
    # Tiny limit: one evaluation happens, then the limit is noticed.
    result = solve_ga(ga_unsolvable, SolverConfig(time_limit=1e-9, seed=0))
    assert result.status == TIMEOUT
    assert result.evaluations == 1
    assert result.generations == 0


def test_ga_timeout_stops_a_search_with_no_other_limit(ga_unsolvable):
    # No max_generations: only the clock can stop an unsolvable puzzle.
    result = solve_ga(ga_unsolvable, SolverConfig(time_limit=0.05, seed=0, population_size=10))
    assert result.status == TIMEOUT
    assert result.generations >= 1


def test_ga_timeout_returns_evaluable_best_so_far(ga_sample):
    result = solve_ga(ga_sample, SolverConfig(time_limit=1e-9, seed=2))
    assert result.status == TIMEOUT
    breakdown = evaluate(ga_sample, result.placement)
    assert result.unlit == breakdown.unlit


def test_ga_solved_beats_timeout_when_first_individual_is_valid():
    puzzle = parse_puzzle("#")
    result = solve_ga(puzzle, SolverConfig(time_limit=1e-9, seed=0))
    assert result.status == SOLVED
    assert result.evaluations == 1 and result.generations == 0


def test_ga_never_returns_proven_unsolvable(ga_sample, ga_unsolvable):
    for puzzle in (ga_sample, ga_unsolvable):
        for cfg in (_ga_cfg(max_generations=2), SolverConfig(time_limit=1e-9, seed=1)):
            assert solve_ga(puzzle, cfg).status != PROVEN_UNSOLVABLE
            assert run_ga(puzzle, cfg, lambda p, g, r: g).status != PROVEN_UNSOLVABLE


# ---------------------------------------------------------------------------
# Repair-hook compatibility (tested without the memetic algorithm)
# ---------------------------------------------------------------------------

def _zero_repair(puzzle, genes, rng):
    return [0] * len(genes)


def test_ga_run_without_repair_matches_solve_ga(ga_sample):
    config = _ga_cfg(seed=8, max_generations=10, record_history=True)
    assert _ga_result_fields(run_ga(ga_sample, config)) == _ga_result_fields(
        solve_ga(ga_sample, config))
    assert _ga_result_fields(run_ga(ga_sample, config, None)) == _ga_result_fields(
        solve_ga(ga_sample, config))


def test_ga_repair_hook_receives_puzzle_valid_genes_and_local_rng(ga_sample):
    calls = []

    def hook(puzzle, genes, rng):
        calls.append((puzzle, list(genes), rng))
        return genes

    config = _ga_cfg(repair_rate=1.0, max_generations=3, seed=4)
    run_ga(ga_sample, config, hook)

    n = len(ga_sample.eligible_cells)
    assert calls
    assert all(c[0] is ga_sample for c in calls)
    assert all(_is_gene_vector(c[1], n) for c in calls)
    assert all(isinstance(c[2], random.Random) for c in calls)
    # One generator for the whole run, and it is not the global one.
    assert len({id(c[2]) for c in calls}) == 1


def test_ga_repair_rate_zero_never_repairs(ga_sample):
    calls = []
    pop, gens = 10, 5
    result = run_ga(
        ga_sample,
        _ga_cfg(population_size=pop, max_generations=gens, repair_rate=0.0),
        lambda p, g, r: calls.append(1) or g,
    )
    assert calls == []
    assert result.evaluations == pop + gens * _ga_offspring_per_generation(pop)


def test_ga_repair_rate_one_repairs_every_offspring_and_counts_reevaluations(ga_sample):
    calls = []
    pop, gens = 10, 5

    def hook(puzzle, genes, rng):
        calls.append(1)
        return _zero_repair(puzzle, genes, rng)

    result = run_ga(
        ga_sample,
        _ga_cfg(population_size=pop, max_generations=gens, repair_rate=1.0),
        hook,
    )
    offspring = gens * _ga_offspring_per_generation(pop)
    assert result.status == NOT_FOUND
    assert len(calls) == offspring
    # initial pop + (pre-repair eval + post-repair re-eval) per offspring
    assert result.evaluations == pop + 2 * offspring


def test_ga_repair_evaluations_match_real_evaluate_calls(ga_sample, monkeypatch):
    real_evaluate = ga.evaluate
    count = []
    monkeypatch.setattr(ga, "evaluate",
                        lambda p, pl: count.append(1) or real_evaluate(p, pl))
    repairs = []
    result = run_ga(
        ga_sample,
        _ga_cfg(population_size=12, max_generations=6, repair_rate=0.5, seed=21),
        lambda p, g, r: repairs.append(1) or _zero_repair(p, g, r),
    )
    offspring = 6 * _ga_offspring_per_generation(12)
    assert result.evaluations == len(count)
    assert result.evaluations == 12 + offspring + len(repairs)


def test_ga_repair_probability_is_respected(ga_unsolvable):
    calls = []
    pop, gens = 20, 30
    run_ga(
        ga_unsolvable,
        _ga_cfg(population_size=pop, max_generations=gens, repair_rate=0.5, seed=9),
        lambda p, g, r: calls.append(1) or g,
    )
    offspring = gens * _ga_offspring_per_generation(pop)  # 570
    # Fixed seed, so deterministic; bounds are ~10 standard deviations wide.
    assert offspring * 0.35 < len(calls) < offspring * 0.65


def test_ga_repaired_genes_replace_the_offspring(ga_sample):
    solution_genes = placement_to_genes(ga_sample, GA_SAMPLE_EASY_SOLUTION)
    calls = []
    pop = 10

    def hook(puzzle, genes, rng):
        calls.append(list(genes))
        return list(solution_genes)

    result = run_ga(
        ga_sample,
        _ga_cfg(population_size=pop, max_generations=5, repair_rate=1.0, seed=1),
        hook,
    )
    # The first offspring is repaired into the known solution, which then is
    # evaluated (counted) and returned: proof the repaired vector is the
    # individual, not just a temporary fitness helper.
    assert len(calls) == 1
    assert calls[0] != solution_genes
    assert result.status == SOLVED
    assert result.placement == GA_SAMPLE_EASY_SOLUTION
    assert result.generations == 1
    assert result.evaluations == pop + 2  # initial pop + pre-repair + re-eval


def test_ga_repaired_individuals_become_parents(ga_sample):
    # The hook always returns V = the known solution minus one bulb (a very
    # good but invalid vector). With mutation off, children of V-parents are
    # exactly V, so from generation 2 on the vectors handed to the hook must be
    # (almost) V, while generation-1 inputs come from the random initial
    # population and are far from V.
    solution_genes = placement_to_genes(ga_sample, GA_SAMPLE_EASY_SOLUTION)
    v = list(solution_genes)
    v[v.index(1)] = 0
    received = []

    def hook(puzzle, genes, rng):
        received.append(list(genes))
        return list(v)

    pop, gens = 10, 3
    per_gen = _ga_offspring_per_generation(pop)
    run_ga(
        ga_sample,
        _ga_cfg(population_size=pop, max_generations=gens, repair_rate=1.0,
                mutation_rate=0.0, seed=2),
        hook,
    )
    assert len(received) == gens * per_gen

    def distance(genes):
        return sum(a != b for a, b in zip(genes, v))

    first = [distance(g) for g in received[:per_gen]]
    later = [distance(g) for g in received[per_gen:]]
    assert sum(later) / len(later) < sum(first) / len(first) / 2


def test_ga_offspring_never_alias_parents(ga_sample):
    # The hook scribbles all-ones over the vector it is handed (in place) and
    # returns a *different* all-zero vector. If an offspring shared its list
    # with a parent (the crossover_rate=0 "copy" path), the scribble would
    # corrupt that parent and later children would arrive as all-ones.
    # Initial individuals have at most ~35% ones, so a legitimate all-ones
    # input is impossible.
    received = []

    def hook(puzzle, genes, rng):
        received.append(list(genes))
        for i in range(len(genes)):
            genes[i] = 1
        return [0] * len(genes)

    run_ga(
        ga_sample,
        _ga_cfg(population_size=10, max_generations=3, repair_rate=1.0,
                crossover_rate=0.0, mutation_rate=0.0, seed=6),
        hook,
    )
    assert received
    assert not any(all(g == 1 for g in vector) for vector in received)


def test_ga_repair_hook_may_return_the_same_list_it_was_given(ga_sample):
    def hook(puzzle, genes, rng):
        genes[0] = 1 - genes[0]
        return genes  # modified in place and returned

    result = run_ga(ga_sample, _ga_cfg(repair_rate=1.0, max_generations=5), hook)
    assert result.status in {SOLVED, NOT_FOUND}
    evaluate(ga_sample, result.placement)


def test_ga_repair_run_is_deterministic_and_uses_the_shared_rng(ga_sample):
    def noisy_repair(puzzle, genes, rng):
        out = list(genes)
        out[rng.randrange(len(out))] ^= 1  # consumes the GA's own generator
        return out

    config = _ga_cfg(seed=13, repair_rate=0.7, max_generations=10, record_history=True)
    first = run_ga(ga_sample, config, noisy_repair)
    second = run_ga(ga_sample, config, noisy_repair)
    assert _ga_result_fields(first) == _ga_result_fields(second)


def test_ga_repair_rate_none_defaults_to_always_when_hook_given(ga_sample):
    calls = []
    pop, gens = 6, 3
    run_ga(
        ga_sample,
        SolverConfig(time_limit=30.0, seed=0, population_size=pop, max_generations=gens),
        lambda p, g, r: calls.append(1) or _zero_repair(p, g, r),
    )
    assert len(calls) == gens * _ga_offspring_per_generation(pop)
    assert ga.DEFAULT_REPAIR_RATE == 1.0


def test_ga_rejects_malformed_repair_output(ga_sample):
    cfg = _ga_cfg(repair_rate=1.0)
    with pytest.raises(ValueError, match="length"):
        run_ga(ga_sample, cfg, lambda p, g, r: g[:-1])
    with pytest.raises(ValueError):
        run_ga(ga_sample, cfg, lambda p, g, r: [2] * len(g))
    with pytest.raises(ValueError):
        run_ga(ga_sample, cfg, lambda p, g, r: [True] * len(g))


def test_ga_does_not_import_memetic_algorithm():
    tree = ast.parse(inspect.getsource(ga))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert "memetic_algorithm" not in imported


# ===========================================================================
# GA SECTION (Moaz) -- END
# ===========================================================================


# ===========================================================================
# BACKTRACKING SECTION (Khudair) -- START
# Self-contained: imports, fixtures, and helpers are prefixed/local so this
# section coexists cleanly with GA and MA sections without name clashes.
# ===========================================================================
import ast as bt_ast
import inspect as bt_inspect
import random as bt_random
import sys as bt_sys
from pathlib import Path as BtPath

import pytest

_BT_ROOT = str(BtPath(__file__).resolve().parent.parent)
if _BT_ROOT not in bt_sys.path:
    bt_sys.path.insert(0, _BT_ROOT)

import backtracking as bt
from backtracking import solve_backtracking
from puzzle_engine import (
    evaluate as bt_evaluate,
    parse_puzzle as bt_parse_puzzle,
)
from solver_types import (
    NOT_FOUND as BT_NOT_FOUND,
    PROVEN_UNSOLVABLE as BT_PROVEN_UNSOLVABLE,
    SOLVED as BT_SOLVED,
    TIMEOUT as BT_TIMEOUT,
    SolverConfig as BtSolverConfig,
    SolverResult as BtSolverResult,
)
from validator import validate_solution as bt_validate_solution

BT_SAMPLE_EASY_TEXT = """name: sample_easy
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


@pytest.fixture
def bt_sample_easy():
    return bt_parse_puzzle(BT_SAMPLE_EASY_TEXT)


def _bt_cfg(**overrides):
    params = dict(time_limit=10.0, seed=0)
    params.update(overrides)
    return BtSolverConfig(**params)


def _bt_assert_errors_match_engine(puzzle, result):
    breakdown = bt_evaluate(puzzle, result.placement)
    assert (result.unlit, result.conflicts, result.deviation) == (
        breakdown.unlit, breakdown.conflicts, breakdown.deviation,
    )
    return breakdown


# ---------------------------------------------------------------------------
# Contract & empty-placement / zero-white edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid_text", ["#", "##\n##", "0#"])
def test_bt_solves_zero_white_empty_placement_and_meets_contract(grid_text):
    puzzle = bt_parse_puzzle(f"name: empty_ok\n\n{grid_text}")
    result = solve_backtracking(puzzle, _bt_cfg(seed=7))

    assert isinstance(result, BtSolverResult)
    assert result.algorithm == "Backtracking"
    assert result.puzzle == "empty_ok"
    assert result.seed == 7
    assert result.status == BT_SOLVED
    assert result.placement == set()
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert result.weighted_error is None
    assert result.elapsed_seconds == 0.0
    assert result.validated is None
    assert result.generations == 0
    assert result.history == []
    assert result.nodes >= 0
    assert result.backtracks == 0
    assert result.evaluations >= 1
    assert result.message
    assert bt_validate_solution(puzzle, result.placement).valid


@pytest.mark.parametrize("grid_text, expected_deviation", [
    ("11", 2),
    ("1#", 1),
    ("#\n2", 2),
])
def test_bt_zero_white_with_nonzero_number_is_proven_unsolvable(
    grid_text, expected_deviation
):
    puzzle = bt_parse_puzzle(grid_text)
    result = solve_backtracking(puzzle, _bt_cfg(seed=3))

    assert isinstance(result, BtSolverResult)
    assert result.algorithm == "Backtracking"
    assert result.status == BT_PROVEN_UNSOLVABLE
    assert result.placement == set()
    assert result.unlit == 0
    assert result.conflicts == 0
    assert result.deviation == expected_deviation
    assert result.weighted_error is None
    assert result.evaluations >= 1
    assert result.message
    assert not bt_validate_solution(puzzle, result.placement).valid


# ---------------------------------------------------------------------------
# Solvable puzzles & complete search
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid_text", [
    ".",
    "...",
    "1.",
    ".2.",
    "...\n.#.\n...",
    "...\n.4.\n...",
    "..0\n...\n0..",
    "....\n....\n....\n....",
    "....\n.1..\n..1.\n....",
])
def test_bt_solves_small_and_branching_puzzles(grid_text):
    puzzle = bt_parse_puzzle(grid_text)
    result = solve_backtracking(puzzle, _bt_cfg())

    assert result.status == BT_SOLVED
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert result.weighted_error is None
    assert bt_evaluate(puzzle, result.placement).total_error == 0
    assert bt_validate_solution(puzzle, result.placement).valid
    assert not (result.placement & puzzle.forbidden_cells)
    assert result.placement <= set(puzzle.eligible_cells)


def test_bt_solves_puzzle_requiring_backtracking_and_distant_illumination():
    # This 5x5 board exercises backtracking across interacting numbered clues.
    backtracking_puzzle = bt_parse_puzzle("0....\n...1#\n.....\n.3...\n...2.")
    bt_result = solve_backtracking(backtracking_puzzle, _bt_cfg())

    assert bt_result.status == BT_SOLVED
    assert bt_result.backtracks > 0
    assert (bt_result.unlit, bt_result.conflicts, bt_result.deviation) == (0, 0, 0)
    assert bt_validate_solution(backtracking_puzzle, bt_result.placement).valid
    assert not (bt_result.placement & backtracking_puzzle.forbidden_cells)

    # Only (0, 3) is eligible; it must illuminate forbidden (0, 1) across (0, 2).
    corridor_puzzle = bt_parse_puzzle("0....\n#00#0")
    corridor_result = solve_backtracking(corridor_puzzle, _bt_cfg())

    assert corridor_result.status == BT_SOLVED
    assert corridor_result.placement == {(0, 3)}
    assert bt_validate_solution(corridor_puzzle, corridor_result.placement).valid
    assert not (corridor_result.placement & corridor_puzzle.forbidden_cells)


def test_bt_solves_sample_easy(bt_sample_easy):
    result = solve_backtracking(bt_sample_easy, _bt_cfg(seed=42))

    assert isinstance(result, BtSolverResult)
    assert result.algorithm == "Backtracking"
    assert result.puzzle == "sample_easy"
    assert result.seed == 42
    assert result.status == BT_SOLVED
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert result.weighted_error is None
    assert result.elapsed_seconds == 0.0
    assert result.validated is None
    assert result.evaluations >= 1
    assert result.nodes >= 1
    assert bt_evaluate(bt_sample_easy, result.placement).total_error == 0
    assert bt_validate_solution(bt_sample_easy, result.placement).valid
    assert not (result.placement & bt_sample_easy.forbidden_cells)


# ---------------------------------------------------------------------------
# Provably unsolvable puzzles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid_text", [
    # Both isolated white cells must hold bulbs, violating the 1-cell between them.
    ".1.",
    # Corner 4 has only 2 adjacent white cells.
    "4.\n..",
    # White center surrounded by 0-cells cannot hold a bulb or be lit.
    ".0.\n0.0\n.0.",
    # 2-cell whose only two white neighbors are both forbidden by a 0-cell.
    "2.\n.0",
    # Non-trivial unsolvable board requiring constraint search to disprove.
    ".1..\n...2\n.1..",
])
def test_bt_proves_unsolvable_puzzles(grid_text):
    puzzle = bt_parse_puzzle(grid_text)
    result = solve_backtracking(puzzle, _bt_cfg())

    assert result.status == BT_PROVEN_UNSOLVABLE
    assert result.weighted_error is None
    assert result.evaluations >= 1
    assert result.message
    breakdown = _bt_assert_errors_match_engine(puzzle, result)
    assert breakdown.total_error > 0
    assert not bt_validate_solution(puzzle, result.placement).valid
    assert result.placement <= set(puzzle.eligible_cells)


# ---------------------------------------------------------------------------
# Time and node limits (deterministic clock / max_nodes)
# ---------------------------------------------------------------------------

def _bt_stepping_clock(values):
    """Return a deterministic clock callable yielding values then repeating the last."""
    seq = list(values)
    index = 0

    def fake_perf_counter():
        nonlocal index
        val = seq[index]
        if index < len(seq) - 1:
            index += 1
        return val

    return fake_perf_counter


def test_bt_timeout_stops_cleanly_and_returns_evaluated_best_placement(monkeypatch):
    puzzle = bt_parse_puzzle("....\n....\n....\n....")
    # Call 1 (__init__ deadline): 0.0 -> deadline=1.0
    # Call 2 (root node): 0.1 -> ok
    # Call 3 (branch 1 node): 0.2 -> places first bulb, records non-empty best
    # Call 4 (next child node): 2.0 -> exceeds deadline -> TIMEOUT
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 0.2, 2.0])
    )

    result = solve_backtracking(puzzle, _bt_cfg(time_limit=1.0))

    assert result.status == BT_TIMEOUT
    assert result.status != BT_PROVEN_UNSOLVABLE
    assert result.weighted_error is None
    assert result.nodes >= 2
    assert result.evaluations >= 1
    assert len(result.placement) >= 1
    assert result.placement <= set(puzzle.eligible_cells)
    _bt_assert_errors_match_engine(puzzle, result)
    assert result.conflicts == 0
    assert result.unlit < len(puzzle.white_cells)


def test_bt_timeout_on_unsolvable_puzzle_never_claims_proven_unsolvable(monkeypatch):
    puzzle = bt_parse_puzzle(".1..\n...2\n.1..")
    # Allow root node to start, then expire clock before branching finishes.
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 5.0])
    )

    result = solve_backtracking(puzzle, _bt_cfg(time_limit=1.0))

    assert result.status == BT_TIMEOUT
    assert result.status != BT_PROVEN_UNSOLVABLE
    _bt_assert_errors_match_engine(puzzle, result)


def test_bt_solved_beats_timeout_on_empty_placement_puzzle(monkeypatch):
    puzzle = bt_parse_puzzle("#")
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 100.0])
    )

    result = solve_backtracking(puzzle, _bt_cfg(time_limit=1.0))

    assert result.status == BT_SOLVED
    assert result.placement == set()
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)


def test_bt_solved_during_propagation_beats_subsequent_timeout(monkeypatch):
    # On "1.", root seeds both numbered and illumination queues with index 0.
    # Popping the first entry places (0, 1) and solves the board; expiring the
    # clock afterward must NOT discard the already-found valid solution.
    puzzle = bt_parse_puzzle("1.")
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 0.2, 100.0])
    )

    result = solve_backtracking(puzzle, _bt_cfg(time_limit=1.0, max_nodes=1))

    assert result.status == BT_SOLVED
    assert result.placement == {(0, 1)}
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert bt_validate_solution(puzzle, result.placement).valid


def test_bt_limit_precedence_between_time_limit_and_max_nodes(monkeypatch):
    puzzle = bt_parse_puzzle(".....\n.....\n.....\n.....\n.....")

    # Clock expires before max_nodes is reached -> TIMEOUT wins.
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 5.0])
    )
    timeout_res = solve_backtracking(
        puzzle, _bt_cfg(time_limit=1.0, max_nodes=10)
    )
    assert timeout_res.status == BT_TIMEOUT
    assert timeout_res.nodes < 10

    # Node budget exhausted while time remains -> NOT_FOUND wins.
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 0.2, 0.3])
    )
    node_res = solve_backtracking(
        puzzle, _bt_cfg(time_limit=10.0, max_nodes=2)
    )
    assert node_res.status == BT_NOT_FOUND
    assert node_res.nodes == 2


@pytest.mark.parametrize("node_limit", [1, 2, 3])
def test_bt_respects_max_nodes_and_returns_not_found(node_limit):
    puzzle = bt_parse_puzzle(".....\n.....\n.....\n.....\n.....")
    result = solve_backtracking(puzzle, _bt_cfg(max_nodes=node_limit))

    assert result.status == BT_NOT_FOUND
    assert result.status != BT_PROVEN_UNSOLVABLE
    assert result.nodes <= node_limit
    assert result.nodes == node_limit
    assert result.weighted_error is None
    assert result.evaluations >= 1
    assert result.placement <= set(puzzle.eligible_cells)
    _bt_assert_errors_match_engine(puzzle, result)
    assert result.conflicts == 0
    if node_limit >= 2:
        assert len(result.placement) >= 1
        assert result.unlit < len(puzzle.white_cells)


def test_bt_max_nodes_on_unsolvable_puzzle_never_claims_proven_unsolvable():
    puzzle = bt_parse_puzzle(".1..\n...2\n.1..")
    result = solve_backtracking(puzzle, _bt_cfg(max_nodes=1))

    assert result.status == BT_NOT_FOUND
    assert result.status != BT_PROVEN_UNSOLVABLE
    assert result.nodes == 1
    _bt_assert_errors_match_engine(puzzle, result)


# ---------------------------------------------------------------------------
# Determinism, evaluation accounting, legality, completeness & integration
# ---------------------------------------------------------------------------

def _bt_result_snapshot(result):
    return (
        result.algorithm,
        result.puzzle,
        result.seed,
        result.status,
        sorted(result.placement),
        result.unlit,
        result.conflicts,
        result.deviation,
        result.weighted_error,
        result.nodes,
        result.backtracks,
        result.generations,
        result.evaluations,
        list(result.history),
        result.message,
    )


def test_bt_deterministic_and_does_not_touch_global_random(bt_sample_easy):
    config = _bt_cfg(seed=11)

    bt_random.seed(1)
    first = solve_backtracking(bt_sample_easy, config)
    bt_random.seed(999)
    second = solve_backtracking(bt_sample_easy, config)
    assert _bt_result_snapshot(first) == _bt_result_snapshot(second)

    bt_random.seed(123)
    before = bt_random.getstate()
    solve_backtracking(bt_sample_easy, config)
    assert bt_random.getstate() == before


def test_bt_preserves_puzzle_immutability(bt_sample_easy):
    before_fields = (
        bt_sample_easy.rows,
        bt_sample_easy.cols,
        bt_sample_easy.name,
        bt_sample_easy.difficulty,
        bt_sample_easy.expected,
        bt_sample_easy.raw_grid,
        bt_sample_easy.white_cells,
        bt_sample_easy.numbered_cells,
        bt_sample_easy.h_segments,
        bt_sample_easy.v_segments,
        bt_sample_easy.forbidden_cells,
        bt_sample_easy.eligible_cells,
    )
    before_h_idx = dict(bt_sample_easy._h_seg_index)
    before_v_idx = dict(bt_sample_easy._v_seg_index)

    solve_backtracking(bt_sample_easy, _bt_cfg())

    after_fields = (
        bt_sample_easy.rows,
        bt_sample_easy.cols,
        bt_sample_easy.name,
        bt_sample_easy.difficulty,
        bt_sample_easy.expected,
        bt_sample_easy.raw_grid,
        bt_sample_easy.white_cells,
        bt_sample_easy.numbered_cells,
        bt_sample_easy.h_segments,
        bt_sample_easy.v_segments,
        bt_sample_easy.forbidden_cells,
        bt_sample_easy.eligible_cells,
    )
    assert after_fields == before_fields
    assert bt_sample_easy._h_seg_index == before_h_idx
    assert bt_sample_easy._v_seg_index == before_v_idx


def test_bt_module_has_clean_dependencies_and_no_random():
    tree = bt_ast.parse(bt_inspect.getsource(bt))
    imported = set()
    for node in bt_ast.walk(tree):
        if isinstance(node, bt_ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, bt_ast.ImportFrom):
            imported.add(node.module)

    forbidden_imports = {
        "random", "validator", "benchmark", "genetic_algorithm",
        "memetic_algorithm", "interface", "main",
    }
    assert not (imported & forbidden_imports)


def test_bt_evaluation_count_matches_real_evaluate_calls(
    bt_sample_easy, monkeypatch
):
    real_evaluate = bt.evaluate
    calls = []

    def counting_evaluate(puzzle, placement):
        calls.append(1)
        return real_evaluate(puzzle, placement)

    monkeypatch.setattr(bt, "evaluate", counting_evaluate)

    for puzzle, cfg in (
        (bt_sample_easy, _bt_cfg()),
        (bt_parse_puzzle("#"), _bt_cfg()),
        (bt_parse_puzzle(".1..\n...2\n.1.."), _bt_cfg()),
        (bt_parse_puzzle(".....\n.....\n.....\n.....\n....."), _bt_cfg(max_nodes=2)),
    ):
        calls.clear()
        result = solve_backtracking(puzzle, cfg)
        assert result.evaluations == len(calls)
        assert result.evaluations >= 1


def test_bt_never_places_bulbs_on_forbidden_or_black_cells_across_outcomes(
    bt_sample_easy, monkeypatch
):
    unsolvable = bt_parse_puzzle("..0\n.4.\n0..")
    branching_with_zero = bt_parse_puzzle("..0.\n....\n....\n.0..")

    cases = [
        solve_backtracking(bt_sample_easy, _bt_cfg()),
        solve_backtracking(unsolvable, _bt_cfg()),
        solve_backtracking(branching_with_zero, _bt_cfg(max_nodes=2)),
    ]
    monkeypatch.setattr(
        bt.time, "perf_counter", _bt_stepping_clock([0.0, 0.1, 0.2, 5.0])
    )
    cases.append(solve_backtracking(branching_with_zero, _bt_cfg(time_limit=1.0)))

    for puzzle, result in zip(
        (bt_sample_easy, unsolvable, branching_with_zero, branching_with_zero),
        cases,
    ):
        eligible = set(puzzle.eligible_cells)
        assert result.placement <= eligible
        assert not (result.placement & puzzle.forbidden_cells)
        for r, c in result.placement:
            assert puzzle.raw_grid[r][c] == "."


def test_bt_matches_brute_force_oracle_on_diverse_3x3_boards():
    """Verify soundness and completeness against an independent brute-force oracle."""
    rng = bt_random.Random(2026)
    alphabet = [".", ".", ".", ".", ".", "#", "0", "1", "2", "3", "4"]

    saw_solvable = 0
    saw_unsolvable = 0
    for _ in range(40):
        grid = "\n".join(
            "".join(rng.choice(alphabet) for _ in range(3)) for _ in range(3)
        )
        puzzle = bt_parse_puzzle(grid)
        eligible = puzzle.eligible_cells
        n = len(eligible)

        oracle_solvable = False
        for mask in range(1 << n):
            candidate = {eligible[i] for i in range(n) if (mask >> i) & 1}
            if bt_validate_solution(puzzle, candidate).valid:
                oracle_solvable = True
                break

        result = solve_backtracking(puzzle, _bt_cfg())
        if oracle_solvable:
            saw_solvable += 1
            assert result.status == BT_SOLVED, f"Missed solution on:\n{grid}"
            assert bt_validate_solution(puzzle, result.placement).valid
            assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
        else:
            saw_unsolvable += 1
            assert result.status == BT_PROVEN_UNSOLVABLE, (
                f"Expected PROVEN_UNSOLVABLE on:\n{grid}"
            )
            assert not bt_validate_solution(puzzle, result.placement).valid

    assert saw_solvable > 0
    assert saw_unsolvable > 0


def test_bt_integrates_with_benchmark_run_one(bt_sample_easy):
    import benchmark as bt_benchmark

    assert bt_benchmark.is_available("Backtracking") is True

    solved = bt_benchmark.run_one(bt_sample_easy, "Backtracking", _bt_cfg(seed=5))
    assert solved.status == BT_SOLVED
    assert solved.validated is True
    assert solved.elapsed_seconds >= 0.0
    assert solved.weighted_error is None
    assert (solved.unlit, solved.conflicts, solved.deviation) == (0, 0, 0)

    unsolvable = bt_parse_puzzle(".1..\n...2\n.1..")
    proved = bt_benchmark.run_one(unsolvable, "Backtracking", _bt_cfg(seed=5))
    assert proved.status == BT_PROVEN_UNSOLVABLE
    assert proved.validated is False
    assert proved.elapsed_seconds >= 0.0
    assert proved.weighted_error is None


# ===========================================================================
# BACKTRACKING SECTION (Khudair) -- END
# ===========================================================================


# ===========================================================================
# MA SECTION (Zein) -- START
# Self-contained: imports, fixtures, and helpers are prefixed/local so this
# section coexists cleanly with the GA and Backtracking sections.
# ===========================================================================
import inspect as ma_inspect
import random as ma_random
import sys as ma_sys
from pathlib import Path as MaPath

import pytest

_MA_ROOT = str(MaPath(__file__).resolve().parent.parent)
if _MA_ROOT not in ma_sys.path:
    ma_sys.path.insert(0, _MA_ROOT)

import benchmark as ma_benchmark
import genetic_algorithm as ma_ga_module
import memetic_algorithm as ma
from memetic_algorithm import solve_ma
from puzzle_engine import (
    evaluate as ma_evaluate,
    genes_to_placement as ma_genes_to_placement,
    parse_puzzle as ma_parse_puzzle,
    placement_to_genes as ma_placement_to_genes,
)
from solver_types import (
    NOT_FOUND as MA_NOT_FOUND,
    PROVEN_UNSOLVABLE as MA_PROVEN_UNSOLVABLE,
    SOLVED as MA_SOLVED,
    TIMEOUT as MA_TIMEOUT,
    SolverConfig as MaSolverConfig,
    SolverResult as MaSolverResult,
)
from validator import validate_solution as ma_validate_solution

MA_SAMPLE_EASY_TEXT = """name: sample_easy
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

MA_SAMPLE_EASY_SOLUTION = {
    (0, 0), (0, 6), (1, 3), (2, 2), (3, 1),
    (3, 5), (4, 4), (5, 3), (6, 0), (6, 6),
}


@pytest.fixture
def ma_sample():
    return ma_parse_puzzle(MA_SAMPLE_EASY_TEXT)


def _ma_cfg(**overrides):
    params = dict(time_limit=30.0, seed=0, population_size=20, max_generations=5)
    params.update(overrides)
    return MaSolverConfig(**params)


def _ma_total(puzzle, placement):
    return ma_evaluate(puzzle, set(placement)).total_error


def _ma_board(grid_text, bulbs=()):
    puzzle = ma_parse_puzzle(grid_text)
    return puzzle, ma._Board(puzzle, set(bulbs))


def _ma_random_puzzle(size, seed):
    """Deterministic random board: ~18% black cells, numbers taken from a
    random bulb layout (not necessarily solvable; used for robustness)."""
    rng = ma_random.Random(seed)
    black = {(r, c) for r in range(size) for c in range(size) if rng.random() < 0.18}
    whites = [(r, c) for r in range(size) for c in range(size) if (r, c) not in black]
    bulbs = {cell for cell in whites if rng.random() < 0.25}
    rows = []
    for r in range(size):
        row = ""
        for c in range(size):
            if (r, c) not in black:
                row += "."
            elif rng.random() < 0.5:
                count = sum(
                    1 for d in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if (r + d[0], c + d[1]) in bulbs
                )
                row += str(count)
            else:
                row += "#"
        rows.append(row)
    return ma_parse_puzzle("\n".join(rows))


def _ma_random_genes(puzzle, rng):
    density = rng.uniform(0.05, 0.4)
    return [1 if rng.random() < density else 0 for _ in puzzle.eligible_cells]


def _ma_is_gene_vector(genes, n):
    return (
        isinstance(genes, list) and len(genes) == n
        and all(type(g) is int and g in (0, 1) for g in genes)
    )


MA_EDGE_PUZZLES = {
    "no_numbered": "...\n...\n...",
    "only_zero": ".0.\n...\n...",
    "four": "...\n.4.\n...",
    "no_white": "##\n##",
    "zero_eligible": ".0.\n0.0\n.0.",
    "all_numbers_no_white": "11",
    "many_forbidden": "0.0.0\n.....\n0.0.0",
    "single_row": "....",
}


# ---------------------------------------------------------------------------
# A. Public API
# ---------------------------------------------------------------------------

def test_ma_public_api_signature_and_label(ma_sample):
    assert callable(solve_ma)
    assert list(ma_inspect.signature(solve_ma).parameters) == ["puzzle", "config"]
    result = solve_ma(ma_sample, _ma_cfg())
    assert isinstance(result, MaSolverResult)
    assert result.algorithm == "MA"
    assert result.puzzle == "sample_easy"
    assert result.seed == 0


def test_ma_registered_in_benchmark_as_the_real_solver():
    assert ma_benchmark.ALGORITHMS["MA"] is solve_ma
    assert ma_benchmark.is_available("MA")


def test_ma_module_dependency_direction():
    import ast
    tree = ast.parse(MaPath(ma.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert "benchmark" not in imported
    assert "backtracking" not in imported
    assert imported <= {
        "__future__", "random", "collections.abc", "genetic_algorithm",
        "puzzle_engine", "solver_types",
    }


# ---------------------------------------------------------------------------
# B. Repair vector contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(MA_EDGE_PUZZLES))
def test_ma_repair_vector_contract_on_edge_puzzles(name):
    puzzle = ma_parse_puzzle(MA_EDGE_PUZZLES[name])
    n = len(puzzle.eligible_cells)
    rng = ma_random.Random(3)
    for trial in range(10):
        genes = _ma_random_genes(puzzle, rng)
        snapshot = list(genes)
        repaired = ma._repair_genes(puzzle, genes, rng)
        assert _ma_is_gene_vector(repaired, n)
        assert genes == snapshot, "input list must not be modified"
        assert not any(isinstance(g, bool) for g in repaired)
        placement = ma_genes_to_placement(puzzle, repaired)
        assert not (placement & puzzle.forbidden_cells)
        assert placement <= set(puzzle.eligible_cells)
        assert _ma_total(puzzle, placement) <= _ma_total(
            puzzle, ma_genes_to_placement(puzzle, snapshot))


def test_ma_repair_handles_empty_gene_vector():
    puzzle = ma_parse_puzzle(MA_EDGE_PUZZLES["zero_eligible"])
    assert puzzle.eligible_cells == ()
    assert ma._repair_genes(puzzle, [], ma_random.Random(0)) == []
    assert list(ma._repair_genes(ma_parse_puzzle("##\n##"), [], ma_random.Random(0))) == []


def test_ma_repair_rejects_wrong_length_or_non_binary_input(ma_sample):
    rng = ma_random.Random(0)
    n = len(ma_sample.eligible_cells)
    with pytest.raises(ValueError):
        ma._repair_genes(ma_sample, [0] * (n - 1), rng)
    with pytest.raises(ValueError):
        ma._repair_genes(ma_sample, [True] + [0] * (n - 1), rng)


def test_ma_repair_does_not_mutate_the_puzzle(ma_sample):
    before = (ma_sample.white_cells, ma_sample.eligible_cells,
              ma_sample.forbidden_cells, ma_sample.h_segments, ma_sample.numbered_cells)
    rng = ma_random.Random(1)
    for _ in range(20):
        ma._repair_genes(ma_sample, _ma_random_genes(ma_sample, rng), rng)
    after = (ma_sample.white_cells, ma_sample.eligible_cells,
             ma_sample.forbidden_cells, ma_sample.h_segments, ma_sample.numbered_cells)
    assert before == after


# ---------------------------------------------------------------------------
# Internal board: must agree with the engine's evaluate()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_ma_board_counts_match_engine_evaluate_after_random_edits(seed):
    rng = ma_random.Random(seed)
    puzzle = _ma_random_puzzle(7 + seed, seed)
    if not puzzle.eligible_cells:
        pytest.skip("random board without eligible cells")
    board = ma._Board(puzzle, set())
    for _ in range(120):
        cell = rng.choice(puzzle.eligible_cells)
        (board.remove if cell in board.bulbs else board.add)(cell)
        e = ma_evaluate(puzzle, set(board.bulbs))
        assert (board.unlit, board.conflicts, board.deviation) == (
            e.unlit, e.conflicts, e.deviation)
        assert sorted(board.unlit_cells()) == sorted(e.unlit_cells)


def test_ma_board_trial_total_leaves_board_unchanged(ma_sample):
    board = ma._Board(ma_sample, {(0, 0), (2, 2)})
    snapshot = (set(board.bulbs), board.unlit, board.conflicts, board.deviation)
    board.trial_total(remove=(0, 0), add=(3, 1))
    board.trial_total(add=(6, 6))
    assert snapshot == (set(board.bulbs), board.unlit, board.conflicts, board.deviation)


# ---------------------------------------------------------------------------
# C. Individual rules
# ---------------------------------------------------------------------------

def test_ma_rule_0_block_removes_forbidden_and_non_white_bulbs():
    puzzle = ma_parse_puzzle(".0.\n...")
    assert puzzle.forbidden_cells == {(0, 0), (0, 2), (1, 1)}
    cleaned = ma._repair_0_blocks(puzzle, {(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)})
    assert cleaned == {(1, 0), (1, 2)}
    assert ma._repair_0_blocks(puzzle, set()) == set()


def test_ma_rule_0_block_keeps_valid_bulbs_untouched(ma_sample):
    assert ma._repair_0_blocks(ma_sample, MA_SAMPLE_EASY_SOLUTION) == MA_SAMPLE_EASY_SOLUTION


def test_ma_full_repair_never_uses_forbidden_cells_around_zeros():
    puzzle = ma_parse_puzzle("0....\n.....\n..0..\n.....\n....0")
    rng = ma_random.Random(11)
    for _ in range(40):
        repaired = ma._repair_genes(puzzle, _ma_random_genes(puzzle, rng), rng)
        assert not (ma_genes_to_placement(puzzle, repaired) & puzzle.forbidden_cells)


def test_ma_rule_4_block_places_and_locks_all_four_neighbours():
    puzzle, board = _ma_board("...\n.4.\n...")
    assert ma._repair_4_blocks(board) is True
    four = {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert board.bulbs == four
    assert board.locked == four
    assert board.deviation == 0
    assert board.total == 0, "the four neighbours alone solve this board"
    assert ma._repair_4_blocks(board) is False, "idempotent"


def test_ma_rule_4_block_generalises_to_saturated_edge_cells():
    # A 2 with only two white neighbours; a 1 with one white neighbour.
    puzzle, board = _ma_board(".2.")
    assert ma._repair_4_blocks(board)
    assert board.bulbs == {(0, 0), (0, 2)}
    puzzle, board = _ma_board("1.#")
    assert ma._repair_4_blocks(board)
    assert board.bulbs == {(0, 1)}


def test_ma_rule_4_block_ignores_non_saturated_and_unsatisfiable_cells():
    _, board = _ma_board("...\n.2.\n...")      # 2 of 4 neighbours: not forced
    assert ma._repair_4_blocks(board) is False and not board.bulbs
    _, board = _ma_board("3..")                # needs 3 bulbs, 1 neighbour
    assert ma._repair_4_blocks(board) is False and not board.bulbs
    _, board = _ma_board("0..")                # zero cells never force bulbs
    assert ma._repair_4_blocks(board) is False and not board.bulbs


def test_ma_rule_4_block_bulbs_survive_later_rules():
    puzzle, board = _ma_board("...\n.4.\n...", bulbs={(0, 0), (0, 2), (2, 0), (2, 2)})
    ma._repair_4_blocks(board)
    rng = ma_random.Random(0)
    ma._repair_numbered_cells(board, rng)
    ma._resolve_conflicts(board, rng)
    assert {(0, 1), (1, 0), (1, 2), (2, 1)} <= board.bulbs


def test_ma_rule_single_illuminator_forces_the_only_candidate():
    puzzle, board = _ma_board("0..")
    assert puzzle.eligible_cells == ((0, 2),)
    # (0,1) is forbidden; its only possible illuminator is (0,2).
    assert ma._repair_single_illuminators(board, ma_random.Random(0), forced_only=True)
    assert board.bulbs == {(0, 2)} and board.locked == {(0, 2)}
    assert board.total == 0


def test_ma_rule_single_illuminator_prefers_improving_candidate_for_unlit_cells():
    puzzle, board = _ma_board("...")
    before = board.total
    assert ma._repair_single_illuminators(board, ma_random.Random(0))
    assert board.total < before and board.total == 0
    assert len(board.bulbs) == 1 and not board.locked


def test_ma_rule_single_illuminator_never_adds_a_conflicting_bulb():
    # Row ".#." column layout: (0,0) is lit; unlit (2,2) can only be fixed by
    # candidates; whatever is chosen total error must strictly improve.
    puzzle, board = _ma_board("...\n.#.\n...", bulbs={(0, 0)})
    before = board.total
    ma._repair_single_illuminators(board, ma_random.Random(2))
    assert board.total <= before
    assert ma_evaluate(puzzle, set(board.bulbs)).conflicts == 0


def test_ma_rule_single_illuminator_no_change_when_everything_is_lit(ma_sample):
    board = ma._Board(ma_sample, MA_SAMPLE_EASY_SOLUTION)
    assert ma._repair_single_illuminators(board, ma_random.Random(0)) is False
    assert board.bulbs == MA_SAMPLE_EASY_SOLUTION


def test_ma_rule_conflict_resolution_removes_a_redundant_bulb():
    puzzle, board = _ma_board("...", bulbs={(0, 0), (0, 2)})
    assert board.conflicts == 1
    assert ma._resolve_conflicts(board, ma_random.Random(0))
    assert board.conflicts == 0 and board.unlit == 0
    assert len(board.bulbs) == 1, "illumination kept: exactly one bulb is removed"


def test_ma_rule_conflict_resolution_uses_engine_conflict_pairs_and_improves():
    puzzle, board = _ma_board("...\n...\n...", bulbs={(0, 0), (0, 1), (0, 2), (1, 1)})
    before = ma_evaluate(puzzle, set(board.bulbs))
    ma._resolve_conflicts(board, ma_random.Random(4))
    after = ma_evaluate(puzzle, set(board.bulbs))
    assert after.conflicts < before.conflicts
    assert after.total_error < before.total_error


def test_ma_rule_conflict_resolution_can_relocate_a_bulb():
    puzzle, board = _ma_board(
        "##.#\n11..\n....\n1...", bulbs={(1, 2), (1, 3), (2, 2), (3, 3)})
    before = board.total  # 5; the best pure removal only reaches 4
    assert ma._resolve_conflicts(board, ma_random.Random(0))
    assert board.total < before
    assert board.total == ma_evaluate(puzzle, set(board.bulbs)).total_error


def test_ma_rule_conflict_resolution_leaves_locked_and_non_improving_alone():
    # Two forced (locked) bulbs that see each other: nothing may be removed.
    puzzle, board = _ma_board("...", bulbs={(0, 0), (0, 2)})
    board.locked.update({(0, 0), (0, 2)})
    assert ma._resolve_conflicts(board, ma_random.Random(0)) is False
    assert board.bulbs == {(0, 0), (0, 2)}


def test_ma_rule_conflict_resolution_noop_without_conflicts(ma_sample):
    board = ma._Board(ma_sample, MA_SAMPLE_EASY_SOLUTION)
    assert ma._resolve_conflicts(board, ma_random.Random(0)) is False
    assert board.bulbs == MA_SAMPLE_EASY_SOLUTION


def test_ma_rule_numbered_repair_adds_the_best_neighbour_when_too_few():
    puzzle, board = _ma_board(".1.\n...")
    assert board.deviation == 1
    assert ma._repair_numbered_cells(board, ma_random.Random(0))
    assert board.deviation == 0
    assert board.bulbs == {(1, 1)}, "the neighbour that also lights the most cells"


def test_ma_rule_numbered_repair_removes_a_bulb_when_too_many():
    grid = "1...\n..1#\n.1..\n...."
    puzzle, board = _ma_board(grid, bulbs={(0, 1), (0, 3), (2, 0), (3, 1), (3, 2)})
    before = ma_evaluate(puzzle, set(board.bulbs))
    assert ma._repair_numbered_cells(board, ma_random.Random(0))
    after = ma_evaluate(puzzle, set(board.bulbs))
    assert after.total_error < before.total_error
    assert after.deviation < before.deviation


def test_ma_rule_numbered_repair_rejects_moves_that_do_not_help():
    # Both neighbours must stay lit; removing either bulb is a net wash, so the
    # numbered-cell rule must not fiddle with it.
    puzzle, board = _ma_board(".1.", bulbs={(0, 0), (0, 2)})
    assert board.total == 1
    assert ma._repair_numbered_cells(board, ma_random.Random(0)) is False
    assert board.bulbs == {(0, 0), (0, 2)}


@pytest.mark.parametrize("number", [0, 1, 2, 3, 4])
def test_ma_rule_numbered_repair_handles_every_number(number):
    grid = f"...\n.{number}.\n..."
    puzzle, board = _ma_board(grid)
    ma._repair_numbered_cells(board, ma_random.Random(0))
    assert board.bulbs <= set(puzzle.eligible_cells)
    assert board.deviation <= number
    assert board.total == ma_evaluate(puzzle, set(board.bulbs)).total_error


def test_ma_rule_numbered_repair_never_places_on_forbidden_cells():
    puzzle, board = _ma_board("0..\n.2.\n..0")
    ma._repair_numbered_cells(board, ma_random.Random(0))
    assert not (board.bulbs & puzzle.forbidden_cells)


# ---------------------------------------------------------------------------
# D. Correctness of the full repair pipeline
# ---------------------------------------------------------------------------

def test_ma_pipeline_solves_a_pure_forced_board_from_empty_genes():
    puzzle = ma_parse_puzzle("...\n.4.\n...")
    repaired = ma._repair_genes(puzzle, [0] * len(puzzle.eligible_cells), ma_random.Random(0))
    placement = ma_genes_to_placement(puzzle, repaired)
    assert placement == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert ma_validate_solution(puzzle, placement).valid


def test_ma_pipeline_leaves_a_valid_solution_unchanged(ma_sample):
    genes = ma_placement_to_genes(ma_sample, MA_SAMPLE_EASY_SOLUTION)
    repaired = ma._repair_genes(ma_sample, list(genes), ma_random.Random(0))
    assert repaired == genes


@pytest.mark.parametrize("size,seed", [(7, 1), (10, 2), (14, 3)])
def test_ma_pipeline_never_worsens_and_usually_improves_on_larger_boards(size, seed):
    puzzle = _ma_random_puzzle(size, seed)
    rng = ma_random.Random(seed)
    n = len(puzzle.eligible_cells)
    improved = 0
    for _ in range(30):
        genes = _ma_random_genes(puzzle, rng)
        before = _ma_total(puzzle, ma_genes_to_placement(puzzle, genes))
        repaired = ma._repair_genes(puzzle, list(genes), rng)
        assert _ma_is_gene_vector(repaired, n)
        placement = ma_genes_to_placement(puzzle, repaired)
        assert not (placement & puzzle.forbidden_cells)
        after = _ma_total(puzzle, placement)
        assert after <= before
        improved += after < before
    assert improved > 0, "repair should help on at least some random individuals"


def test_ma_pipeline_reduces_each_error_component_when_a_legal_improvement_exists(ma_sample):
    # Empty individual: many unlit cells, 10 bulbs needed.
    zeros = [0] * len(ma_sample.eligible_cells)
    before = ma_evaluate(ma_sample, set())
    repaired = ma._repair_genes(ma_sample, zeros, ma_random.Random(0))
    after = ma_evaluate(ma_sample, ma_genes_to_placement(ma_sample, repaired))
    assert after.unlit < before.unlit
    assert after.deviation < before.deviation
    # Heavily conflicting individual: all ones.
    ones = [1] * len(ma_sample.eligible_cells)
    before = ma_evaluate(ma_sample, ma_genes_to_placement(ma_sample, ones))
    repaired = ma._repair_genes(ma_sample, ones, ma_random.Random(0))
    after = ma_evaluate(ma_sample, ma_genes_to_placement(ma_sample, repaired))
    assert after.conflicts < before.conflicts
    assert after.total_error < before.total_error


def test_ma_pipeline_never_returns_a_worse_vector_even_on_unsatisfiable_boards():
    # Number 3 with a single neighbour can never be met; repair must stay safe.
    puzzle = ma_parse_puzzle("3..\n...\n..3")
    rng = ma_random.Random(8)
    for _ in range(30):
        genes = _ma_random_genes(puzzle, rng)
        repaired = ma._repair_genes(puzzle, list(genes), rng)
        assert _ma_total(puzzle, ma_genes_to_placement(puzzle, repaired)) <= _ma_total(
            puzzle, ma_genes_to_placement(puzzle, genes))


# ---------------------------------------------------------------------------
# E. Integration with the real GA and the benchmark
# ---------------------------------------------------------------------------

def test_ma_solve_ma_calls_run_ga_with_the_repair_hook(ma_sample, monkeypatch):
    calls = []
    real_run_ga = ma.run_ga

    def spy(puzzle, config, repair_fn=None):
        calls.append((puzzle, config, repair_fn))
        return real_run_ga(puzzle, config, repair_fn=repair_fn)

    monkeypatch.setattr(ma, "run_ga", spy)
    config = _ma_cfg()
    result = solve_ma(ma_sample, config)
    assert len(calls) == 1
    assert calls[0][0] is ma_sample and calls[0][1] is config
    assert calls[0][2] is ma._repair_genes
    assert result.algorithm == "MA"


def test_ma_returns_the_ga_result_with_only_the_label_changed(ma_sample, monkeypatch):
    marker = MaSolverResult(
        algorithm="GA", puzzle="p", seed=9, status=MA_NOT_FOUND,
        generations=4, evaluations=77, history=[3.0, 2.0], message="note",
    )
    monkeypatch.setattr(ma, "run_ga", lambda *a, **k: marker)
    result = solve_ma(ma_sample, _ma_cfg())
    assert result is marker
    assert (result.algorithm, result.status, result.generations,
            result.evaluations, result.history, result.message) == (
        "MA", MA_NOT_FOUND, 4, 77, [3.0, 2.0], "note")


def test_ma_solves_sample_easy_and_validator_agrees(ma_sample):
    result = solve_ma(ma_sample, _ma_cfg(population_size=30, max_generations=200, seed=1))
    assert result.status == MA_SOLVED
    report = ma_validate_solution(ma_sample, result.placement)
    assert report.valid
    assert (result.unlit, result.conflicts, result.deviation) == (0, 0, 0)
    assert result.weighted_error == 0


def test_ma_through_benchmark_run_one(ma_sample):
    result = ma_benchmark.run_one(
        ma_sample, "MA", _ma_cfg(population_size=30, max_generations=200, seed=2))
    assert result.algorithm == "MA"
    assert result.validated is True
    assert result.status == MA_SOLVED
    assert result.elapsed_seconds >= 0.0
    assert result.weighted_error == 0


def test_ma_ga_still_works_and_is_independent_of_ma(ma_sample):
    plain = ma_ga_module.solve_ga(ma_sample, _ma_cfg(seed=5, max_generations=3))
    assert plain.algorithm == "GA"
    import ast
    tree = ast.parse(ma_inspect.getsource(ma_ga_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert "memetic_algorithm" not in imported


def test_ma_solves_larger_boards_without_errors():
    for size, seed in ((10, 4), (14, 5)):
        puzzle = _ma_random_puzzle(size, seed)
        result = ma_benchmark.run_one(
            puzzle, "MA", _ma_cfg(seed=seed, population_size=15, max_generations=4))
        assert result.algorithm == "MA"
        assert result.status in (MA_SOLVED, MA_NOT_FOUND, MA_TIMEOUT)
        assert result.validated == (result.status == MA_SOLVED)


# ---------------------------------------------------------------------------
# F. Reproducibility
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 7])
def test_ma_repair_same_genes_and_seed_give_identical_output(ma_sample, seed):
    gen = ma_random.Random(100 + seed)
    for _ in range(15):
        genes = _ma_random_genes(ma_sample, gen)
        a = ma._repair_genes(ma_sample, list(genes), ma_random.Random(seed))
        b = ma._repair_genes(ma_sample, list(genes), ma_random.Random(seed))
        assert list(a) == list(b)


def test_ma_repair_with_different_seeds_stays_valid(ma_sample):
    gen = ma_random.Random(3)
    n = len(ma_sample.eligible_cells)
    for _ in range(10):
        genes = _ma_random_genes(ma_sample, gen)
        for seed in range(6):
            repaired = ma._repair_genes(ma_sample, list(genes), ma_random.Random(seed))
            assert _ma_is_gene_vector(list(repaired), n)


def test_ma_repair_only_uses_the_supplied_rng(ma_sample, monkeypatch):
    # Poison the global module-level functions: repair must never touch them.
    def boom(*a, **k):
        raise AssertionError("global random used")
    for name in ("random", "choice", "shuffle", "randrange", "randint", "sample"):
        monkeypatch.setattr(ma_random, name, boom)
    rng = ma_random.Random(4)
    for _ in range(10):
        ma._repair_genes(ma_sample, _ma_random_genes(ma_sample, rng), rng)


def test_ma_source_has_no_global_random_usage():
    import ast
    tree = ast.parse(MaPath(ma.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "random" and node.attr != "Random"):
            pytest.fail(f"global random.{node.attr} used in memetic_algorithm.py")
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Random":
            pytest.fail("memetic_algorithm.py must not create its own generator")


def test_ma_same_seed_same_result(ma_sample):
    def snapshot(r):
        return (r.algorithm, r.status, sorted(r.placement), r.generations,
                r.evaluations, r.weighted_error, list(r.history))
    cfg = dict(seed=11, max_generations=6, record_history=True)
    assert snapshot(solve_ma(ma_sample, _ma_cfg(**cfg))) == snapshot(
        solve_ma(ma_sample, _ma_cfg(**cfg)))


# ---------------------------------------------------------------------------
# G. Config, evaluation counting and status
# ---------------------------------------------------------------------------

def test_ma_evaluations_are_the_gas_real_counts_only(ma_sample, monkeypatch):
    real = ma_ga_module.evaluate
    ga_calls = []

    def counting(puzzle, placement):
        ga_calls.append(1)
        return real(puzzle, placement)

    # Only the GA module's reference is patched, so internal repair calls to
    # the engine's evaluate() stay invisible to the GA counter (and to this one).
    monkeypatch.setattr(ma_ga_module, "evaluate", counting)
    result = solve_ma(ma_sample, _ma_cfg(seed=3, max_generations=3, repair_rate=1.0))
    assert result.evaluations == len(ga_calls)


@pytest.mark.parametrize("rate", [0.0, 0.5, 1.0, None])
def test_ma_repair_rate_values_run_and_validate(ma_sample, rate):
    result = solve_ma(ma_sample, _ma_cfg(repair_rate=rate, seed=6, max_generations=3))
    assert result.algorithm == "MA"
    assert result.status in (MA_SOLVED, MA_NOT_FOUND)


def test_ma_repair_rate_zero_equals_plain_ga_search(ma_sample):
    # rate 0 draws the same single random number per offspring but never calls
    # repair, so the trajectory differs from GA only by those draws; check that
    # nothing was repaired: evaluations = initial pop + one per offspring.
    cfg = _ma_cfg(repair_rate=0.0, seed=2, max_generations=3, population_size=10)
    result = solve_ma(ma_sample, cfg)
    if result.status == MA_NOT_FOUND:
        assert result.evaluations == 10 + 3 * 9


def test_ma_repair_rate_one_adds_one_reevaluation_per_offspring(ma_sample):
    cfg = _ma_cfg(repair_rate=1.0, seed=2, max_generations=3, population_size=10)
    result = solve_ma(ma_sample, cfg)
    if result.status == MA_NOT_FOUND:
        assert result.evaluations == 10 + 3 * 9 * 2


@pytest.mark.parametrize("record", [True, False])
def test_ma_history_flag(ma_sample, record):
    result = solve_ma(ma_sample, _ma_cfg(record_history=record, seed=4, max_generations=3))
    if record:
        assert len(result.history) == result.generations + 1
        assert all(a >= b for a, b in zip(result.history, result.history[1:]))
    else:
        assert result.history == []


def test_ma_very_short_time_limit_returns_a_valid_result(ma_sample):
    result = solve_ma(ma_sample, MaSolverConfig(
        time_limit=1e-9, seed=1, population_size=50, record_history=True))
    assert result.status in (MA_TIMEOUT, MA_SOLVED)
    assert len(result.history) == result.generations + 1
    assert ma_evaluate(ma_sample, result.placement).total_error == (
        result.unlit + result.conflicts + result.deviation)


def test_ma_never_claims_proven_unsolvable():
    puzzle = ma_parse_puzzle("11")
    result = solve_ma(puzzle, _ma_cfg(max_generations=3))
    assert result.status == MA_NOT_FOUND
    assert result.status != MA_PROVEN_UNSOLVABLE
    timed = solve_ma(puzzle, MaSolverConfig(time_limit=0.05, seed=1))
    assert timed.status == MA_TIMEOUT


def test_ma_solved_is_decided_by_raw_error_not_weighted_error(ma_sample):
    result = solve_ma(ma_sample, _ma_cfg(weights=(0, 0, 0), max_generations=4, seed=5))
    report = ma_validate_solution(ma_sample, result.placement)
    assert (result.status == MA_SOLVED) == report.valid
    unsolvable = solve_ma(
        ma_parse_puzzle("11"), _ma_cfg(weights=(0, 0, 0), max_generations=3))
    assert unsolvable.status == MA_NOT_FOUND
    assert unsolvable.weighted_error == 0


@pytest.mark.parametrize("name", sorted(MA_EDGE_PUZZLES))
def test_ma_edge_puzzles_end_to_end(name):
    puzzle = ma_parse_puzzle(MA_EDGE_PUZZLES[name])
    result = ma_benchmark.run_one(
        puzzle, "MA", _ma_cfg(seed=1, population_size=8, max_generations=40))
    assert result.algorithm == "MA"
    assert result.status in (MA_SOLVED, MA_NOT_FOUND)
    assert result.validated == (result.status == MA_SOLVED)
    assert not (result.placement & puzzle.forbidden_cells)


def test_ma_population_size_one_is_safe(ma_sample):
    result = solve_ma(ma_sample, _ma_cfg(population_size=1, max_generations=3))
    assert result.algorithm == "MA"


# ===========================================================================
# MA SECTION (Zein) -- END
# ===========================================================================
