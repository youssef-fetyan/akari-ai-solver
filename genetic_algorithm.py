"""
genetic_algorithm.py
====================
Purpose:
    Genetic algorithm on 0/1 gene vectors: weighted fitness, selection,
    crossover, mutation, evolution loop. Exposes an optional repair_fn hook so
    the memetic algorithm can reuse this loop unchanged.

Owner: Moaz

Imports / dependencies:
    puzzle_engine, solver_types (plus standard library).
    Must NEVER import memetic_algorithm (dependency direction: MA -> GA only).

Used by: memetic_algorithm.py, benchmark.py.

Contents (see CONTRACTS.md C6 and C7):
    - solve_ga                (public entry point; calls run_ga with no hook)
    - run_ga                  (shared loop; optional repair_fn)
    - weighted_error          (ErrorBreakdown + weights -> single number, 0 = valid)
    - Internal helpers (names chosen by owner, not frozen): initial population,
      selection, crossover, mutation, elitism, time-limit check.

Representation
--------------
An individual is a ``list[int]`` of 0/1 genes, one per cell of
``puzzle.eligible_cells``, in that exact order. Conversion to a placement and
evaluation always go through ``puzzle_engine.genes_to_placement`` and
``puzzle_engine.evaluate``; nothing is duplicated here.

Algorithm (generational GA with elitism)
----------------------------------------
1. Random initial population (each individual draws its own bulb density).
2. Each generation: keep ``ELITE_COUNT`` best individuals unchanged, then fill
   the rest with offspring: two tournament-selected parents -> two-point
   crossover (with probability ``crossover_rate``, otherwise a copy of parent
   1) -> per-gene bit-flip mutation (``mutation_rate``).
3. Optional repair hook (memetic algorithm), see ``run_ga``.
4. Stop on: valid solution (SOLVED), time limit (TIMEOUT), or
   ``max_generations`` completed without a solution (NOT_FOUND).

The GA never returns PROVEN_UNSOLVABLE.
"""

from __future__ import annotations

import random
import time
from typing import Callable, Optional, Sequence

import puzzle_engine as _puzzle_engine
from puzzle_engine import (
    ErrorBreakdown,
    Puzzle,
    _make_gene_evaluator,
    evaluate,
    genes_to_placement,
)
from solver_types import NOT_FOUND, SOLVED, TIMEOUT, SolverConfig, SolverResult

_ENGINE_EVALUATE = evaluate
_ENGINE_GENES_TO_PLACEMENT = genes_to_placement

DEFAULT_POPULATION_SIZE = 100
DEFAULT_CROSSOVER_RATE = 0.8
DEFAULT_REPAIR_RATE = 1.0

TOURNAMENT_SIZE = 3
ELITE_COUNT = 1
INITIAL_DENSITY_RANGE = (0.05, 0.35)

STAGNATION_BOOST_AFTER = 20
STAGNATION_RESTART_MIN = 45
CATACLYSM_FLIP_RATE = 0.15

RepairFn = Callable[[Puzzle, "list[int]", random.Random], Sequence[int]]
"""repair_fn(puzzle, gene_vector, random_generator) -> repaired gene vector."""


class _StopSearch(Exception):
    """Internal control flow: the search ended with the given status."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


def weighted_error(
    error_breakdown: ErrorBreakdown,
    weights: Sequence[float],
) -> float:
    """Combine raw error counts into one number (lower is better).

    ``weights`` is ``(w_unlit, w_conflicts, w_deviation)``, as in
    ``SolverConfig.weights``. Returns
    ``w0 * unlit + w1 * conflicts + w2 * deviation``.

    Note: with strictly positive weights, 0 means the placement is valid.
    ``SolverConfig`` also allows zero weights, in which case a zero here does
    not imply validity; the GA therefore decides SOLVED from
    ``error_breakdown.total_error == 0``, never from this value.
    """
    if len(weights) != 3:
        raise ValueError("weights must contain exactly three values")
    return float(
        weights[0] * error_breakdown.unlit
        + weights[1] * error_breakdown.conflicts
        + weights[2] * error_breakdown.deviation
    )


def _initial_population(
    n_genes: int, population_size: int, rng: random.Random
) -> list[list[int]]:
    """Random 0/1 individuals; each draws its own bulb density for diversity."""
    low, high = INITIAL_DENSITY_RANGE
    population: list[list[int]] = []
    for _ in range(population_size):
        density = rng.uniform(low, high)
        population.append(
            [1 if rng.random() < density else 0 for _ in range(n_genes)]
        )
    return population


def _tournament_select(
    errors: Sequence[float], size: int, rng: random.Random
) -> int:
    """Index of the best of ``size`` uniformly drawn individuals."""
    winner = rng.randrange(len(errors))
    for _ in range(size - 1):
        challenger = rng.randrange(len(errors))
        if errors[challenger] < errors[winner]:
            winner = challenger
    return winner


def _select_parent_pair(
    errors: Sequence[float], size: int, rng: random.Random
) -> tuple[int, int]:
    """Select two parent indices via tournament selection, avoiding self-pairing."""
    idx_a = _tournament_select(errors, size, rng)
    idx_b = _tournament_select(errors, size, rng)
    n = len(errors)
    if n > 1 and idx_b == idx_a:
        for _ in range(3):
            idx_b = _tournament_select(errors, size, rng)
            if idx_b != idx_a:
                break
        if idx_b == idx_a:
            idx_b = (idx_a + 1 + rng.randrange(n - 1)) % n
    return idx_a, idx_b


def _two_point_crossover(
    parent_a: Sequence[int], parent_b: Sequence[int], rng: random.Random
) -> list[int]:
    """One child: parent_a outside the cut points, parent_b between them.

    Genes are in row-major order, so contiguous slices are board bands.
    Always returns a new list; the parents are never modified or aliased.
    For ``n >= 2``, cut points are chosen strictly distinct (and not ``(0, n)``)
    so crossover always splices genes from both parents.
    """
    n = len(parent_a)
    if n < 2:
        cut_1 = rng.randrange(n + 1)
        cut_2 = rng.randrange(n + 1)
        if cut_1 > cut_2:
            cut_1, cut_2 = cut_2, cut_1
    else:
        cut_1 = rng.randrange(n)
        cut_2 = rng.randrange(cut_1 + 1, n + 1)
        if cut_1 == 0 and cut_2 == n:
            cut_2 = rng.randrange(1, n)
    return list(parent_a[:cut_1]) + list(parent_b[cut_1:cut_2]) + list(parent_a[cut_2:])


def _mutate(genes: list[int], rate: float, rng: random.Random) -> None:
    """Flip each gene independently with probability ``rate`` (in place).

    Only ever called on a freshly created offspring, never on a parent.
    """
    for i in range(len(genes)):
        if rng.random() < rate:
            genes[i] = 1 - genes[i]


def _checked_repair(repaired: Sequence[int], n_genes: int) -> list[int]:
    """Copy a repair_fn result into a fresh list, checking length and 0/1 ints."""
    if len(repaired) != n_genes:
        raise ValueError(
            f"repair_fn returned a gene vector of length {len(repaired)}; "
            f"expected {n_genes} (one gene per eligible cell)."
        )
    result = list(repaired)
    for i, g in enumerate(result):
        if type(g) is not int or (g != 0 and g != 1):
            raise ValueError(
                f"Invalid gene value {g!r} at index {i}: expected 0 or 1."
            )
    return result


def _deadline_checker(time_limit: float) -> Callable[[], bool]:
    """Return a zero-arg predicate that turns True once ``time_limit`` elapses."""
    deadline = time.perf_counter() + time_limit
    return lambda: time.perf_counter() >= deadline


def solve_ga(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
    """Plain genetic algorithm (no repair hook). Entry point for benchmark."""
    return run_ga(puzzle, config)


def run_ga(
    puzzle: Puzzle,
    config: SolverConfig,
    repair_fn: Optional[RepairFn] = None,
) -> SolverResult:
    """Run the GA loop; shared by ``solve_ga`` and the memetic algorithm.

    Config fields used: time_limit, seed, record_history, population_size,
    crossover_rate, mutation_rate, max_generations, weights, and (only when
    ``repair_fn`` is given) repair_rate. ``None`` fields fall back to the
    module defaults above.

    Repair hook (Lamarckian)
    ------------------------
    If ``repair_fn`` is given, each new offspring (after crossover and
    mutation) goes through this lifecycle:

    1. When ``repair_rate > 0.0``, one random draw ``rng.random() < repair_rate``
       decides whether this offspring is repaired (when ``repair_rate <= 0.0``,
       no draw is consumed, so MA with ``repair_rate=0.0`` follows the exact
       same PRNG stream as plain GA).
    2. If not repaired: evaluate once, as in the plain GA.
    3. If repaired: evaluate the offspring (counted), call
       ``repair_fn(puzzle, genes, rng)``, then evaluate the returned vector
       again (counted). The returned vector REPLACES the offspring; it is the
       individual that enters the next population and is used as a parent.

    ``rng`` is the single ``random.Random(config.seed)`` used by the whole run.
    The vector passed to ``repair_fn`` is a fresh list owned by the GA, so the
    hook may modify it in place and return it, or return a new sequence. The
    result must have exactly ``len(puzzle.eligible_cells)`` integer 0/1 genes,
    otherwise ``ValueError`` is raised.

    Counters: ``evaluations`` counts real ``evaluate()`` calls (initial
    population, every offspring, every post-repair re-evaluation).
    ``generations`` counts generations started (0 if the search ended while
    evaluating the initial population; a generation in which the solution
    was found or time ran out counts too).

    History (only if ``config.record_history``): best weighted error found so
    far (non-increasing). ``history[0]`` is the initial population;
    ``history[g]`` is after generation ``g``; so
    ``len(history) == generations + 1``.

    The result's ``algorithm`` is always ``"GA"``; a caller such as MA should
    set ``result.algorithm`` itself.
    """
    started = time.perf_counter()
    deadline = started + config.time_limit
    rng = random.Random(config.seed)

    n_genes = len(puzzle.eligible_cells)
    weights = config.weights
    pop_size = (
        DEFAULT_POPULATION_SIZE if config.population_size is None
        else config.population_size
    )
    crossover_rate = (
        DEFAULT_CROSSOVER_RATE if config.crossover_rate is None
        else config.crossover_rate
    )
    mutation_rate = (
        (1.0 / n_genes if n_genes else 0.0) if config.mutation_rate is None
        else config.mutation_rate
    )
    repair_rate = (
        DEFAULT_REPAIR_RATE if config.repair_rate is None
        else config.repair_rate
    )
    elite_count = min(ELITE_COUNT, pop_size - 1)
    tournament_size = min(TOURNAMENT_SIZE, pop_size)

    use_fast_eval = (
        evaluate is _ENGINE_EVALUATE
        and _puzzle_engine.evaluate is _ENGINE_EVALUATE
        and genes_to_placement is _ENGINE_GENES_TO_PLACEMENT
    )
    fast_eval = _make_gene_evaluator(puzzle) if use_fast_eval else None
    w0, w1, w2 = weights

    evaluations = 0
    generations = 0
    history: list[float] = []

    best_genes: Optional[list[int]] = None
    best_breakdown: Optional[ErrorBreakdown] = None
    best_counts: Optional[tuple[int, int, int]] = None
    best_key: Optional[tuple[float, int]] = None

    def score(genes: list[int], track: bool = True) -> float:
        """Evaluate ``genes`` (one counted evaluation).

        Updates the best-so-far unless ``track`` is False (a pre-repair
        offspring that is about to be replaced); a valid solution is always
        tracked. Raises _StopSearch on a valid solution or when time is up.
        """
        nonlocal evaluations, best_genes, best_breakdown, best_counts, best_key
        if fast_eval is not None:
            unlit, conflicts, deviation = fast_eval(genes)
            evaluations += 1
            werr = float(w0 * unlit + w1 * conflicts + w2 * deviation)
            total_err = unlit + conflicts + deviation
            solved = total_err == 0
            if track or solved:
                key = (werr, total_err)
                if best_key is None or key < best_key:
                    best_key = key
                    best_genes = list(genes)
                    best_counts = (unlit, conflicts, deviation)
        else:
            breakdown = evaluate(puzzle, genes_to_placement(puzzle, genes))
            evaluations += 1
            werr = weighted_error(breakdown, weights)
            total_err = breakdown.total_error
            solved = total_err == 0
            if track or solved:
                key = (werr, total_err)
                if best_key is None or key < best_key:
                    best_key = key
                    best_genes = list(genes)
                    best_breakdown = breakdown
        if solved:
            raise _StopSearch(SOLVED)
        if time.perf_counter() >= deadline:
            raise _StopSearch(TIMEOUT)
        return werr

    def record_history() -> None:
        if config.record_history:
            if best_key is None:
                raise RuntimeError("Cannot record history before any evaluation.")
            history.append(best_key[0])

    def process_offspring(child: list[int]) -> None:
        if repair_fn is not None and repair_rate > 0.0 and rng.random() < repair_rate:
            score(child, track=False)
            child = _checked_repair(repair_fn(puzzle, child, rng), n_genes)
        next_population.append(child)
        next_errors.append(score(child))

    status = NOT_FOUND
    try:
        population = _initial_population(n_genes, pop_size, rng)
        errors = [score(genes) for genes in population]
        record_history()

        epoch_best_error = min(errors)
        stagnant_gens = 0
        restart_after = max(STAGNATION_RESTART_MIN, n_genes // 2)
        low_density, high_density = INITIAL_DENSITY_RANGE

        while config.max_generations is None or generations < config.max_generations:
            generations += 1

            order = sorted(range(pop_size), key=errors.__getitem__)
            restarting = (
                mutation_rate > 0.0
                and n_genes > 0
                and stagnant_gens >= restart_after
            )
            if restarting:
                # Flush the trapped basin while keeping global best_genes/best_key
                # intact and preserving exact per-generation evaluation counts.
                next_population = [list(population[i]) for i in order[-elite_count:]] if elite_count else []
                next_errors = [errors[i] for i in order[-elite_count:]] if elite_count else []
                anchor = population[order[0]]
                offspring_slots = pop_size - len(next_population)
                cataclysm_slots = offspring_slots // 2
                for slot in range(offspring_slots):
                    if slot < cataclysm_slots:
                        child = list(anchor)
                        _mutate(child, CATACLYSM_FLIP_RATE, rng)
                    else:
                        density = rng.uniform(low_density, high_density)
                        child = [1 if rng.random() < density else 0 for _ in range(n_genes)]
                    process_offspring(child)
                population, errors = next_population, next_errors
                epoch_best_error = min(errors)
                stagnant_gens = 0
                record_history()
                continue

            next_population = [list(population[i]) for i in order[:elite_count]]
            next_errors = [errors[i] for i in order[:elite_count]]

            boosting = mutation_rate > 0.0 and stagnant_gens >= STAGNATION_BOOST_AFTER
            boosted_rate = min(0.25, mutation_rate * 2.5) if boosting else mutation_rate

            while len(next_population) < pop_size:
                idx_a, idx_b = _select_parent_pair(errors, tournament_size, rng)
                parent_a = population[idx_a]
                parent_b = population[idx_b]

                if rng.random() < crossover_rate:
                    child_a = _two_point_crossover(parent_a, parent_b, rng)
                else:
                    child_a = list(parent_a)
                _mutate(child_a, mutation_rate, rng)
                process_offspring(child_a)

                if len(next_population) < pop_size:
                    if rng.random() < crossover_rate:
                        child_b = _two_point_crossover(parent_b, parent_a, rng)
                    else:
                        child_b = list(parent_b)
                    _mutate(child_b, boosted_rate, rng)
                    process_offspring(child_b)

            population, errors = next_population, next_errors
            record_history()

            cur_epoch_best = min(errors)
            if cur_epoch_best < epoch_best_error:
                epoch_best_error = cur_epoch_best
                stagnant_gens = 0
            else:
                stagnant_gens += 1
    except _StopSearch as stop:
        status = stop.status
        if config.record_history and len(history) < generations + 1:
            record_history()

    if best_genes is None or best_key is None:
        raise RuntimeError("GA terminated without evaluating any individual.")
    best_placement = genes_to_placement(puzzle, best_genes)
    if best_breakdown is None:
        best_breakdown = evaluate(puzzle, best_placement)
        if best_counts is not None and (
            best_breakdown.unlit,
            best_breakdown.conflicts,
            best_breakdown.deviation,
        ) != best_counts:
            raise RuntimeError(
                "Fast gene evaluator disagreed with puzzle_engine.evaluate()."
            )
    if status == SOLVED:
        message = (
            f"Solved in generation {generations} after {evaluations} evaluations."
        )
    elif status == TIMEOUT:
        message = (
            f"Time limit reached after {generations} generations and "
            f"{evaluations} evaluations; best weighted error {best_key[0]}."
        )
    else:
        message = (
            f"Reached max_generations ({generations}) without a solution; "
            f"best weighted error {best_key[0]}."
        )

    return SolverResult(
        algorithm="GA",
        puzzle=puzzle.name,
        seed=config.seed,
        status=status,
        placement=best_placement,
        unlit=best_breakdown.unlit,
        conflicts=best_breakdown.conflicts,
        deviation=best_breakdown.deviation,
        weighted_error=best_key[0],
        generations=generations,
        evaluations=evaluations,
        history=history,
        message=message,
    )
