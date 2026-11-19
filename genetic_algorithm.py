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

Planned contents (names only; see CONTRACTS.md C6 and C7):
    - solve_ga                (public entry point; calls run_ga with no hook)
    - run_ga                  (shared loop; optional repair_fn)
    - weighted_error          (ErrorBreakdown + weights -> single number, 0 = valid)
    - Internal helpers (names chosen by owner, not frozen): initial population,
      selection, crossover, mutation, elitism, time-limit check.
"""
