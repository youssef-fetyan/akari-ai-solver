"""
backtracking.py
===============
Purpose:
    Complete (exact) search: constraint-based pruning, heuristic cell/value
    ordering, time limit and optional node limit. The only solver allowed to
    return PROVEN_UNSOLVABLE.

Owner: Khudair

Imports / dependencies:
    puzzle_engine, solver_types (plus standard library).

Used by: benchmark.py (via the ALGORITHMS dictionary).

Planned contents (names only; see CONTRACTS.md C6):
    - solve_backtracking                       (public entry point)
    - Internal helpers (names chosen by owner, not frozen): search routine,
      pruning checks, ordering heuristic, time/node-limit checks.
"""
