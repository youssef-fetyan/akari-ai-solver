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
