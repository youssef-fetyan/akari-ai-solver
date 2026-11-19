"""
solver_types.py
===============
Purpose:
    Shared data types that cross solver boundaries: the flat solver
    configuration, the result record, and the status constants.

Owner: Maya (every member reviews; changes after the freeze need a PR)

Imports / dependencies:
    Standard library only. Imports NO other project file.

Used by: backtracking.py, genetic_algorithm.py, memetic_algorithm.py,
         benchmark.py, interface.py.

Planned contents (names only; see CONTRACTS.md C5):
    - SolverConfig
    - SolverResult
    - Status constants: SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND
"""
