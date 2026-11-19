"""
benchmark.py
============
Purpose:
    Single shared "run, time, validate" code path used by BOTH the GUI and the
    batch runner. Holds the ALGORITHMS dictionary, run_one, the batch runner,
    CSV export and optional convergence plots.

Owner: Maya

Imports / dependencies:
    puzzle_engine, validator, solver_types, backtracking, genetic_algorithm,
    memetic_algorithm (plus standard library: csv, pathlib, time).
    matplotlib is OPTIONAL and must be imported lazily inside plot code only.

Used by: interface.py (ALGORITHMS, run_one), main.py (run_benchmark).

Planned contents (names only; see CONTRACTS.md C8):
    - ALGORITHMS              (dict: "Backtracking" / "GA" / "MA" -> solver function)
    - run_one                 (sets elapsed_seconds and validated)
    - run_benchmark           (recursive scan of puzzles/, repeatable seeds, CSV output)
    - plot_convergence        (optional, matplotlib)
    - CSV column list constant
"""
