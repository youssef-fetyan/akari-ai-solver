"""
interface.py
============
Purpose:
    Tkinter GUI: board drawing, hardcoded controls (algorithm, time limit, seed,
    GA/MA fields, repair rate, three weights), puzzle open/edit/save, and a
    worker thread that runs a solver without freezing the window.

Owner: Salah

Imports / dependencies:
    benchmark (ALGORITHMS, run_one), puzzle_engine, solver_types
    (plus standard library: tkinter, threading).
    Must NEVER import a solver file directly.

Used by: main.py (launch_gui).

Planned contents (names only; see CONTRACTS.md C9):
    - launch_gui              (no-argument entry point called by main.py)
    - Main application window class
    - Board-drawing routines
    - Worker thread (daemon) + single shared result holder
    - UI-thread polling timer that redraws when a result appears
"""
