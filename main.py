"""
main.py
=======
Purpose:
    Single clean entry point at the project root.
        python main.py                 -> launch the GUI
        python main.py --benchmark ... -> run batch experiments (flags in CONTRACTS.md C10)

Owner: Maya

Imports / dependencies:
    Standard library (argparse, sys) at module level.
    interface and benchmark are imported LAZILY inside the chosen branch, so
    benchmarks can run on a machine without Tkinter and the GUI never pulls in
    batch code it does not need.

Used by: end users, README instructions.

Planned contents (names only):
    - main                    (parses flags, dispatches, returns exit code)
"""
