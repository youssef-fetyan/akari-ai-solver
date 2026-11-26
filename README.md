# Akari Solver

A university project comparing three solvers for **Akari (Light Up)** puzzles:

- **Backtracking**: complete search with pruning and heuristic ordering. It is the only solver that can prove a puzzle unsolvable.
- **Genetic Algorithm (GA)**: evolves 0/1 gene vectors (one gene per eligible white cell) under a weighted error function.
- **Memetic Algorithm (MA)**: the same GA loop plus a Lamarckian repair step that uses Akari-specific rules.

The project includes a Tkinter GUI for solving and editing puzzles, and a batch benchmark runner that writes CSV results for the report.

> **Status: Core Layer + Maya's infrastructure complete.**
> - `puzzle_engine.py`, `validator.py`, and `tests/test_engine_validator.py` — implemented and passing (Fetyan).
> - `solver_types.py`, `benchmark.py`, `main.py`, and `tests/test_integration.py` — implemented and passing (Maya).
> - `backtracking.py`, `genetic_algorithm.py`, `memetic_algorithm.py`, `interface.py`, and their test sections — pending implementation by teammates.
>
> **Read [`CONTRACTS.md`](CONTRACTS.md) before writing any code.** It is the frozen reference for every shared name, input and output.

---

## Akari rules (summary)

The assignment text is authoritative; this is a working summary. The board is a grid of **white cells** and **black cells**, where some black cells carry a number `0` to `4`.

1. Bulbs may be placed **only on white cells** (within the board bounds).
2. A bulb lights its own cell and every white cell in its row and column, stopping at the first black cell or the board edge.
3. **Every white cell must be lit.**
4. **No bulb may light another bulb.** Two bulbs must not see each other along an unobstructed row or column.
5. A **numbered black cell** (`0`-`4`) must have **exactly that many bulbs** in its four orthogonal neighbours. A plain black cell (`#`) has no constraint.

---

## Team ownership

| Member  | Owns                                                                                                   |
|---------|--------------------------------------------------------------------------------------------------------|
| Maya    | `README.md`, `CONTRACTS.md`, `solver_types.py`, `benchmark.py`, `main.py`, `tests/test_integration.py` |
| Fetyan  | `puzzle_engine.py`, `validator.py`, `tests/test_engine_validator.py`                                   |
| Khudair | `backtracking.py`, Backtracking section of `tests/test_solvers.py`                                     |
| Moaz    | `genetic_algorithm.py`, GA section of `tests/test_solvers.py`                                          |
| Zein    | `memetic_algorithm.py`, MA section of `tests/test_solvers.py`                                          |
| Salah   | `interface.py`                                                                                         |

---

## Folder layout

```text
akari-project/
├── README.md
├── CONTRACTS.md             frozen shared contracts (C1-C10)
├── requirements.txt
├── .gitignore
├── main.py                  single entry point: GUI, or batch benchmark via a flag
├── puzzle_engine.py         Puzzle, parser, evaluate, gene <-> placement
├── validator.py             independent strict rule checker
├── solver_types.py          SolverConfig, SolverResult, status constants
├── backtracking.py          complete search
├── genetic_algorithm.py     GA loop with optional repair_fn hook
├── memetic_algorithm.py     repair rules + GA loop call
├── benchmark.py             ALGORITHMS, run_one, batch runner, CSV, plots
├── interface.py             Tkinter GUI
├── puzzles/
│   ├── 7x7/                 sample_easy.txt lives here
│   ├── 10x10/
│   ├── 14x14/
│   ├── edge_cases/          hand-made unsolvable / degenerate puzzles
│   └── custom/              puzzles saved from the GUI
├── results/                 CSVs and plots (git-ignored)
└── tests/
    ├── test_engine_validator.py
    ├── test_solvers.py
    └── test_integration.py
```

Dependency direction (no cycles): `solver_types`, `puzzle_engine` and `validator` import nothing from the project. Solvers import the engine and types. MA imports GA, and GA never imports MA. `benchmark` imports the solvers, `interface` imports `benchmark`, and `main` imports `interface` or `benchmark` lazily.

---

## Setup and run (placeholders, to be finalised before delivery)

Requires **Python 3.10+**.

```bash
# 1. Create and activate a virtual environment   (TBD: confirm commands per OS)
python -m venv .venv

# 2. Install dependencies                        (matplotlib is optional, pytest is for tests)
pip install -r requirements.txt

# 3. Launch the GUI                              (TBD once interface.py exists)
python main.py

# 4. Run a batch benchmark                       (flags are documented in CONTRACTS.md C10)
python main.py --benchmark

# 5. Run the tests                               (run from the project root)
python -m pytest
```

Note: use `python -m pytest` (not bare `pytest`) so the project root is on the import path.

---

## Puzzle file format

See `CONTRACTS.md` C2. A minimal example, `puzzles/7x7/sample_easy.txt`:

```text
name: sample_easy
difficulty: easy
expected: solvable

...1...
.#...0.
.......
1..#..1
.......
.0...#.
...1...
```

`.` is white, `#` is plain black, and `0`-`4` are numbered black cells.

---

## Usage Examples for Teammates

The core layer (`puzzle_engine.py` and `validator.py`) is ready. Here is how every other module should import and call it:

```python
# --- Loading a puzzle ---
from puzzle_engine import PuzzleFormatError, load_puzzle, parse_puzzle

puzzle = load_puzzle("puzzles/7x7/sample_easy.txt")     # from file
small_puzzle = parse_puzzle("...\n.#.\n...")            # from string

# --- Backtracking / Solvers ---
from puzzle_engine import (
    evaluate,
    genes_to_placement,
    illuminated_cells,
    placement_to_genes,
    visible_cells,
)

placement = {(0, 0), (2, 2)}                            # sample placement of white cells
vis = visible_cells(puzzle, (2, 3))                     # set of cells a bulb at (2, 3) lights (includes itself)
lit = illuminated_cells(puzzle, placement)              # set of all illuminated white cells
err = evaluate(puzzle, placement)                       # ErrorBreakdown: .unlit, .conflicts, .deviation, .total_error

# --- GA / MA gene conversion ---
genes = placement_to_genes(puzzle, placement)           # list[int] of 0/1 aligned with puzzle.eligible_cells
rebuilt = genes_to_placement(puzzle, genes)             # set of (row, col)

# --- Independent validation (benchmark / GUI) ---
from validator import validate_solution

report = validate_solution(puzzle, placement)           # ValidationReport: .valid (bool), .violations
```

> **Key points:**
> - `Puzzle` is immutable -- never attempt to mutate it.
> - `evaluate()` returns raw, unweighted counts. Apply weights in GA/MA only.
> - `validator.validate_solution()` reads only `raw_grid`, `rows`, and `cols` independently from the engine's precomputed structures -- use it as the ground-truth check.
> - `puzzle.eligible_cells` defines the fixed gene order for GA/MA.
> - `puzzle.forbidden_cells` are white cells adjacent to `0`-cells -- excluded from `eligible_cells`.

---

## Report / delivery checklist (placeholder)

- [ ] Each member's report section
- [ ] Final benchmark CSVs and plots
- [ ] Fresh-clone run test
- [ ] Oral-defence rehearsal (each member explains their own file)