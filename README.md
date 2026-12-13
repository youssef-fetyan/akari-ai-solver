# Akari Solver

A university project comparing three solvers for **Akari (Light Up)** puzzles:

- **Backtracking**: complete search with pruning and heuristic ordering. It is the only solver that can prove a puzzle unsolvable.
- **Genetic Algorithm (GA)**: evolves 0/1 gene vectors (one gene per eligible white cell) under a weighted error function.
- **Memetic Algorithm (MA)**: the same GA loop plus a Lamarckian repair step that uses Akari-specific rules.

The project includes a Tkinter GUI for solving and editing puzzles, and a batch benchmark runner that writes CSV results for the report.

> **Status: all modules implemented and tested** (`pytest`).
> - `puzzle_engine.py`, `validator.py`: core model and independent rule checker (Fetyan).
> - `solver_types.py`, `benchmark.py`, `main.py`: shared types, run/benchmark code path and entry point (Maya).
> - `backtracking.py`, `genetic_algorithm.py`, `memetic_algorithm.py`: the three solvers (Khudair, Moaz, Zein).
> - `puzzle_generator.py`, `interface.py`: headless puzzle generator/serialization and Tkinter GUI with difficulty levels, "Compare all" and a convergence chart (Salah).
>
> **Read [`CONTRACTS.md`](CONTRACTS.md) before changing any shared name, input or output.** It is the frozen reference for them.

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
├── pyproject.toml           pytest configuration (pythonpath and testpaths)
├── requirements.txt
├── .gitignore
├── .gitattributes
├── main.py                  single entry point: GUI, or batch benchmark via a flag
├── puzzle_engine.py         Puzzle, parser, evaluate, gene <-> placement
├── puzzle_generator.py      headless puzzle generation, editing and .txt serialization
├── validator.py             independent strict rule checker
├── solver_types.py          SolverConfig, SolverResult, status constants
├── backtracking.py          complete search
├── genetic_algorithm.py     GA loop with optional repair_fn hook
├── memetic_algorithm.py     repair rules + GA loop call
├── benchmark.py             ALGORITHMS, run_one, batch runner, CSV, plots
├── make_benchmark_puzzles.py  generates the fixed-seed puzzle set (puzzles/7x7, 10x10, 14x14)
├── summarize_results.py     summary tables from a benchmark CSV, GA vs MA convergence chart, separate GA/MA performance plots
├── run_experiments.py       one-factor-at-a-time parameter study for GA and MA
├── interface.py             Tkinter GUI (levels, Compare all, convergence chart)
├── docs/
│   └── diagrams/            architecture, use-case, sequence & algorithm flowcharts (PNG + draw.io source/)
├── puzzles/
│   ├── 7x7/                 sample_easy.txt + 10 generated puzzles
│   ├── 10x10/               10 generated puzzles
│   ├── 14x14/               10 generated puzzles
│   ├── hard/                7 verified hard 10x10 and 14x14 stress-test puzzles
│   ├── public/              5 authentic published Akari puzzles (7x7, 10x10, 14x14) + SOURCES.md
│   ├── edge_cases/          hand-made unsolvable / degenerate puzzles
│   └── custom/              puzzles saved from the GUI
├── results/                 CSVs and plots (git-ignored)
└── tests/
    ├── test_engine_validator.py
    ├── test_solvers.py
    ├── test_integration.py
    ├── test_interface.py
    ├── test_interface_compare.py
    ├── test_hard_puzzles.py
    ├── test_public_puzzles.py
    └── (further solver and regression tests)
```

Dependency direction (no cycles): `solver_types`, `puzzle_engine` and `validator` import nothing from the project. `puzzle_generator` imports only `puzzle_engine` (never `tkinter`), keeping CLI dataset generation headless. Solvers import the engine and types. MA imports GA, and GA never imports MA. `benchmark` imports the solvers, `interface` imports `benchmark` and `puzzle_generator`, and `main` imports `interface` or `benchmark` lazily.

---

## Setup and run

Requires **Python 3.10+**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
#    Windows:      .venv\Scripts\activate
#    Linux / macOS: source .venv/bin/activate

# 2. Install dependencies                        (matplotlib is optional, pytest is for tests)
pip install -r requirements.txt

# 3. Launch the GUI
python main.py

# 4. Run a batch benchmark                       (flags are documented in CONTRACTS.md C10)
python main.py --benchmark

# 5. Run the tests                               (run from the project root)
pytest
```

`pyproject.toml` configures `pythonpath = ["."]` and `testpaths = ["tests"]`, so plain `pytest` works directly from the project root.

---

## Benchmark and experiments

Run everything from the project root.

```bash
# Generate the benchmark puzzles (fixed seeds, same files every time)
python make_benchmark_puzzles.py

# Main benchmark: all puzzles, 3 algorithms, 3 runs, 10 s limit
python main.py --benchmark --runs 3 --record-history --time-limit 10

# Summary tables (results/summary.csv and results/summary.md)
python summarize_results.py

# One chart with the GA and MA convergence curves on the same puzzle
python summarize_results.py --overlay puzzles/14x14/gen_14x14_02.txt

# Publicly available benchmark puzzles (7x7, 10x10, 14x14; see puzzles/public/SOURCES.md)
python main.py --benchmark --puzzles puzzles/public --runs 3 --time-limit 10 --out results/public_puzzles.csv
python summarize_results.py --csv results/public_puzzles.csv --out-dir results/public

# Edge cases (unsolvable and degenerate puzzles), kept out of the main benchmark
python main.py --benchmark --puzzles puzzles/edge_cases --runs 1 --time-limit 2 --out results/edge_cases.csv
python summarize_results.py --csv results/edge_cases.csv --out-dir results/edge

# Separate GA and MA performance-across-generations figures (one panel per size):
# results/ga_performance_across_generations.png, results/ma_performance_across_generations.png
python summarize_results.py --performance

# Parameter study (OFAT) over the six Cover-Sheet factors, each for GA and MA:
# parents' selection, crossover approach, mutation approach, population size,
# local search (MA repair rate), survivors' selection + elitism
python run_experiments.py --runs 5 --time-limit 3

# GA/MA operator options (SolverConfig; defaults keep the original behaviour):
#   parent_selection tournament|roulette|rank, crossover_type two_point|single_point|uniform,
#   mutation_type bit_flip|swap, survivor_selection generational|mu_plus_lambda, elite_count >= 0
```

The generated puzzles (`puzzles/7x7`, `10x10`, `14x14`) are solvable by construction but may have more than one solution, unlike published Akari puzzles. The `puzzles/hard/` directory adds 7 verified solvable 10×10 and 14×14 puzzles that require real backtracking branching and multi-generation memetic search (included automatically in the main benchmark, or runnable on their own via `--puzzles puzzles/hard`). The `puzzles/public/` directory provides 5 authentic, unique-solution puzzles sourced from public Akari collections (`puzzle-light-up.com`, Wikipedia, and `janko.at/Raetsel/Akari`, documented with exact citations in `puzzles/public/SOURCES.md`; included in the default benchmark or runnable standalone via `--puzzles puzzles/public`). Success rates depend on the time limit, so always report the limit next to them.

---

## GUI

`python main.py` opens the window. Pick **Easy 7×7**, **Medium 10×10** or **Hard 14×14** to generate a random puzzle that always has a solution (difficulty here means size only), or open a puzzle file. **Run** solves with the selected algorithm; **Compare all** runs Backtracking, GA and MA on the same puzzle and seed, then shows a comparison table and a convergence chart. GA/MA parameters and weights are behind the "GA / MA settings and weights" toggle.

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

## Usage examples

The core layer (`puzzle_engine.py` and `validator.py`) is shared by every other module. Here is how to import and call it:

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

## Diagrams & Documentation

High-resolution system and algorithm diagrams are provided under `docs/diagrams/` (exported PNGs directly in `docs/diagrams/`, editable Draw.io files in `docs/diagrams/source/`):

- `01_system_architecture.png` — Layered system architecture & module dependencies
- `02_use_case.png` — Use case diagram (GUI User & CLI Researcher)
- `03_sequence_solve_validate.png` — End-to-end solve, independent validation & UI rendering sequence
- `04_flowchart_backtracking.png` — Backtracking solver (iterative DFS, propagation, MRV)
- `05_flowchart_ga.png` — Binary Genetic Algorithm (selection, crossover/mutation, stagnation escape)
- `06_flowchart_ma.png` — Memetic Algorithm (shared GA loop + Lamarckian local search repair)
