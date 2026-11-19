# Akari Solver: Shared Contracts (Freeze List)

**Version:** v2 + 3 approved adjustments. **Status:** FROZEN at Day 1.

This file lists names and input/output only. No code and no pseudocode.
**Any change after the freeze needs a PR reviewed by every affected owner.**

Changes from the approved v2 plan:

1. `puzzle_engine.py` gains `illuminated_cells` (C3). `visible_cells` is now explicitly documented as including the queried cell itself.
2. `main.py` is added as the single entry point (C10). The project now has 12 Python files in total (9 source files plus 3 test files).
3. `ALGORITHMS` and `run_one` stay in `benchmark.py` (C8). There is no `algorithms.py`.
4. Minor additions: `interface.py` exposes `launch_gui` (C9), and the puzzle grid is written with no spaces between characters (C2).

---

## File structure and owners

| File                           | Owner                              | Contents                                                                                           | Imports                           | Used by                          |
|--------------------------------|------------------------------------|----------------------------------------------------------------------------------------------------|-----------------------------------|----------------------------------|
| `puzzle_engine.py`             | Fetyan                             | Immutable Puzzle, parser, precomputed segments/neighbours/eligible cells, evaluate, gene <-> placement | nothing                           | everyone                         |
| `validator.py`                 | Fetyan                             | Strict pass/fail check that reads only the raw grid, not the precomputed structures                | nothing                           | benchmark, GUI, tests            |
| `solver_types.py`              | Maya (all review)                  | SolverConfig, SolverResult, status constants                                                       | nothing                           | solvers, benchmark, GUI          |
| `backtracking.py`              | Khudair                            | Search, pruning, heuristic ordering, time/node limits                                              | engine, types                     | benchmark                        |
| `genetic_algorithm.py`         | Moaz                               | Fitness weighting, operators, evolution loop with optional `repair_fn` hook                        | engine, types                     | memetic, benchmark               |
| `memetic_algorithm.py`         | Zein                               | Repair rules and Lamarckian write-back; calls the GA loop with its `repair_fn`                     | engine, types, GA                 | benchmark                        |
| `benchmark.py`                 | Maya                               | `ALGORITHMS`, `run_one`, batch runner, CSV export, optional plots                                  | engine, validator, solvers        | GUI, `main.py`                   |
| `interface.py`                 | Salah                              | Tkinter window, board drawing, hardcoded controls, worker thread                                   | benchmark, engine                 | `main.py`                        |
| `main.py`                      | Maya                               | Single entry point: GUI by default, batch benchmark via a flag                                     | interface, benchmark (lazy)       | end users                        |
| `tests/test_engine_validator.py` | Fetyan                           | Engine + validator tests                                                                           |                                   |                                  |
| `tests/test_solvers.py`        | Khudair, Moaz, Zein (one section each) | Solver tests                                                                                   |                                   |                                  |
| `tests/test_integration.py`    | Maya                               | End-to-end tests through `run_one` and the batch runner                                            |                                   |                                  |

**Dependency direction (no cycles):**

- `solver_types`, `puzzle_engine` and `validator` import nothing from the project.
- Solvers import the engine and types.
- MA imports GA, and **GA never imports MA**.
- `benchmark` imports the solvers.
- `interface` imports `benchmark`.
- `main` imports `interface` and `benchmark` lazily, inside the branch that needs them.

---

## C1. Conventions

- Coordinates are **(row, col)**, zero-indexed, **row 0 at the top**.
- A **placement** is a set of `(row, col)` bulb coordinates. It is the only form of solution that crosses file boundaries.
- A **gene vector** is a list of 0/1 values, one per eligible cell, in the Puzzle's fixed order.
- Python version is frozen team-wide: **3.10+**. The only third-party library is `matplotlib`, and it is optional (plots only). `pytest` is for development.

## C2. Puzzle file format (`.txt`)

- Optional header lines come first as `key: value`: `name`, `difficulty`, `expected` (`solvable` / `unsolvable` / `unknown`). A blank line follows, then the grid.
- Grid characters: `.` white, `#` plain black, `0`-`4` numbered black.
- Grid rows are written **with no spaces between characters**, one row per line, all rows the same length.
- Headers use `key: value` rather than `#` because `#` is a grid character.
- The loader defaults missing headers to `unknown`. The benchmark reads size from the grid and difficulty/expected status from the headers, so no manifest is needed.
- The GUI saves custom puzzles in this same format.

Example (`puzzles/7x7/sample_easy.txt`):

```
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

## C3. `puzzle_engine.py` (Fetyan)

### `Puzzle` (read-only, never mutated by anyone)

Exposes:

- `rows`, `cols`, `name`, `difficulty`, `expected` status
- raw grid
- white cells
- numbered cells (position, number, adjacent white cells)
- horizontal/vertical segments
- segments per white cell
- forbidden cells (white neighbours of a `0` cell)
- eligible cells, in gene order

### Functions

| Name                  | Input                  | Output                                                                                                                                   |
|-----------------------|------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `load_puzzle`         | file path              | `Puzzle`, or raises `PuzzleFormatError`                                                                                                  |
| `parse_puzzle`        | text                   | `Puzzle`, or raises `PuzzleFormatError`                                                                                                  |
| `visible_cells`       | puzzle, cell           | **set of (row, col)**: every white cell a bulb at `cell` would light, **including `cell` itself**                                        |
| `illuminated_cells`   | puzzle, placement      | **set of (row, col)**: every white cell lit by at least one bulb in the placement, including the bulb cells themselves (used by the GUI) |
| `evaluate`            | puzzle, placement      | `ErrorBreakdown`: raw unlit, conflicts, deviation counts, plus the lists of unlit cells, conflicting pairs, and violated numbered cells  |
| `genes_to_placement`  | puzzle, gene vector    | placement                                                                                                                                |
| `placement_to_genes`  | puzzle, placement      | gene vector                                                                                                                              |

### Notes on the new / clarified functions

- `visible_cells(puzzle, cell)`: `cell` must be a white cell. The result **always contains `cell` itself**. This is deliberate: MA can call it on an unlit cell to get the full set of **possible illuminators** of that cell (a bulb on any returned cell would light it).
- `illuminated_cells(puzzle, placement)`: consistency rule for tests: `white cells - illuminated_cells(...)` must equal the unlit-cell list returned by `evaluate`.
- `evaluate` returns **raw, unweighted counts**. Weights are applied only in the GA/MA code.

### Definitions

- **U** (unlit) = white cells with no bulb in their row or column segment.
- **C** (conflicts) = sum over segments of `C(k, 2)`, where `k` is the number of bulbs in that segment.
- **D** (deviation) = sum over numbered cells of `|actual adjacent bulbs - required number|`.

## C4. `validator.py` (Fetyan)

| Name                | Input              | Output                                                           |
|---------------------|--------------------|------------------------------------------------------------------|
| `validate_solution` | puzzle, placement  | `ValidationReport`: valid flag + list of violations (type, cells) |

- Reads **only the raw grid and dimensions** from the Puzzle, never the precomputed segments, so it can catch engine bugs.
- A placement is valid only if it satisfies **all five rules from the assignment**.

## C5. `solver_types.py` (Maya)

### `SolverConfig` (one flat object; every solver reads only its own fields)

- **Common:** `time_limit` (seconds, **mandatory**), `seed`, `record_history`
- **GA/MA:** `population_size`, `crossover_rate`, `mutation_rate`, `max_generations`, `weights` (default `(1, 1, 1)`), plus any extra GA fields Moaz needs (e.g. tournament size, elite count), added via PR
- **MA only:** `repair_rate`
- **Backtracking only:** `max_nodes` (optional)

### `SolverResult`

- **Identity:** algorithm name, puzzle name, seed
- **Outcome:** status, best placement found (may be empty), its unlit/conflicts/deviation, weighted error (GA/MA only; otherwise none)
- **Cost:** `elapsed_seconds` and `validated` (both filled by `run_one`), counters for nodes, backtracks, generations, evaluations
- **History:** per-generation best-error list (only if requested)
- **message:** short human-readable note

### Status values

| Status              | Meaning                                                                                                                                  |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `SOLVED`            | A valid placement was found.                                                                                                             |
| `PROVEN_UNSOLVABLE` | Complete search finished with no solution. **Only Backtracking may return this.**                                                        |
| `TIMEOUT`           | The time limit ran out.                                                                                                                  |
| `NOT_FOUND`         | The solver ended without hitting the time limit and without a solution (GA/MA reached `max_generations`; Backtracking reached `max_nodes`). |

## C6. Solver entry points (one function each)

| Name                 | Input             | Output         |
|----------------------|-------------------|----------------|
| `solve_backtracking` | puzzle, config    | `SolverResult` |
| `solve_ga`           | puzzle, config    | `SolverResult` |
| `solve_ma`           | puzzle, config    | `SolverResult` |

Rules every solver follows:

- **Check the time limit itself** at regular intervals, since Python can't kill a running computation. This is why there is no cancel button.
- **Create its own random generator** from `config.seed`, never the global one.
- **Count evaluations** (calls to `evaluate`) so GA and MA can be compared on equal effort as well as equal time.

## C7. GA <-> MA hook (`genetic_algorithm.py`)

| Name                      | Input                                      | Output                                                  |
|---------------------------|--------------------------------------------|---------------------------------------------------------|
| `run_ga`                  | puzzle, config, optional `repair_fn`       | `SolverResult` (`solve_ga` calls this with no hook)     |
| `weighted_error`          | `ErrorBreakdown`, weights                  | single number (0 = valid)                               |
| `repair_fn` (supplied by MA) | puzzle, gene vector, random generator   | repaired gene vector                                    |

- The loop applies `repair_fn` to each new offspring with probability `repair_rate`. The repaired vector **replaces the individual** (Lamarckian) and is then re-evaluated.
- MA's static rules (4-block, 0-block, single-illuminator cell, conflict resolution, numbered-cell repair) live **only** in `memetic_algorithm.py`. GA's encoding, operators, selection and fitness are reused unchanged.

## C8. `benchmark.py` (Maya)

| Name              | Input                                                                            | Output                                                                                                                              |
|-------------------|----------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `ALGORITHMS`      | (dictionary)                                                                     | name (`"Backtracking"`, `"GA"`, `"MA"`) -> solver function                                                                           |
| `run_one`         | puzzle, algorithm name, config                                                   | `SolverResult` with `elapsed_seconds` and `validated` set (`validated` comes from `validator.py`, **never from the solver's own claim**) |
| `run_benchmark`   | puzzles folder, algorithm names, config, number of runs, base seed, output path  | CSV file                                                                                                                            |
| `plot_convergence`| results/histories                                                                | matplotlib figures (optional)                                                                                                       |

- The runner scans `puzzles/` **recursively** for `.txt` files. Run `i` uses `seed = base seed + i`, so batches are repeatable.
- Maya delivers `run_one` with stub entries in `ALGORITHMS` by **Day 3**, so Salah is not blocked.

**CSV columns (in this order):**
`puzzle, size, difficulty, expected status, algorithm, seed, status, validated, elapsed seconds, bulbs, weighted error, unlit, conflicts, deviation, generations, evaluations, nodes, backtracks`

## C9. GUI contract (`interface.py`, Salah)

- **Entry point:** `launch_gui()` takes no arguments and is what `main.py` calls.
- **Hardcoded inputs:** algorithm dropdown, time limit, seed, GA/MA fields, repair rate, and the three weights.
- **Puzzle input:** open a file, or click cells to cycle through the cell types and save as `.txt`.
- **Threading:** clicking Run starts one `threading.Thread` (**daemon**, so closing the window never hangs) that calls `run_one` and stores the result in **one shared holder**. Only the UI thread touches widgets: it polls the holder with a short repeating timer and redraws when a result appears.
- **The GUI never imports a solver file directly.** It uses `ALGORITHMS` and `run_one`.
- **Display:** bulbs, lit cells (from `illuminated_cells`), and violations (from `evaluate`), plus status, time, counters, and the error breakdown.

## C10. `main.py` (Maya)

| Name   | Input                    | Output    |
|--------|--------------------------|-----------|
| `main` | command-line arguments   | exit code |

- `python main.py` launches the GUI (imports `interface` lazily, then calls `launch_gui`).
- `python main.py --benchmark` runs the batch runner (imports `benchmark` lazily, then calls `run_benchmark`).
- Proposed flags for benchmark mode (Maya may refine before Day 3): `--puzzles`, `--algorithms`, `--runs`, `--seed`, `--time-limit`, `--out`.
- Lazy imports keep benchmarks usable on a machine without Tkinter.

---

## Usage Examples for Teammates

```python
from puzzle_engine import load_puzzle, evaluate, visible_cells, illuminated_cells
from puzzle_engine import genes_to_placement, placement_to_genes
from validator import validate_solution

puzzle    = load_puzzle("puzzles/7x7/sample_easy.txt")
err       = evaluate(puzzle, placement)             # ErrorBreakdown
report    = validate_solution(puzzle, placement)     # ValidationReport
genes     = placement_to_genes(puzzle, placement)
placement = genes_to_placement(puzzle, genes)
```

---

## Appendix: known solution for `sample_easy.txt` (for tests)

Placement (row, col), 10 bulbs, zero unlit, zero conflicts, zero deviation:

```
(0,0) (0,6) (1,3) (2,2) (3,1) (3,5) (4,4) (5,3) (6,0) (6,6)
```
