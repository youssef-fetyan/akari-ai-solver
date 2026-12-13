# Akari Solver: Shared Contracts (Freeze List)

**Version:** v2 + 3 approved adjustments. **Status:** FROZEN at Day 1.

This file is the frozen reference for shared types, function names, inputs, outputs, and short usage examples (no implementation logic).
**Any change after the freeze needs a PR reviewed by every affected owner.**

Changes from the approved v2 plan:

1. `puzzle_engine.py` gains `illuminated_cells` (C3). `visible_cells` is now explicitly documented as including the queried cell itself.
2. `main.py` is added as the single entry point (C10). Core modules comprise 9 source files, plus 3 experiment/dataset scripts (`make_benchmark_puzzles.py`, `summarize_results.py`, `run_experiments.py`) and the `tests/` suite.
3. `ALGORITHMS` and `run_one` stay in `benchmark.py` (C8). There is no `algorithms.py`.
4. Minor additions: `interface.py` exposes `launch_gui` (C9), and the puzzle grid is written with no spaces between characters (C2).

---

## File structure and owners

| File                             | Owner                                  | Contents                                                                                             | Imports                     | Used by                  |
|----------------------------------|----------------------------------------|------------------------------------------------------------------------------------------------------|-----------------------------|--------------------------|
| `puzzle_engine.py`               | Fetyan                                 | Immutable Puzzle, parser, precomputed segments/neighbours/eligible cells, evaluate, gene <-> placement | nothing                     | everyone                 |
| `validator.py`                   | Fetyan                                 | Strict pass/fail check that reads only the raw grid, not the precomputed structures                  | nothing                     | benchmark, GUI, tests    |
| `solver_types.py`                | Maya (all review)                      | SolverConfig, SolverResult, status constants                                                         | nothing                     | solvers, benchmark, GUI  |
| `backtracking.py`                | Khudair                                | Search, pruning, heuristic ordering, time/node limits                                                | engine, types               | benchmark                |
| `genetic_algorithm.py`           | Moaz                                   | Fitness weighting, operators, evolution loop with optional `repair_fn` hook                          | engine, types               | memetic, benchmark       |
| `memetic_algorithm.py`           | Zein                                   | Repair rules and Lamarckian write-back; calls the GA loop with its `repair_fn`                       | engine, types, GA           | benchmark                |
| `benchmark.py`                   | Maya                                   | `ALGORITHMS`, `run_one`, batch runner, CSV export, optional plots                                    | engine, validator, solvers  | GUI, `main.py`           |
| `interface.py`                   | Salah                                  | Tkinter window, board drawing, hardcoded controls, worker thread                                     | benchmark, engine           | `main.py`                |
| `main.py`                        | Maya                                   | Single entry point: GUI by default, batch benchmark via a flag                                       | interface, benchmark (lazy) | end users                |
| `tests/test_engine_validator.py` | Fetyan                                 | Engine + validator tests                                                                             |                             |                          |
| `tests/test_solvers.py`          | Khudair, Moaz, Zein (one section each) | Solver tests                                                                                         |                             |                          |
| `tests/test_integration.py`      | Maya                                   | End-to-end tests through `run_one` and the batch runner                                              |                             |                          |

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
- A **placement** is a `set[tuple[int, int]]` of `(row, col)` bulb coordinates. It is the only form of solution that crosses file boundaries.
- A **gene vector** is a `list[int]` of integer `0`/`1` values, one per eligible cell, in `puzzle.eligible_cells` order.
- Python version is frozen team-wide: **3.10+**. The only third-party library is `matplotlib`, and it is optional (plots only). `pytest` is for development.

## C2. Puzzle file format (`.txt`)

- Optional header lines come first as `key: value`: `name`, `difficulty`, `expected` (`solvable` / `unsolvable` / `unknown`). A blank line follows, then the grid.
- Grid characters: `.` white, `#` plain black, `0`-`4` numbered black.
- Grid rows are written **with no spaces between characters**, one row per line, all rows the same length.
- Headers use `key: value` rather than `#` because `#` is a grid character.
- Missing or empty header values default to `"unknown"` (except `load_puzzle`, which falls back to the file stem for `name`). Unknown header keys, blank lines inside the grid, ragged rows, empty grids, and invalid characters raise `PuzzleFormatError`.
- The parser tolerates Windows `\r\n` line endings, trailing blank lines, a missing blank line between headers and grid, and accidental spaces/tabs inside grid rows.
- The GUI saves custom puzzles in this same canonical format.

Example (`puzzles/7x7/sample_easy.txt`):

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

## C3. `puzzle_engine.py` (Fetyan)

### Data types

#### `Puzzle` (frozen dataclass, read-only, never mutated by anyone)

Public fields:

- `rows: int`, `cols: int`
- `name: str`, `difficulty: str`, `expected: str`
- `raw_grid: tuple[str, ...]`
- `white_cells: tuple[tuple[int, int], ...]` (row-major order)
- `numbered_cells: tuple[NumberedCell, ...]` (row-major order)
- `h_segments: tuple[tuple[tuple[int, int], ...], ...]` (maximal horizontal runs of white cells)
- `v_segments: tuple[tuple[tuple[int, int], ...], ...]` (maximal vertical runs of white cells)
- `forbidden_cells: frozenset[tuple[int, int]]` (white neighbours of any `0` cell)
- `eligible_cells: tuple[tuple[int, int], ...]` (`white_cells` minus `forbidden_cells`, in fixed row-major gene order)

*(Per-cell segment lookup structures are internal. Callers should use `visible_cells(puzzle, cell)`, `puzzle.h_segments`, and `puzzle.v_segments`.)*

#### `NumberedCell` (`NamedTuple`)

- `row: int`
- `col: int`
- `number: int` (`0` to `4`)
- `adjacent_whites: tuple[tuple[int, int], ...]`

#### `ErrorBreakdown` (frozen dataclass)

- `unlit: int`
- `conflicts: int`
- `deviation: int`
- `total_error: int` (read-only property: `unlit + conflicts + deviation`)
- `unlit_cells: tuple[tuple[int, int], ...]` (row-major order)
- `conflict_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...]` (deterministic sorted order, each pair `(a, b)` with `a < b`)
- `violated_numbered: tuple[tuple[int, int, int, int], ...]` (`(row, col, required, actual)` in row-major order)

#### Exceptions

- `PuzzleFormatError(Exception)`: raised on malformed puzzle text/files.

### Functions

| Name                 | Signature / Input                                       | Output & Error Behaviour                                                                                                                                             |
|----------------------|---------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `load_puzzle`        | `(filepath: str \| Path)`                               | `Puzzle`, or raises `PuzzleFormatError` / `FileNotFoundError`                                                                                                        |
| `parse_puzzle`       | `(text: str)`                                           | `Puzzle`, or raises `PuzzleFormatError`                                                                                                                              |
| `visible_cells`      | `(puzzle: Puzzle, cell: tuple[int, int])`               | `set[tuple[int, int]]`: every white cell a bulb at `cell` would light, **including `cell` itself**. Raises `ValueError` if `cell` is out of bounds or not white.      |
| `illuminated_cells`  | `(puzzle: Puzzle, placement: set[tuple[int, int]])`     | `set[tuple[int, int]]`: every white cell lit by at least one bulb in `placement`, including the bulb cells themselves. Raises `ValueError` on invalid coordinates.    |
| `evaluate`           | `(puzzle: Puzzle, placement: set[tuple[int, int]])`     | `ErrorBreakdown`: raw unweighted counts plus deterministic detail tuples. Raises `ValueError` if any coordinate is out of bounds or not a white cell.                |
| `genes_to_placement` | `(puzzle: Puzzle, genes: list[int] \| tuple[int, ...])` | `set[tuple[int, int]]`. Raises `ValueError` if `len(genes) != len(puzzle.eligible_cells)` or if any gene is not integer `0` or `1`.                                  |
| `placement_to_genes` | `(puzzle: Puzzle, placement: set[tuple[int, int]])`     | `list[int]` aligned with `puzzle.eligible_cells`. Raises `ValueError` on out-of-bounds or non-white coordinates; bulbs on `forbidden_cells` map to `0`.               |

### Notes on the functions

- `visible_cells(puzzle, cell)`: `cell` must be a white cell. The result **always contains `cell` itself**. This is deliberate: MA can call it on an unlit cell to get the full set of **possible illuminators** of that cell (a bulb on any returned cell would light it).
- `illuminated_cells(puzzle, placement)`: consistency rule for tests: `set(puzzle.white_cells) - illuminated_cells(puzzle, placement) == set(evaluate(puzzle, placement).unlit_cells)`.
- `evaluate` returns **raw, unweighted counts**. Weights are applied only in the GA/MA code.

### Definitions

- **U** (unlit) = white cells with no bulb in their row or column segment.
- **C** (conflicts) = sum over segments of `C(k, 2)`, where `k` is the number of bulbs in that segment.
- **D** (deviation) = sum over numbered cells of `|actual adjacent bulbs - required number|`.

## C4. `validator.py` (Fetyan)

### Data types

#### `Violation` (`NamedTuple`)

- `type: str` -- one of:
  - `"bulb_out_of_bounds"` (`cells = ((r, c),)`)
  - `"bulb_on_non_white"` (`cells = ((r, c),)`)
  - `"bulb_conflict"` (`cells = ((r1, c1), (r2, c2))` with `(r1, c1) < (r2, c2)`)
  - `"numbered_cell_wrong"` (`cells = ((r, c),)`)
  - `"unlit_cell"` (`cells = ((r, c),)`)
- `cells: tuple[tuple[int, int], ...]`

#### `ValidationReport` (frozen dataclass)

- `valid: bool` (`True` iff `len(violations) == 0`)
- `violations: tuple[Violation, ...]` (deterministic order)

### Functions

| Name                | Signature / Input                                | Output             |
|---------------------|--------------------------------------------------|--------------------|
| `validate_solution` | `(puzzle: Any, placement: set[tuple[int, int]])` | `ValidationReport` |

- Reads **only `puzzle.raw_grid`, `puzzle.rows`, and `puzzle.cols`**, never the precomputed segments, and imports nothing from `puzzle_engine.py`, so it can catch engine bugs.
- A placement is valid only if it satisfies **all five Akari rules** (summarised in `README.md`).
- Does not raise `ValueError` on out-of-bounds or non-white bulbs; instead records `"bulb_out_of_bounds"` / `"bulb_on_non_white"` violations and excludes those invalid bulbs from conflict, numbered-cell, and illumination checks.

## C5. `solver_types.py` (Maya)

### `SolverConfig` (one flat object; every solver reads only its own fields)

- **Common:** `time_limit` (seconds, **mandatory**), `seed`, `record_history`
- **GA/MA:** `population_size`, `crossover_rate`, `mutation_rate`, `max_generations`, `weights` (default `(1, 1, 1)`), plus the optional operator fields below (additive; each default reproduces the original behaviour and PRNG stream exactly, so all existing callers are unaffected). Unknown names or a negative `elite_count` raise `ValueError`:
  - `parent_selection`: `tournament` (default, 3-way) / `roulette` (weight `1 / (1 + weighted_error)`) / `rank` (linear rank)
  - `crossover_type`: `two_point` (default) / `single_point` / `uniform`
  - `mutation_type`: `bit_flip` (default) / `swap` (swaps a random 1 gene with a random 0 gene, preserving the bulb count)
  - `survivor_selection`: `generational` (default, elitism) / `mu_plus_lambda` (best `population_size` of parents + offspring)
  - `elite_count`: default `1`; clamped by the GA to `0 <= elite_count < population_size`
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

| Name                 | Input          | Output         |
|----------------------|----------------|----------------|
| `solve_backtracking` | puzzle, config | `SolverResult` |
| `solve_ga`           | puzzle, config | `SolverResult` |
| `solve_ma`           | puzzle, config | `SolverResult` |

Rules every solver follows:

- **Check the time limit itself** at regular intervals, since Python can't kill a running computation. This is why there is no cancel button.
- **Create its own random generator** from `config.seed`, never the global one.
- **Count evaluations** (calls to `evaluate`) so GA and MA can be compared on equal effort as well as equal time.

## C7. GA <-> MA hook (`genetic_algorithm.py`)

| Name                         | Input                                 | Output                                              |
|------------------------------|---------------------------------------|-----------------------------------------------------|
| `run_ga`                     | puzzle, config, optional `repair_fn`  | `SolverResult` (`solve_ga` calls this with no hook) |
| `weighted_error`             | `ErrorBreakdown`, weights             | single number (0 = valid)                           |
| `repair_fn` (supplied by MA) | puzzle, gene vector, random generator | repaired gene vector                                |

- The loop applies `repair_fn` to each new offspring with probability `repair_rate`. The repaired vector **replaces the individual** (Lamarckian) and is then re-evaluated.
- MA's static rules (4-block, 0-block, single-illuminator cell, conflict resolution, numbered-cell repair) live **only** in `memetic_algorithm.py`. GA's encoding, operators, selection and fitness are reused unchanged.

## C8. `benchmark.py` (Maya)

| Name               | Input                                                                           | Output                                                                                                                              |
|--------------------|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `ALGORITHMS`       | (dictionary)                                                                    | name (`"Backtracking"`, `"GA"`, `"MA"`) -> solver function                                                                          |
| `run_one`          | puzzle, algorithm name, config                                                  | `SolverResult` with `elapsed_seconds`, `validated` (from `validator.py`, **never from the solver's own claim**), and `weighted_error` (computed for GA/MA; `None` for Backtracking) |
| `run_benchmark`    | puzzles folder, algorithm names, config, number of runs, optional base seed, output path | CSV file                                                                                                                            |
| `plot_convergence` | `results: Iterable[SolverResult]`, optional `output_folder: str \| Path \| None` | list of matplotlib figures (optional; saves `.png` files if `output_folder` is provided)                                            |

- The runner scans `puzzles/` **recursively** for `.txt` files (logging a warning if none are found). Run `i` uses `seed = effective_base_seed + i`, where `effective_base_seed` comes from `base_seed` if given, otherwise `config.seed` if set, otherwise `0`.
- Unexpected runtime exceptions in a running solver inside `run_benchmark` are logged and recorded as a `"SOLVER_ERROR"` CSV row (preserving measured `elapsed seconds`) so the batch continues.
- Maya delivers `run_one` with stub entries in `ALGORITHMS` by **Day 3**, so Salah is not blocked.

**CSV columns (in this order):**
`puzzle, size, difficulty, expected status, algorithm, seed, status, validated, elapsed seconds, bulbs, weighted error, unlit, conflicts, deviation, generations, evaluations, nodes, backtracks`

## C9. GUI contract (`interface.py`, Salah)

- **Entry point:** `launch_gui()` takes no arguments and is what `main.py` calls.
- **Controls:** algorithm dropdown, time limit, seed, GA/MA fields, repair rate, and the three weights, plus difficulty level generators (`Easy 7x7`, `Medium 10x10`, `Hard 14x14`), `Blank grid...`, and `Compare all` (comparison table + Canvas convergence chart).
- **Puzzle input:** open a file, or click cells to cycle through the cell types and save as `.txt`.
- **Threading:** clicking Run starts one `threading.Thread` (**daemon**, so closing the window never hangs) that calls `run_one` and stores the result in **one shared holder**. Only the UI thread touches widgets: it polls the holder with a short repeating timer and redraws when a result appears.
- **The GUI never imports a solver file directly.** It uses `ALGORITHMS` and `run_one`.
- **Display:** bulbs, lit cells (from `illuminated_cells`), and violations (from `evaluate`), plus status, time, counters, and the error breakdown.

## C10. `main.py` (Maya)

| Name   | Input                  | Output    |
|--------|------------------------|-----------|
| `main` | command-line arguments | exit code |

- `python main.py` launches the GUI (imports `interface` lazily, then calls `launch_gui`).
- `python main.py --benchmark` runs the batch runner (imports `benchmark` lazily, then calls `run_benchmark`, excluding `edge_cases` and `custom` when `--puzzles` is omitted).
- Benchmark flags: `--puzzles`, `--exclude`, `--algorithms`, `--runs`, `--seed`, `--time-limit`, `--out`, `--record-history`, `--population-size`, `--crossover-rate`, `--mutation-rate`, `--max-generations`, `--repair-rate`, `--max-nodes`, `--weights`.
- Lazy imports keep benchmarks usable on a machine without Tkinter.

---

## Usage Examples for Teammates

```python
from puzzle_engine import (
    evaluate,
    genes_to_placement,
    illuminated_cells,
    load_puzzle,
    placement_to_genes,
    visible_cells,
)
from validator import validate_solution

puzzle = load_puzzle("puzzles/7x7/sample_easy.txt")
placement = {(0, 0), (2, 2)}

vis = visible_cells(puzzle, (2, 3))                # set of (row, col), includes (2, 3)
lit = illuminated_cells(puzzle, placement)         # set of lit (row, col)
err = evaluate(puzzle, placement)                  # ErrorBreakdown
report = validate_solution(puzzle, placement)      # ValidationReport
genes = placement_to_genes(puzzle, placement)      # list[int] of 0/1
rebuilt = genes_to_placement(puzzle, genes)        # set of (row, col)
```

---

## Appendix: known solution for `sample_easy.txt` (for tests)

Placement (row, col), 10 bulbs, zero unlit, zero conflicts, zero deviation:

```text
(0,0) (0,6) (1,3) (2,2) (3,1) (3,5) (4,4) (5,3) (6,0) (6,6)
```