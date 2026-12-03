# Project Audit: Akari Solver (`akari-project`)

> **Audit Scope**: Full read-only architectural and code-quality audit of `akari-project` (12 root Python modules totaling 4,811 LOC; 9 test modules totaling 4,449 LOC; 38 puzzle text fixtures; local experiment artifacts in `results/`).
> **Repository State at Audit**: Branch `main` (`HEAD` at `ae245c7`), with 8 uncommitted modified files (`CONTRACTS.md`, `README.md`, `benchmark.py`, `interface.py`, `main.py`, `run_experiments.py`, `tests/test_integration.py`, `tests/test_interface_compare.py`).

---

## 1. Project Overview & Tech Stack

### Purpose
`akari-project` is a university AI coursework project that implements, validates, visualizes, and benchmarks three distinct solvers for the NP-complete **Akari (Light Up)** logic puzzle:

1. **Backtracking (`backtracking.py`)**: Exact, deterministic complete search with reversible forced-move propagation, constraint pruning, and MRV/coverage heuristics. The only algorithm capable of returning `PROVEN_UNSOLVABLE`.
2. **Genetic Algorithm (`genetic_algorithm.py`)**: Metaheuristic generational GA operating on binary `0/1` gene vectors (one gene per eligible white cell) using tournament selection, two-point crossover, bit-flip mutation, elitism, and a weighted penalty error function.
3. **Memetic Algorithm (`memetic_algorithm.py`)**: Hybrid evolutionary algorithm reusing the GA loop via an injected Lamarckian `repair_fn` hook that applies Akari-specific forced rules and greedy local search repairs.

The workspace also provides an interactive Tkinter desktop GUI (with puzzle generation, cell editing, single-solver execution, and a side-by-side "Compare all" view with a Canvas convergence chart), a batch CLI benchmark runner exporting CSVs, and auxiliary scripts for puzzle generation, result summarization, and one-factor-at-a-time (OFAT) hyperparameter experiments.

### Language, Runtime & Dependencies
- **Target Python**: Python **3.10+** (frozen in `CONTRACTS.md` C1 and `requirements.txt`).
- **Audited Environment**: Python **3.14.2** on Windows (`tkinter` Tcl/Tk **8.6**).
- **Runtime Dependencies**: Python standard library only (`dataclasses`, `enum`, `typing`, `collections.abc`, `pathlib`, `argparse`, `csv`, `logging`, `importlib`, `random`, `time`, `math`, `statistics`, `threading`, `tkinter` / `ttk`).
- **Optional Dependency** (`requirements.txt`): `matplotlib>=3.7` (installed: `3.10.8`) — imported lazily only for convergence PNG generation (`benchmark._save_history_plot`, `benchmark.plot_convergence`, `summarize_results.plot_overlay`).
- **Development Dependency** (`requirements.txt`): `pytest>=7.0` (installed: `9.1.1`).
- **Storage / Persistence**: Flat-file only — `.txt` puzzle definitions in `puzzles/` and `.csv` / `.md` / `.png` outputs in `results/`. No database, web server, or network I/O.

### How It Is Currently Run
All commands assume the repository root as CWD:

| Workflow | Command |
|---|---|
| Launch Tkinter GUI | `python main.py` |
| Batch benchmark (all 7×7, 10×10, 14×14 puzzles) | `python main.py --benchmark --runs 3 --record-history --time-limit 10` |
| Edge-case benchmark | `python main.py --benchmark --puzzles puzzles/edge_cases --runs 1 --time-limit 2 --out results/edge_cases.csv` |
| Generate fixed-seed puzzle dataset | `python make_benchmark_puzzles.py [--count 10] [--seed 20260] [--force]` |
| Summarize benchmark CSV to tables | `python summarize_results.py [--csv results/benchmark_results.csv] [--out-dir results]` |
| Plot GA vs MA overlay chart on one puzzle | `python summarize_results.py --overlay puzzles/14x14/gen_14x14_02.txt [--seed 0] [--time-limit 10]` |
| OFAT hyperparameter experiments | `python run_experiments.py [--only population mutation crossover weights repair] [--runs 5] [--time-limit 3] [--merge]` |
| Test suite (requires `-m pytest` for `sys.path`) | `python -m pytest` |

---

## 2. Directory Structure

```text
akari-project/
├── .gitattributes                 # Enforces LF line endings for text files and binary handling for PNG/JPG/PDF.
├── .gitignore                     # Ignores Python caches, venvs, IDE files, and all results/* except results/.gitkeep.
├── CONTRACTS.md                   # Frozen team interface specification (C1–C10): types, signatures, CSV schema, dependency DAG.
├── README.md                      # Project documentation, team ownership table, CLI recipes, usage examples, and delivery checklist.
├── requirements.txt               # Minimal dependency manifest (optional matplotlib>=3.7, dev pytest>=7.0).
├── main.py                        # Single CLI/GUI entry point (105 LOC): parses flags and lazily dispatches to interface or benchmark.
├── solver_types.py                # Shared boundary dataclasses (120 LOC): SolverConfig, SolverResult, and status constants.
├── puzzle_engine.py               # Immutable Akari domain model (468 LOC): parser, segment precomputation, evaluate(), gene codecs.
├── validator.py                   # Independent rule checker (167 LOC): ray-casting validation reading only raw_grid/rows/cols.
├── backtracking.py                # Complete DFS solver (557 LOC): incremental undo trail, forced propagation, MRV/slack heuristics.
├── genetic_algorithm.py           # Evolutionary solver (339 LOC): generational GA loop, weighted_error(), and Lamarckian repair_fn hook.
├── memetic_algorithm.py           # Hybrid solver (455 LOC): incremental _Board delta evaluator and 5 Akari repair rules injected into run_ga.
├── benchmark.py                   # Shared execution/benchmark harness (485 LOC): ALGORITHMS registry, run_one(), run_benchmark(), plots.
├── interface.py                   # Monolithic Tkinter GUI + puzzle generator + comparison engine + Canvas chart renderer (1,408 LOC).
├── make_benchmark_puzzles.py      # Dataset generator CLI (76 LOC): creates 30 fixed-seed solvable puzzles via interface.generate_grid.
├── summarize_results.py           # Report post-processor CLI (273 LOC): aggregates benchmark CSVs to CSV/MD tables and GA-vs-MA overlays.
├── run_experiments.py             # OFAT hyperparameter study CLI (358 LOC): sweeps GA population/mutation/crossover/weights and MA repair_rate.
├── puzzles/
│   ├── 7x7/
│   │   ├── sample_easy.txt        # Canonical hand-crafted 7x7 test puzzle with known 10-bulb solution in CONTRACTS.md.
│   │   └── gen_7x7_01.txt..10.txt # 10 fixed-seed generated solvable 7x7 benchmark puzzles.
│   ├── 10x10/
│   │   ├── .gitkeep               # Keeps folder tracked in Git.
│   │   └── gen_10x10_01.txt..10.txt # 10 fixed-seed generated solvable 10x10 benchmark puzzles.
│   ├── 14x14/
│   │   ├── .gitkeep               # Keeps folder tracked in Git.
│   │   └── gen_14x14_01.txt..10.txt # 10 fixed-seed generated solvable 14x14 benchmark puzzles.
│   ├── edge_cases/
│   │   ├── .gitkeep               # Keeps folder tracked in Git.
│   │   ├── all_white_3x3.txt      # Degenerate solvable 3x3 board with no black cells.
│   │   ├── forced_four.txt        # Solvable 3x3 board with a central '4' forcing all 4 orthogonal bulbs.
│   │   ├── no_white_cells.txt     # Degenerate solvable 2x2 board solved immediately by empty placement.
│   │   ├── single_white_1x1.txt   # Minimal 1x1 solvable white cell puzzle.
│   │   ├── unsolvable_4_on_edge.txt # Unsolvable 3x3 board with '4' on an edge (only 3 adjacent whites).
│   │   ├── unsolvable_one_vs_zero.txt # Unsolvable 3x3 board where a '1' shares its only white neighbors with '0's.
│   │   └── unsolvable_unlightable_cell.txt # Unsolvable 3x3 board with a white cell whose visible cells are all forbidden by '0's.
│   └── custom/
│       └── .gitkeep               # Target directory for user-saved puzzles from the Tkinter GUI.
├── results/                       # Git-ignored local experiment outputs (all tracked status excluded except .gitkeep).
│   ├── .gitkeep                   # Keeps folder tracked in Git.
│   ├── benchmark_results.csv      # 279-row main benchmark output (31 puzzles x 3 algorithms x 3 seeds, 10s limit).
│   ├── convergence_run.csv        # 20-row convergence capture CSV (14x14 GA/MA seed 0).
│   ├── edge_cases.csv             # 21-row edge-case benchmark output (7 edge puzzles x 3 algorithms x 1 seed, 2s limit).
│   ├── summary.csv                # Display-formatted summary table derived from benchmark_results.csv.
│   ├── summary.md                 # Markdown summary table derived from benchmark_results.csv.
│   ├── convergence_GA_vs_MA_gen_14x14_02_seed0.png # Overlay convergence plot comparing GA vs MA on gen_14x14_02.
│   ├── convergence/               # 20 per-run convergence PNGs (gen_14x14_01..10 for GA and MA, seed 0).
│   ├── edge/
│   │   ├── summary.csv            # Display-formatted summary table for edge_cases.csv.
│   │   └── summary.md             # Markdown summary table for edge_cases.csv.
│   └── experiments/
│       ├── raw_runs.csv           # Raw per-run records from OFAT GA/MA hyperparameter sweeps.
│       ├── summary.csv            # Flattened summary tables across all 5 OFAT experiments.
│       └── summary.md             # Markdown tables for all 5 OFAT experiments (10x10, 5 seeds, 3s limit).
└── tests/
    ├── .gitkeep                   # Keeps folder tracked in Git.
    ├── test_engine_validator.py   # 98 unit/property tests across 11 classes for puzzle_engine.py and validator.py (734 LOC).
    ├── test_solvers.py            # 124 tests covering Backtracking, GA, and MA sections (1,847 LOC).
    ├── test_integration.py        # 23 end-to-end tests for benchmark.run_one, run_benchmark, SolverConfig, and main CLI (648 LOC).
    ├── test_interface.py          # Pure helper tests + Tk widget tests for AkariApp, editing, saving, and puzzle generation (402 LOC).
    ├── test_interface_compare.py  # Pure helper + Tk tests for Compare all, winner selection, chart scaling, and level buttons (307 LOC).
    ├── test_bt_efficiency.py      # 5 mutation-testing regression tests pinning Backtracking pruning node budgets and undo state (117 LOC).
    ├── test_ga_crossover_rate.py  # 5 mutation-testing regression tests verifying GA crossover_rate invocation rates (92 LOC).
    ├── test_ma_evaluation_count.py # 8 regression tests verifying MA evaluation counting and weighted repair monotonicity (204 LOC).
    └── test_ma_final_guard.py     # 3 regression tests exercising MA's rollback guard when forced bulbs worsen weighted error (98 LOC).
```

---

## 3. Architecture & Data Flow

### Layered Dependency Graph
The core modules enforce a strict acyclic dependency hierarchy (verified by AST inspection in `tests/test_interface.py` for GUI isolation):

```text
  [main.py] ──(lazy)──▶ [interface.py] ──▶ [benchmark.py] ──(dynamic importlib)──▶ [backtracking.py]
      │                        │                  │                                [genetic_algorithm.py] ◀── [memetic_algorithm.py]
      └──(lazy)────────────────┘                  ▼                                          │
                                          [validator.py]                                     ▼
                                          (zero imports)                         [puzzle_engine.py] + [solver_types.py]
                                                                                     (zero project imports)

  [make_benchmark_puzzles.py] ──▶ [interface.py] + [validator.py]   <-- Architectural coupling breach (pulls in tkinter)
  [run_experiments.py]        ──▶ [benchmark.py] + [puzzle_engine.py] + [solver_types.py]
  [summarize_results.py]      ──▶ [benchmark.py] + [puzzle_engine.py] + [solver_types.py] (lazy, --overlay only)
```

### End-to-End Execution Flows

#### A. Single Solver Run (Shared Core Path via `benchmark.run_one`)
1. **Input**: A `.txt` file is read by `puzzle_engine.load_puzzle()` (or text via `parse_puzzle()`), validated by `_parse_header_and_grid()` and `_validate_grid()`, and compiled into a frozen `Puzzle` containing precomputed `white_cells`, `numbered_cells`, `h_segments`, `v_segments`, `forbidden_cells`, `eligible_cells`, and internal segment lookup dicts (`_h_seg_index`, `_v_seg_index`).
2. **Configuration**: Caller builds a `SolverConfig` (validated in `__post_init__`).
3. **Dispatch & Timing**: `benchmark.run_one(puzzle, algorithm_name, config)` looks up the solver in `ALGORITHMS`, starts `time.perf_counter()`, invokes `solver(puzzle, config)`, and records `measured_elapsed`.
4. **Solver Execution**:
   - *Backtracking*: Compiles integer-indexed visibility/numbered adjacency tables, runs initial forced propagation, then recursive binary DFS (`place_bulb=True` then `False`) with an undo trail and MRV/slack heuristics; calls `evaluate()` once at the leaf or best partial placement.
   - *GA*: Evolves `list[int]` binary vectors aligned to `puzzle.eligible_cells`, calling `genes_to_placement()` + `evaluate()` + `weighted_error()` inside `score()` on every individual and offspring.
   - *MA*: Calls `genetic_algorithm.run_ga()` with a closure `repair_fn` binding `config.weights`. For each offspring selected by `rng.random() < repair_rate`, `run_ga` evaluates the raw offspring (`track=False`), calls `repair_fn` (which constructs a `_Board`, runs forced rules + up to 4 greedy repair passes, rolls back if worse than start), replaces the offspring (Lamarckian write-back), and evaluates the repaired individual.
5. **Independent Verification & Normalization**: Back in `run_one()`:
   - Overwrites `result.elapsed_seconds` with wall-clock timing.
   - Calls `validator.validate_solution(puzzle, result.placement)` (which inspects ONLY `raw_grid`, `rows`, `cols`) and sets `result.validated`.
   - Calls `puzzle_engine.evaluate(puzzle, result.placement)` to authoritatively overwrite `unlit`, `conflicts`, `deviation`, and (for `"GA"`/`"MA"` only) recomputes `weighted_error`.
   - Downgrades `SOLVED` to `NOT_FOUND` with a diagnostic note if `result.validated` is `False`.

#### B. CLI Batch Benchmark Flow (`python main.py --benchmark`)
1. `main.main()` parses CLI args, validates `--runs` and `--time-limit`, builds `SolverConfig`, computes `exclude_subdirs` (defaulting to `("edge_cases", "custom")` when `--puzzles` is omitted), and calls `benchmark.run_benchmark()`.
2. `run_benchmark()` verifies available solvers in `ALGORITHMS`, recursively globs `*.txt` under `puzzles_folder` excluding filtered subdirectories, opens the target CSV, and streams/flushes one row per `(puzzle, algorithm, seed = effective_base_seed + run_index)` via `run_one()`.
3. Unexpected runtime exceptions inside a solver are caught, logged at `ERROR`, written as a `SOLVER_ERROR` sentinel CSV row, and the batch continues. If `history_folder` is given and `result.history` is non-empty, `_save_history_plot()` lazily imports `matplotlib.figure.Figure` and saves a PNG.

#### C. Tkinter GUI Flow (`python main.py`)
1. `main.main()` lazily imports `interface.launch_gui()`, which constructs `tk.Tk()` and mounts `AkariApp`.
2. **Board State**: Loads `puzzles/7x7/sample_easy.txt` by default, or loads/generates/edits puzzles (edits cycle `.#01234` and rebuild the `Puzzle` via `grid_to_puzzle()` -> `parse_puzzle()`).
3. **Async Solver Execution**:
   - *Run*: `_on_run()` parses active input fields via `build_config()`, disables mutating buttons via `_set_busy(True)`, spawns a single daemon `threading.Thread` (`_work`) calling `run_one()`, and starts a `100 ms` `self.after(POLL_MS, self._poll)` UI-thread polling loop against a mutex-guarded `_ResultHolder`.
   - *Compare all*: `_on_compare()` validates ALL fields, spawns a daemon thread (`_compare_work`) calling `run_comparison()` sequentially over all available algorithms with a shared seed and `record_history=True`, then opens a `ComparisonWindow(tk.Toplevel)` rendering a `ttk.Treeview` table and a pure-Tkinter `Canvas` convergence chart (automatically switching to log-scale X when generations >= 50).
4. **Rendering**: `_redraw()` calls `analyse_placement()` (`illuminated_cells` + `evaluate`) and draws lit cells (`#ffec99`), unlit cells (`#ffd6d6`), numbered cells (red `#ff8a80` when violated), and bulbs (amber or red `#e53935` when conflicting).

---

## 4. Core Components & Key Logic

| File | Primary Symbols | Responsibility & Key Algorithmic Details |
|---|---|---|
| `solver_types.py` | `SolverConfig`, `SolverResult`, `SOLVED`, `PROVEN_UNSOLVABLE`, `TIMEOUT`, `NOT_FOUND`, `VALID_STATUSES` | Shared boundary types. `SolverConfig.__post_init__` validates positive `time_limit`, `>=1` integer bounds, 3 non-negative `weights`, and `[0.0, 1.0]` rates. `SolverResult.__post_init__` copies `placement` into a `set` and validates `status`. |
| `puzzle_engine.py` | `Puzzle`, `NumberedCell`, `ErrorBreakdown`, `PuzzleFormatError`, `load_puzzle`, `parse_puzzle`, `visible_cells`, `illuminated_cells`, `evaluate`, `genes_to_placement`, `placement_to_genes` | Parses header+grid `.txt` format into a frozen `Puzzle` with maximal horizontal/vertical white segments (`h_segments`, `v_segments`), `0`-adjacent `forbidden_cells`, and row-major `eligible_cells`. `evaluate()` computes exact unweighted `unlit`, `conflicts = sum C(k, 2)`, `deviation = sum |actual - required|`, plus sorted detail tuples. |
| `validator.py` | `Violation`, `ValidationReport`, `validate_solution` | Ground-truth rule checker with zero project imports. Checks out-of-bounds/non-white bulbs, orthogonal ray-cast conflicts (right & down), numbered cell counts, and 4-direction illumination per white cell directly on `raw_grid`. |
| `backtracking.py` | `solve_backtracking`, `_BacktrackingSolver`, `_CellState`, `_TrailAction`, `_StopSearch` | Exact integer-indexed DFS with reversible undo trail (`_place_bulb`, `_rule_out`, `_undo`). `_propagate()` drives queues for tight/satisfied numbered cells and single-illuminator unlit cells to fixpoint. `_select_branch_cell()` prioritizes minimum-slack unsatisfied numbered cells (breaking ties by newly-lit coverage, unsatisfied adjacent numbers, index), then MRV unlit cells. |
| `genetic_algorithm.py` | `solve_ga`, `run_ga`, `weighted_error`, `_initial_population`, `_tournament_select`, `_two_point_crossover`, `_mutate`, `_checked_repair` | Generational GA (`DEFAULT_POPULATION_SIZE=100`, `DEFAULT_CROSSOVER_RATE=0.8`, `mutation_rate=1/n_genes`, `TOURNAMENT_SIZE=3`, `ELITE_COUNT=1`, `INITIAL_DENSITY_RANGE=(0.05, 0.35)`). Decides `SOLVED` strictly from `breakdown.total_error == 0`. Invokes optional `repair_fn` with probability `repair_rate` (default `1.0`). |
| `memetic_algorithm.py` | `solve_ma`, `_Board`, `_make_repair_fn`, `_repair_genes`, `_repair_0_blocks`, `_repair_4_blocks`, `_repair_single_illuminators`, `_resolve_conflicts`, `_repair_numbered_cells`, `_pick_best` | Incremental `O(segment_len)` `_Board` tracking `unlit`, `conflicts`, `deviation`, and `weighted`. Pipeline: sanitise 0-blocks -> lock saturated numbered cells & forced single-illuminator cells -> up to `MAX_REPAIR_PASSES=4` passes of numbered repair, conflict resolution (up to `MAX_CONFLICT_MOVES=64` removals/visible relocations), and unlit-cell greedy lighting; rolls back if `board.weighted > start_total`. |
| `benchmark.py` | `ALGORITHMS`, `CSV_COLUMNS`, `SolverUnavailableError`, `SolverLoadError`, `is_available`, `run_one`, `run_benchmark`, `_save_history_plot`, `plot_convergence` | Defensively loads solver entry points via `importlib`, wraps execution with wall-clock timing, independent validation, error normalization, streaming CSV output, and matplotlib PNG export. |
| `interface.py` | `AkariApp`, `ComparisonWindow`, `_ResultHolder`, `LEVELS`, `generate_grid`, `build_config`, `analyse_placement`, `format_result`, `run_comparison`, `pick_winner`, `scale_points`, `nice_axis`, `x_ticks`, `write_puzzle`, `launch_gui` | Full Tkinter UI, daemon-thread polling harness, cell-cycling puzzle editor, random solvable puzzle generator (18% black, 60% numbered, planted solution), comparison orchestration, and Canvas plotting math. |
| `main.py` | `build_parser`, `main` | Argparse CLI exposing 15 benchmark flags; lazily imports `benchmark` when `--benchmark` is set, otherwise `interface.launch_gui()`. |
| `make_benchmark_puzzles.py` | `build_parser`, `main` | Generates `count` puzzles per `interface.LEVELS` (`7x7`, `10x10`, `14x14`) using `seed + rows*1000 + index`, verifies each planted solution with `validator.validate_solution`, and writes canonical `.txt` files. |
| `summarize_results.py` | `load_rows`, `summarize`, `print_table`, `write_summary_files`, `plot_overlay`, `main` | Aggregates benchmark CSVs grouped by `(size, expected, algorithm)` into summary statistics and optionally runs GA+MA live to generate an overlay convergence PNG. |
| `run_experiments.py` | `EXPERIMENTS`, `load_puzzles`, `build_config`, `run_setting`, `summarise`, `_load_existing_rows`, `main` | Runs OFAT parameter sweeps (population, mutation, crossover, weights for GA; repair rate for MA) with optional `--merge` against `results/experiments/raw_runs.csv`. |

---

## 5. Code Quality & "Weak AI" Audit

### 5.1 Algorithmic & "Weak AI" Flaws (High Impact)
1. **Plain GA fails severely on medium/large boards due to premature convergence & naive operators (`genetic_algorithm.py`)**:
   - In `results/summary.md`, GA achieves only **7% success (2/30)** on 10×10 and **20% (6/30)** on 14×14 within a 10-second budget (~119k–185k evaluations), stalling at 1.4–2.3 remaining violations.
   - Root causes: (a) **No diversity maintenance**, restart mechanism, or adaptive mutation rate — tournament selection (`TOURNAMENT_SIZE=3`) + elitism quickly collapses the population onto a local optimum where 1–2 coupled constraints require coordinated multi-bulb swaps; (b) **1D row-major two-point crossover** (`_two_point_crossover`, lines 124–138) destroys vertical segment structure, discards the second child, and allows self-crossover (`parent_a is parent_b`); (c) **Hardcoded GA hyperparameters** (`TOURNAMENT_SIZE`, `ELITE_COUNT`, `INITIAL_DENSITY_RANGE`) are excluded from `SolverConfig`, CLI, and GUI despite `CONTRACTS.md` C5 explicitly anticipating them.
2. **MA evaluation count is fundamentally misleading ("eval-count illusion") (`genetic_algorithm.py`, `memetic_algorithm.py`)**:
   - `run_ga()` (lines 296–300) calls `score(child, track=False)` **before** `repair_fn` and discards its return value (`repair_fn` does not even receive the breakdown), then evaluates again after repair. Meanwhile, `_repair_genes()` executes dozens to hundreds of full incremental board evaluations via `_Board.trial_total()` that are **completely uncounted** in `SolverResult.evaluations`.
   - Consequently, `results/summary.md` reports MA solving 14×14 in **median 164 evaluations (1 generation)** — making MA appear ~725× cheaper in evaluations than GA, while actually doing massive hidden local-search work (taking `0.159 s`, ~170× slower than Backtracking's `0.000938 s`).
3. **Trivial, under-constrained benchmark puzzles invalidate difficulty claims (`interface.py:499-544`, `make_benchmark_puzzles.py`)**:
   - `generate_grid()` scatters 18% black cells, plants one greedy random solution, and numbers 60% of black cells. It performs **no uniqueness check**, **no logical-difficulty filtering**, and does not even guarantee the board contains a white cell.
   - Resulting 7×7, 10×10, and 14×14 "Hard" puzzles are trivially solved by Backtracking in **<1 ms (median 5–13.5 nodes)** and by MA in **1 generation** (meaning MA's evolutionary loop barely runs — greedy repair solves random individuals immediately). "Easy / Medium / Hard" represent grid size only, not puzzle hardness.
4. **Experimental methodology defect: PRNG stream divergence between GA and MA (`repair_rate=0.0`) (`genetic_algorithm.py:296`, `run_experiments.py:80`)**:
   - `if repair_fn is not None and rng.random() < repair_rate:` always consumes one `rng.random()` draw per offspring when `repair_fn` is passed — even when `repair_rate == 0.0`.
   - This desynchronizes the RNG stream from plain GA (`repair_fn=None`), causing a glaring contradiction in `results/experiments/summary.md`: on the exact same 10×10 puzzles and seeds `0..4`, `GA default` solves **10/50 (20%)** while `MA repair_rate=0.0 ("plain GA")` solves **15/50 (30%)**.
5. **MA local search is strictly greedy, order-biased, and lacks sideways/2-opt moves (`memetic_algorithm.py`)**:
   - `_pick_best()` (line 212) rejects all moves with `best_total >= current_total`, preventing escape from plateaus on tightly constrained puzzles.
   - `_repair_numbered_cells`, `_resolve_conflicts`, and `_repair_single_illuminators` iterate strictly in row-major order (and `_resolve_conflicts` breaks on the first improving pair), biasing repairs toward top-left cells.

### 5.2 Performance Bottlenecks
1. **`memetic_algorithm.py` rebuilds static puzzle lookup structures on every single offspring repair**:
   - `_Board.__init__()` (lines 51–87) reconstructs `self.eligible`, `_h_id`, `_v_id`, `_numbers_of`, and `_required` from scratch on every call to `_repair_genes()` (up to 100× per generation), despite depending solely on the immutable `Puzzle`.
   - `_repair_single_illuminators()` (lines 274–281) recomputes `visible_cells(puzzle, cell) & board.eligible` for **every white cell on every repair pass** (up to 5× per offspring!) even though static single-illuminator cells never change for a given `Puzzle`. `_repair_4_blocks()` similarly recomputes static saturated numbered cells on every offspring, and `_resolve_conflicts()` calls `sorted(visible_cells(puzzle, bulb))` inside its innermost loop (line 326).
2. **`puzzle_engine.evaluate()` is unoptimized for evolutionary inner loops (`puzzle_engine.py:360-424`, `genetic_algorithm.py:254`)**:
   - Every GA evaluation builds a Python `set` via `genes_to_placement()` (with per-gene `type(g) is int` checks), re-validates every coordinate in `_validate_placement()`, creates a `frozenset`, sorts all bulbs (`O(B log B)`), builds `unlit_list`, `h_buckets`, `v_buckets`, `conflict_pairs` + `.sort()`, and `violated` tuples — all discarded by GA/MA, which only read `(unlit, conflicts, deviation)`.
3. **Redundant Backtracking runs in benchmarks (`benchmark.py:338-340`)**:
   - `solve_backtracking()` is completely deterministic and ignores `config.seed`, yet `run_benchmark(..., runs=3)` executes it 3 identical times per puzzle.
4. **Per-node wall-clock syscalls & linear scans in `backtracking.py`**:
   - `_check_time()` calls `time.perf_counter()` on every node and every queue pop in `_propagate()`, and `_select_branch_cell()` linearly scans all numbered or white cells at every branch. Negligible on current easy boards, but a bottleneck on genuinely hard puzzles requiring millions of nodes.

### 5.3 Concrete Bugs & Edge-Case Defects
1. **`backtracking.py` RecursionError on large grids (line 419)**: `_search()` uses Python recursion without an explicit stack; grids requiring >~1,000 branching levels will hit `RecursionError`.
2. **`backtracking.py` fragile `_shortfall` and `-1` sentinel indexing (lines 255, 368–417)**: `_place_bulb()` decrements `_shortfall` even when `placed > required` (allowing negative per-cell contributions to mask shortfalls if an invariant ever slips); `_select_branch_cell()` initializes `best_cell = -1` and returns it without asserting `best_cell >= 0`, which would silently index `self._cell_state[-1]` (the last white cell).
3. **`solver_types.py` accepts `float("inf")` and booleans (lines 61–82)**: `SolverConfig(time_limit=float("inf"), weights=(float("inf"), 1, 1))` passes validation; `inf * 0` yields `NaN` in `weighted_error`, silently breaking comparisons. `bool` values (`True`/`False`) also pass `int`/`float` checks. `SolverResult` is mutable, so post-init `result.status = "INVALID"` bypasses `VALID_STATUSES`.
4. **`memetic_algorithm.py` float comparison & unchecked `_Board` mutations (lines 147–185, 212–214, 421–424)**:
   - `_pick_best()` and `_repair_genes()` compare floating-point weighted errors using exact `==` / `>=` / `>` without epsilon tolerance (vulnerable to IEEE 754 drift with non-integer weights) and carry wrong type annotations (`int` instead of `float` at lines 204, 205, 321).
   - `_Board.add()` / `_Board.remove()` do not guard against adding an already-present bulb or removing an absent bulb, which silently corrupts all counters.
5. **`genetic_algorithm.py` has no timeout check inside `repair_fn` & uses runtime `assert` (lines 298, 309)**: Long repairs cannot be interrupted by `time_limit`; line 309 uses `assert best_genes is not None ...` which is stripped under `python -O`.
6. **`interface.py` UI & threading defects**:
   - `_poll()` (lines 1067–1092) loops forever if the worker thread dies from a `BaseException` without putting to `_holder`, permanently deadlocking all disabled buttons.
   - `_on_compare()` (line 1101) validates disabled/hidden advanced fields that `_on_run()` (lines 1037–1043) ignores, causing inconsistent validation errors when switching algorithms.
   - `_set_busy()` (lines 933–941) fails to disable the algorithm combobox, parameter entry widgets, or the `Edit cells` checkbox while a solver is running.
   - `ComparisonWindow._draw_chart()` (line 1398) does `canvas.bbox(item)[0] - 14` without checking if `bbox()` returned `None`.
   - Clicking `Compare all` repeatedly spawns untracked duplicate `ComparisonWindow` instances.
   - Expanding the advanced panel has no scrollbar and can push `Run` / `Compare all` off-screen on smaller displays; `"Segoe UI"` is hardcoded ~20 times (Windows-centric).
7. **`summarize_results.py` data/formatting bugs**:
   - Line 113 (`correct = proved if expected == "unsolvable" else solved`) treats `expected == "unknown"` as solvable.
   - `SOLVER_ERROR` rows are silently folded into `runs`, `mean_time`, and `unsolved` without a dedicated error column.
   - `write_summary_files()` writes display-formatted strings (`"1.85e+05"`, `"7%"`, `"-"`) into `summary.csv` (line 170), breaking downstream numeric parsing.
   - `print_table([])` crashes with `TypeError` on `max()` (line 154).
8. **`run_experiments.py` `--merge` integrity & metadata bugs**:
   - Lines 345–350 stamp `summary.md` with ONLY the latest CLI invocation's `--puzzles`, `--runs`, `--seed`, and `--time-limit`, silently misreporting merged rows from prior runs with different settings.
   - `load_puzzles()` uses non-recursive `folder.glob("*.txt")` (line 99), unlike `benchmark.run_benchmark()`'s `rglob("*.txt")`.
   - `raw_path.open("w")` overwrites `raw_runs.csv` in place rather than writing atomically via temp file + rename.
   - `summarise([])` divides by zero (`len(solved) / len(rows)`, line 166).
9. **`benchmark.py` contract enforcement gap (`run_one`, lines 202–205)**:
   - Validates `SOLVED` against `validator.py`, but never enforces C5's rule that only `"Backtracking"` may return `PROVEN_UNSOLVABLE`.
   - Hardcodes `if algorithm_name in ("GA", "MA"):` (line 192) and re-implements the weighted error formula instead of delegating.
10. **`puzzle_engine.py` parser gaps (lines 128–135, 254)**:
    - Does not validate `expected` header values against `{"solvable", "unsolvable", "unknown"}`; arbitrary strings pass silently.
    - Duplicate header keys silently overwrite earlier keys.
11. **`main.py` CLI ergonomics (lines 51–101)**:
    - Invalid `--weights`, `--crossover-rate`, etc. raise uncaught `ValueError` tracebacks instead of clean `SystemExit` / `argparse` errors.
    - Passing benchmark flags without `--benchmark` silently launches the GUI and ignores all flags.
12. **`make_benchmark_puzzles.py` crashes under `python -OO` (line 36)**: `description=__doc__.split("\n\n")[1].strip()` raises `AttributeError` when docstrings are stripped.

### 5.4 Structural Flaws, Poor Separation of Concerns & Dead Code
- **God-file anti-pattern in `interface.py` (1,408 LOC, 29.3% of production code)**: Bundles Tkinter widgets, theme styling, puzzle generation, file serialization, multi-solver comparison orchestration, and Canvas charting math into one file.
- **Architectural coupling breach (`make_benchmark_puzzles.py` -> `interface.py` -> `tkinter`)**: Because `generate_grid()`, `LEVELS`, and `puzzle_to_text()` live in `interface.py`, the headless dataset-generation script eagerly imports `tkinter`, breaking headless Linux/CI environments without Tk despite `CONTRACTS.md` C10 explicitly designing around headless CLI execution.
- **Dead / redundant code**:
  - `benchmark.plot_convergence()` (lines 445–485): Never called anywhere in the codebase or tests; duplicates `_save_history_plot()` with inconsistent axis labels and filenames.
  - `run_experiments.py`: `all_rows` (lines 286, 300) is populated and never read.
  - `interface.py`: `_finish_comparison()` (lines 1129–1131) redundantly repeats `self._worker.join(timeout=1.0)` and `self._set_busy(False)` already executed by `_poll()` (lines 1075–1077); `comparison_summary(..., errors=None)` (line 332) accepts `errors` and never uses it.
  - `puzzle_engine.py`: `if expected_len == 0:` (lines 161–162) is unreachable because `_parse_header_and_grid()` skips empty rows.
  - `memetic_algorithm.py`: `_repair_0_blocks()` inside `_repair_genes()` (line 410) is redundant because `genes_to_placement()` only emits cells in `puzzle.eligible_cells` (already disjoint from `forbidden_cells`). Also outdated docstrings in `_repair_numbered_cells`, `_resolve_conflicts`, and `_repair_single_illuminators` still refer to "raw total error" / "total error" instead of weighted error.
- **Fragmented test suite & boilerplate**: Four ad-hoc mutation-test regression files (`test_bt_efficiency.py`, `test_ga_crossover_rate.py`, `test_ma_evaluation_count.py`, `test_ma_final_guard.py`) duplicate `SAMPLE_EASY_TEXT` and `sys.path.insert(0, ...)` boilerplate across 7+ test files instead of sharing a `conftest.py` and `pyproject.toml`.
- **Line-ending drift**: Despite `.gitattributes` enforcing `eol=lf`, 6 Python files on disk (`backtracking.py`, `genetic_algorithm.py`, `main.py`, `memetic_algorithm.py`, `solver_types.py`, `tests/test_solvers.py`) have CRLF line endings.

### 5.5 Security & Input Safety Notes
Attack surface is low (offline desktop/CLI academic tool; no network, SQL, `eval`/`exec`, `pickle`, or shell commands). Residual hygiene issues:
- **Unbounded file/grid ingestion**: `load_puzzle()` reads entire files into memory (`path.read_text()`) with no size or dimension cap (`MAX_SIZE = 14` is enforced only in the GUI's blank-grid dialog, not in `parse_puzzle()`). A huge `.txt` file can trigger OOM or `RecursionError` in `backtracking.py`.
- **CSV formula injection**: Unsanitized `puzzle.name` headers written to CSVs in `benchmark.py`, `summarize_results.py`, and `run_experiments.py` could execute as spreadsheet formulas in Excel if a malicious puzzle file starts `name:` with `=`, `+`, `-`, or `@`.

---

## 6. Current Status & Missing Pieces

### What Currently Works Well
- **Core domain model & independent validation**: `puzzle_engine.py` and `validator.py` are cleanly decoupled, deterministic, well-tested (98 engine/validator tests), and agree across randomized fuzz tests.
- **Exact solver (`backtracking.py`)**: Fast, deterministic, sound, complete, and capable of proving unsolvability on all edge cases (`unsolvable_4_on_edge`, `unsolvable_one_vs_zero`, `unsolvable_unlightable_cell`).
- **End-to-end orchestration & GUI**: `main.py`, `benchmark.py`, and `interface.py` work end-to-end (single solve, compare all, puzzle open/edit/save, batch CSV export, convergence plots).
- **Strong core test coverage**: `python -m pytest` passes **463 tests in ~3.5–4.0 s** (note: one run observed 2 transient skips in Tk fixture setup before passing 463/463 on rerun, indicating mild function-scoped `tk.Tk()` teardown flakiness on Windows).
- **Empirical data already generated locally**: `results/` contains complete main benchmark runs (279 rows), edge-case runs (21 rows), 20 convergence PNGs, 1 overlay PNG, and 5 OFAT hyperparameter tables.

### What Is Half-Implemented or Inconsistent
- **Test consolidation**: Four standalone mutation-test files still carry `"Can be merged into ... test_solvers.py later"` comments.
- **Uncommitted work**: 8 modified files remain unstaged in the working tree.
- **Results reproducibility vs Git tracking**: `results/*` is git-ignored, so none of the generated CSVs, summary tables, or plots exist in a fresh clone (flagged as an open TODO in `README.md`).
- **Benchmark hardness**: Current generated puzzles fail to stress-test Backtracking or differentiate MA's evolutionary search from one-shot greedy repair.

### Missing for a Clean Production-Grade or Academic-Grade Submission
1. **Refactor `interface.py` & fix headless coupling**: Extract puzzle generation/serialization (`puzzle_generator.py`) and comparison/chart-math helpers out of `interface.py` so `make_benchmark_puzzles.py` no longer depends on `tkinter`.
2. **Harder, uniquely-solvable benchmark suite**: Add published or uniqueness-verified / backtrack-requiring Akari puzzles (e.g., Nikoli/Simon Tatham-style instances) so Backtracking, GA, and MA are meaningfully differentiated beyond trivial 1-generation repair.
3. **Fix MA performance & fair effort accounting**:
   - Cache static puzzle tables and static forced bulbs once per `solve_ma()` call instead of rebuilding `_Board` and calling `visible_cells()` inside inner loops.
   - Remove the wasted pre-repair `score(child, track=False)` call or count/report repair board operations separately so GA-vs-MA effort comparisons are scientifically honest.
   - Fix the `repair_rate == 0.0` RNG divergence in `run_ga()` (`if repair_fn is not None and repair_rate > 0.0 and rng.random() < repair_rate:`).
4. **Upgrade GA ("Weak AI" remediation)**: Expose `tournament_size`, `elite_count`, and diversity/restart controls in `SolverConfig`; consider 2D subgrid/segment-aware crossover, two-child crossover, and avoiding self-crossover to improve 10×10 and 14×14 solve rates beyond 7–20%.
5. **Close test coverage gaps**: Add unit/integration tests for `make_benchmark_puzzles.py`, `summarize_results.py`, `run_experiments.py`, `benchmark.plot_convergence()`, and `benchmark._save_history_plot()`; stabilize Tk fixtures (module-scoped root or explicit event-loop cleanup).
6. **Tooling, packaging & hygiene**: Add `pyproject.toml` (configuring `pytest` `pythonpath = ["."]`, `ruff`, and `mypy`), normalize CRLF files to LF per `.gitattributes`, fix the `memetic_algorithm.py` type annotation mismatches, and add a CI workflow running pytest + lint + headless CLI smoke tests.
7. **Academic submission deliverables** (per `README.md` checklist): Commit or archive frozen report datasets/figures, produce architecture diagram and per-algorithm flowcharts, complete individual report sections, and run a clean-clone verification test.
