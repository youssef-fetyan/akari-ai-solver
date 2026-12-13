# Solving the Akari (Light Up) Puzzle Using Backtracking, Genetic, and Memetic Algorithms

## 1. Problem Definition

**Akari** (also known as **Light Up**) is a binary-placement logic puzzle published by Nikoli in 2001. Given an $R \times C$ grid partitioned into **white cells** ($W$) and **black cells** ($B$), where a subset $N \subseteq B$ of black cells carry integer clues $n(b) \in \{0, 1, 2, 3, 4\}$, the goal is to choose a subset of white cells $P \subseteq W$ on which to place light bulbs such that all five rules hold simultaneously:

1. **Valid placement:** Bulbs may only be placed on white cells within the grid bounds ($P \subseteq W$).
2. **Illumination rays:** A bulb at $(r, c)$ illuminates $(r, c)$ itself and every white cell in the same maximal horizontal segment $H(r, c)$ and vertical segment $V(r, c)$, stopping at the first black cell or board boundary.
3. **Full coverage:** Every white cell $w \in W$ must be illuminated by at least one bulb.
4. **No mutual illumination (conflict-free):** No two bulbs may lie in the same maximal horizontal or vertical white segment.
5. **Numbered-cell satisfaction:** Every numbered black cell $b \in N$ must have exactly $n(b)$ bulbs among its four orthogonal white neighbours $\mathcal{N}_W(b)$. Plain black cells (`#`) impose no count constraint.

Formally, an instance is solvable if there exists $P \subseteq W$ with total constraint violation count $U(P) + C(P) + D(P) = 0$, where $U$ is the number of unlit white cells, $C$ is the number of conflicting bulb pairs, and $D$ is the sum of absolute numbered-cell count deviations.

---

## 2. Literature Review

Akari was shown to be **NP-complete** by McPhail (2005) via a polynomial-time reduction from 3-SAT, placing it in the same complexity class as Sudoku, Nurikabe, and Kakuro. Because general instances have worst-case exponential search spaces, prior work spans two main families of methods:

- **Exact constraint-based search:** Backtracking with constraint propagation (forward checking, forced-move deduction, and Minimum Remaining Values / tightest-slack variable ordering) is standard for NP-complete grid puzzles (Russell & Norvig, 2020; Rossi, van Beek, & Walsh, 2006). For Akari, local deductions (e.g., `0`-cell exclusions, saturated numbered cells, and unique illuminators) prune large subtrees before branching is needed, and exhaustive search is the only paradigm that can soundly *prove* an instance unsolvable.
- **Evolutionary and Memetic Algorithms:** Genetic Algorithms (GAs; Holland, 1975; Goldberg, 1989; Eiben & Smith, 2015) search binary encodings globally using selection, crossover, and mutation guided by a penalty-based fitness function. However, on tightly coupled combinatorial puzzles where flipping a single bit can create distant line-of-sight conflicts or violate adjacent numbered clues, plain GAs often suffer from rugged landscapes and stagnation near low-error local optima. **Memetic Algorithms (MAs)** (Moscato, 1989; Krasnogor & Smith, 2005) hybridize evolutionary search with problem-specific local search (typically Lamarckian repair written back into the chromosome), combining global exploration with fast constraint repair.

In this project, we strictly apply and compare **only three algorithms**: Backtracking, a Genetic Algorithm (GA), and a Memetic Algorithm (MA), validated independently by a raw-grid rule checker.

---

## 3. Representation of States, Actions, and the State Space

### 3.1 Precomputed Board Structure
Every puzzle file is parsed once into an immutable `Puzzle` object (`src/akari/core/engine.py`) containing:
- `white_cells` ($W$), `numbered_cells` ($N$), maximal horizontal segments (`h_segments`), and vertical segments (`v_segments`).
- `forbidden_cells` ($F = \bigcup_{b \in N,\, n(b)=0} \mathcal{N}_W(b)$): white cells orthogonally adjacent to any `0` cell, which can never hold a bulb in any valid solution.
- `eligible_cells` ($E = W \setminus F$): the ordered tuple of white cells eligible to hold bulbs (row-major order).

### 3.2 State, Action, and State-Space Formulation

| Aspect | Backtracking (Exact Search) | GA & MA (Evolutionary Search) |
|---|---|---|
| **State representation** | Partial assignment $s: W \to \{\text{UNDECIDED}, \text{BULB}, \text{RULED\_OUT}\}$, with all $f \in F$ initialized to $\text{RULED\_OUT}$, plus incremental counters (`lit_count`, `avail_illum`, `numbered_placed`, `numbered_avail`). | Complete candidate assignment as a binary vector $x \in \{0, 1\}^{|E|}$, where $x_i = 1$ places a bulb on `eligible_cells[i]`. |
| **Initial state** | All $e \in E$ are $\text{UNDECIDED}$, $P = \emptyset$, followed by root-level forced propagation. | Population of $\mu$ random binary vectors with per-individual bulb density sampled uniformly from $[0.05, 0.35]$. |
| **Actions / transitions** | Binary branch on a chosen undecided cell $e \in E$: $\text{PlaceBulb}(e)$ (also ruling out all segment peers) or $\text{RuleOut}(e)$, each followed by reversible forced propagation. | Evolutionary operators: parent selection, crossover, mutation, survivor selection; plus Lamarckian repair moves (add/remove/relocate bulbs) in MA. |
| **Goal test** | `unlit_count == 0` and `shortfall == 0` (verified via `evaluate(puzzle, P).total_error == 0`). | `evaluate(puzzle, P).total_error == 0` (independent of fitness weights). |
| **State-space size** | Up to $2^{|E|}$ complete leaves (significantly reduced from $2^{|W|}$ by removing $F$, and pruned dynamically during search). Branching factor $b = 2$, maximum depth $|E|$. | Fixed search space of size $2^{|E|}$ (e.g., for a $7\times 7$ board $|E| \approx 35 \Rightarrow 2^{35} \approx 3.4\times 10^{10}$; for $14\times 14$, $|E| \approx 130 \Rightarrow 2^{130} \approx 1.4\times 10^{39}$). |

```mermaid
flowchart TD
    S0["Initial State: all eligible cells UNDECIDED; 0-neighbors RULED_OUT"] --> P0["Root Constraint Propagation (saturated numbers & unique illuminators)"]
    P0 -->|Contradiction| U["PROVEN_UNSOLVABLE"]
    P0 -->|All lit & numbers met| G["SOLVED (total_error = 0)"]
    P0 -->|Select cell e via tightest-slack / MRV| B{"Branch on cell e"}
    B -->|"Action 1: PlaceBulb(e)"| A1["Rule out segment peers + Propagate"]
    B -->|"Action 2: RuleOut(e)"| A2["Update avail_illum & numbered_avail + Propagate"]
    A1 -->|Conflict / dead end| BT["Undo trail (Backtrack)"]
    A2 -->|Conflict / dead end| BT
    A1 -->|Feasible| R1["Recurse / Push stack frame"]
    A2 -->|Feasible| R2["Recurse / Push stack frame"]
```

---

## 4. Application of the Backtracking Algorithm

The Backtracking solver (`src/akari/solvers/backtracking.py`) performs an **iterative depth-first search** using an explicit stack (avoiding Python recursion limits on large boards) paired with an exact reversible **undo trail** (`_trail`).

- **Safe constraint-based pruning** (never discards a valid solution):
  1. *Segment conflict exclusion:* placing a bulb immediately rules out every other eligible cell in its horizontal and vertical segments.
  2. *Numbered-cell bounds:* prune if `placed > required` or `placed + available < required`.
  3. *Illumination feasibility:* prune if any unlit white cell has `avail_illum == 0`.
- **Reversible forced-move propagation** (iterated to a fixpoint after each decision):
  1. If `placed == required`, rule out all remaining undecided orthogonal neighbours.
  2. If `placed + available == required`, place bulbs on all remaining undecided orthogonal neighbours.
  3. If an unlit white cell has `avail_illum == 1`, place a bulb on its sole candidate illuminator.
- **Deterministic variable & value ordering:**
  1. While any numbered cell is unsatisfied, select the cell with smallest slack (`available - needed`, breaking ties by smallest `available`, largest `needed`, row-major index) and branch on the undecided neighbour that lights the most currently unlit cells.
  2. Once all numbered cells are satisfied, select the unlit white cell with minimum remaining candidate illuminators (**MRV**) and branch on the candidate lighting the most unlit cells.
  3. Always try `PlaceBulb` before `RuleOut`.
- **Sound termination:** Respects `time_limit` (`TIMEOUT`) and optional `max_nodes` (`NOT_FOUND`). Only an uninterrupted exhaustive search returns `PROVEN_UNSOLVABLE`.

![Backtracking Flowchart](diagrams/04_flowchart_backtracking.png)

---

## 5. Design of the Encoding and the Fitness Function

### 5.1 Chromosome Encoding
Each candidate solution is encoded as a binary vector $x = (x_1, \dots, x_{|E|}) \in \{0, 1\}^{|E|}$ aligned with `puzzle.eligible_cells` in row-major order (`genes_to_placement` / `placement_to_genes` in `src/akari/core/engine.py`).
- **Why this encoding:** Excluding `forbidden_cells` (neighbours of `0`-blocks) directly from the genome guarantees zero wasted search effort on provably illegal positions and shrinks the search space by $2^{|F|}$. Row-major ordering also keeps spatially neighbouring cells close in the chromosome, helping contiguous crossover slices preserve local board patterns.

### 5.2 Fitness (Error Minimization) Function
`engine.evaluate()` computes three raw, unweighted violation counts:
- **$U(P)$ (Unlit cells):** number of white cells with no bulb in their horizontal or vertical segment.
- **$C(P)$ (Conflicts):** total pairwise mutually visible bulb conflicts across all segments, $\sum_{s} \binom{k_s}{2}$, where $k_s$ is the bulb count in segment $s$.
- **$D(P)$ (Numbered-cell deviation):** $\sum_{b \in N} \left| |\mathcal{N}_W(b) \cap P| - n(b) \right|$.

GA and MA minimize the **weighted error**:
$$E_w(P) = w_U \cdot U(P) + w_C \cdot C(P) + w_D \cdot D(P), \quad w_U, w_C, w_D \ge 0$$
Default weights are $(1, 1, 1)$. Lower $E_w$ indicates higher fitness (for roulette-wheel parent selection, fitness is mapped smoothly via $f(x) = \frac{1}{1 + E_w(x)}$). Crucially, `SOLVED` is always determined from the raw unweighted sum $U + C + D = 0$, preventing false positives if any weight is set to $0$. A bitmask-accelerated gene evaluator (`_make_gene_evaluator`) computes exact $(U, C, D)$ counts without constructing diagnostic tuples on every generation.

---

## 6. Design of the Local Search (Memetic Repair)

The Memetic Algorithm (`src/akari/solvers/memetic.py`) reuses the GA loop unchanged via the Lamarckian `repair_fn` hook: each newly produced offspring is repaired with probability `repair_rate` (default `1.0`), written back into the population, and re-evaluated.

To keep local search fast without bypassing evaluation accounting, MA precomputes static per-puzzle lookup tables once per run (`_PuzzleData`) and uses a lightweight incremental `_Board` structure that updates $(U, C, D)$ in $O(\text{segment length})$ per bulb add/remove.

### Repair Pipeline (`_repair_genes`)
1. **Static forced deductions (applied once and locked):**
   - *Rule A (Saturated numbers / 4-blocks):* For any numbered cell where `number == len(eligible_adjacent)`, place and lock bulbs on all eligible neighbours.
   - *Rule B (0-blocks):* Excluded automatically by the `eligible_cells` encoding (with `_repair_0_blocks` as a safety helper).
   - *Rule C (Forced single illuminators):* If a white cell has only one eligible visible cell, place and lock a bulb there.
2. **Iterative strict-improvement repair (up to `MAX_REPAIR_PASSES = 4`):**
   - *Rule E (Numbered-cell repair):* For each unsatisfied numbered cell, test adding an eligible empty neighbour (if under-filled) or removing an unlocked adjacent bulb (if over-filled), applying the move only if it strictly lowers weighted error $E_w$.
   - *Rule D (Conflict resolution):* For each conflicting bulb pair (bounded by `MAX_CONFLICT_MOVES = 64`), test removing either unlocked bulb or relocating it to another eligible cell in its visible cross, applying the move only if it strictly lowers $E_w$.
   - *Rule C (Unlit-cell illumination):* For each still-unlit white cell, test placing a bulb on each visible eligible candidate and apply the best strictly improving move.
   - Stops early if a full pass yields no strict improvement or `time_limit` is reached.
3. **Final non-worsening guard:** If the repaired board has higher $E_w$ than the original offspring (e.g., if locked forced bulbs temporarily raised conflicts on an inconsistent chromosome), the original genes are returned unchanged.

---

## 7. Application of GA and MA (Separate Performance Plots)

Both GA and MA share `run_ga()` (`src/akari/solvers/genetic.py`) with identical encoding, evaluation, PRNG seeding, and configurable operators:
- **Parent selection:** Tournament ($k \in \{2, 3, 5\}$), Roulette wheel, Rank-based (avoiding self-pairing).
- **Crossover:** One-point, Two-point (default), Uniform (applied with `crossover_rate`, default `0.8`).
- **Mutation:** Bit-flip (default, rate $1/|E|$), Swap, Inversion; plus a mild stagnation boost after 20 stagnant generations and basin restart after $\max(45, |E|/2)$ stagnant generations.
- **Survivor selection & elitism:** Generational with configurable `elite_count` (default `1`), $(\mu + \lambda)$ truncation, and Steady-state (replacing the worst 20% each generation).

| Genetic Algorithm Flow | Memetic Algorithm Flow |
|---|---|
| ![GA Flowchart](diagrams/05_flowchart_ga.png) | ![MA Flowchart](diagrams/06_flowchart_ma.png) |

### Separate Per-Generation Performance Plots (GA vs. MA)

All plots below track both **best weighted error** (solid line) and **population mean weighted error** (dashed line) across generations under the same random seed (`seed = 0`, `time_limit = 5 s`, default settings).

#### 7×7 Published Puzzle (`public_01_7x7`, unique solution)
- **GA:** Drops from initial best error 12 to 1 within ~25 generations, then escapes the error-1 local optimum after four stagnation restarts to reach **SOLVED (0)** in **256 generations** (`0.41 s`).
- **MA:** Starting from the exact same initial population (best = 12, mean = 26.3), reaches **SOLVED (0)** in **1 generation** (`0.02 s`).

![GA Performance on 7x7](figures/performance_GA_public_01_7x7_seed0.png)
![MA Performance on 7x7](figures/performance_MA_public_01_7x7_seed0.png)

#### 10×10 Published Puzzle (`public_02_10x10`, Wikipedia canonical Akari)
- **GA:** Drops rapidly from error 20 to 1 by generation ~570, then plateaus despite periodic stagnation-escape restarts (visible as spikes in population mean error) across 2,145 generations (`TIMEOUT` at 5 s).
- **MA:** Starting from the exact same initial population (best = 20, mean = 42.1), reaches error 2 in generation 2 and **SOLVED (0)** in 4 generations (`0.25 s`).

![GA Performance on 10x10](figures/performance_GA_public_02_10x10_seed0.png)
![MA Performance on 10x10](figures/performance_MA_public_02_10x10_seed0.png)

#### 14×14 Published Puzzle (`public_04_14x14`, Otto Janko Nr. 188)
- **GA:** Descends from 44 to 5 around generation 210 and stalls through 1,286 generations (`TIMEOUT` at 5 s).
- **MA:** Drops from 44 to 3 in generation 2 and solves completely in **7 generations** (`1.00 s`).

![GA Performance on 14x14](figures/performance_GA_public_04_14x14_seed0.png)
![MA Performance on 14x14](figures/performance_MA_public_04_14x14_seed0.png)

For side-by-side scale reference, the combined log-scale overlay on `public_04_14x14` is also saved at `docs/figures/convergence_GA_vs_MA_public_04_14x14_seed0.png`.

---

## 8. Implementation & GUI Design

The project is packaged as `src/akari/` with strict acyclic module dependencies and an independent ground-truth validator (`src/akari/core/validator.py`) that reads only `raw_grid`, `rows`, and `cols` (never precomputed segments):

- **Core:** `engine.py`, `validator.py`, `generator.py`, `types.py`
- **Solvers:** `backtracking.py`, `genetic.py`, `memetic.py` (only these 3 algorithms are registered in `ALGORITHMS`)
- **Evaluation & CLI:** `benchmark.py`, `cli.py` (`python -m akari --benchmark ...`), plus scripts in `scripts/`
- **GUI (`src/akari/gui/`):** Pure-Tkinter desktop interface with structured input/output separation and non-blocking daemon worker threading:
  - **Inputs:** One-click solvable generators (`Easy 7×7`, `Medium 10×10`, `Hard 14×14`), stress-test loader (`puzzles/hard/`), `Open file...`, `Blank grid...`, interactive cell editor (`Edit cells`, left/right click to cycle `. # 0–4`), `Save...`, algorithm selector (`Backtracking`, `GA`, `MA`), time limit, seed, and an expandable **GA / MA settings and weights** panel covering population size, parent selection, tournament size, crossover method/rate, mutation method/rate, survivor selection, elitism count, max generations, repair rate, max nodes, and error weights.
  - **Outputs:** Color-coded board canvas displaying bulbs, lit cells (yellow), unlit cells (red tint), conflicting bulbs (red halo), and violated numbers; status badge (`SOLVED`, `PROVEN_UNSOLVABLE`, `TIMEOUT`, `NOT_FOUND`), independent `Validated` flag, elapsed time, bulb count, full error breakdown, solver counters (`nodes`, `backtracks`, `generations`, `evaluations`), Light/Dark theme toggle, and a **Compare all** window showing a side-by-side table and convergence chart.

| System Architecture | Use Cases | Solve & Validate Sequence |
|---|---|---|
| ![Architecture](diagrams/01_system_architecture.png) | ![Use Cases](diagrams/02_use_case.png) | ![Sequence](diagrams/03_sequence_solve_validate.png) |

All modules are verified by an automated `pytest` suite (**611 passing tests** covering core logic, independent validation, all three solvers, GA/MA operator variants, CLI, and GUI helpers).

---

## 9. Experimental Setup, Results & Discussion

### 9.1 Overall Three-Algorithm Benchmark

**Main suite:** 43 solvable puzzles across `puzzles/generated/` (7×7, 10×10, 14×14), `puzzles/hard/` (10×10, 14×14), and `puzzles/public/` (5 published unique-solution puzzles), 3 runs per puzzle (`seeds 0..2`), **3 s time limit** per run (387 total runs; 0 errors).

| Size | Algorithm | Runs | Solved | Success | Mean time (s) | Mean time, solved (s) | Median evals | Median gens | Median nodes | Mean final error (unsolved) |
|---|---|---|---|---|---|---|---|---|---|---|
| **7×7** | Backtracking | 36 | 36 | **100%** | 0.00051 | 0.00051 | — | — | 5.5 | — |
| **7×7** | GA | 36 | 34 | 94% | 0.255 | 0.094 | 2,180 | 21.5 | — | 1.0 |
| **7×7** | MA | 36 | 36 | **100%** | 0.00491 | 0.00491 | 104 | 1 | — | — |
| **10×10** | Backtracking | 42 | 42 | **100%** | 0.00186 | 0.00186 | — | — | 8 | — |
| **10×10** | GA | 42 | 21 | 50% | 2.03 | 1.07 | 102,000 | 1,030 | — | 1.19 |
| **10×10** | MA | 42 | 42 | **100%** | 0.125 | 0.125 | 149 | 1 | — | — |
| **14×14** | Backtracking | 51 | 51 | **100%** | 0.00789 | 0.00789 | — | — | 16 | — |
| **14×14** | GA | 51 | 11 | 22% | 2.79 | 2.02 | 76,000 | 768 | — | 2.58 |
| **14×14** | MA | 51 | 46 | **90%** | 0.678 | 0.426 | 404 | 2 | — | 1.20 |

**Published unique-solution suite (`puzzles/public/`, 5 puzzles, 3 runs each, 5 s limit):**
- **Backtracking:** 100% solved across 7×7 (0.7 ms), 10×10 (0.9 ms), and 14×14 (2.3 ms).
- **GA:** 100% on 7×7 (0.16 s), 17% on 10×10 (4.87 s mean), 0% on 14×14 (mean error 3.33).
- **MA:** 100% on 7×7 (0.018 s), 100% on 10×10 (0.187 s, median 2 gens), and 50% on 14×14 (3/3 on `public_04_14x14` in 0.82 s; 0/3 within 5 s on the hardest `public_05_14x14`, reaching error 1.0).

**Unsolvable & degenerate edge cases (`puzzles/edge_cases/`, 1 s limit):**
- On the 4 solvable edge cases (1×1, 2×2 no-white, 3×3 all-white, 3×3 forced-four), all three solvers achieve 100% `SOLVED`.
- On the 3 unsolvable puzzles (`unsolvable_4_on_edge`, `unsolvable_one_vs_zero`, `unsolvable_unlightable_cell`), **Backtracking proves all 3 unsolvable (`PROVEN_UNSOLVABLE`) in ~0.1 ms (1 node)**, whereas GA and MA run until `TIMEOUT` because incomplete metaheuristics cannot certify unsatisfiability.

---

### 9.2 Parameter & Operator Analysis (One-Factor-at-a-Time Study)

Unless noted otherwise, each factor below was varied one-at-a-time on the first 8 puzzles of `puzzles/generated/7x7` with 3 runs each (`seeds 0..2`, 24 runs per setting, **1.5 s time limit**), where plain GA has a non-saturated baseline (92% solved, 2,020 median evals) so differences in both success rate and search effort are clearly visible. Local search (`repair_rate`) was also evaluated on 6 `10×10` puzzles (18 runs/setting, 2 s limit).

#### A. Effects of Parents' Selection Approaches

| Parent Selection | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| Tournament ($k=2$) | 21 | 88% | 3,800 | 0.330 |
| Tournament ($k=3$, default) | 22 | 92% | 2,020 | 0.222 |
| **Tournament ($k=5$)** | **24** | **100%** | **1,440** | 0.130 |
| Roulette wheel | 22 | 92% | 2,960 | 0.231 |
| **Rank-based** | **24** | **100%** | 3,170 | **0.091** |

**Analysis:** Increasing tournament selection pressure from $k=2$ to $k=5$ steadily reduced median evaluations from 3,800 to 1,440 and raised success from 88% to 100%, because Akari's error landscape rewards focusing recombination on near-feasible candidates. Roulette-wheel selection ($f = 1/(1+E_w)$) was weaker than $k=5$ tournament and rank-based selection: once most individuals reach small integer errors (e.g., 1–4), raw fitness ratios compress and selection pressure weakens. Linear rank selection avoids that scaling compression and achieved 100% success with the lowest mean wall-clock time (`0.091 s`).

#### B. Effects of Crossover Approaches (Method & Rate)

| Crossover Method | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| **One-point** | **24** | **100%** | **1,490** | **0.078** |
| Two-point (default) | 22 | 92% | 2,020 | 0.222 |
| Uniform | 22 | 92% | 2,550 | 0.194 |

| Crossover Rate | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| 0.0 (mutation only) | 23 | 96% | 3,700 | 0.212 |
| **0.4** | **24** | **100%** | 3,020 | 0.215 |
| 0.8 (default) | 22 | 92% | **2,020** | 0.222 |
| 1.0 | 21 | 88% | 2,220 | 0.308 |

**Analysis:** Because `eligible_cells` is ordered row-by-row, **one-point** and **two-point** crossover preserve contiguous horizontal board bands (and their local numbered-cell satisfaction patterns), outperforming **uniform** crossover (2,550 median evals), which mixes individual bits across rows and frequently introduces new line-of-sight conflicts. Varying crossover rate shows that moderate-to-high recombination (`0.4–0.8`) lowers evaluations compared to mutation-only (`0.0`, 3,700 evals), while forcing `1.0` slightly increases disruption (88% success).

#### C. Effects of Mutation Approaches (Method & Rate)

| Mutation Method | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| Bit-flip (default) | 22 | 92% | 2,020 | 0.222 |
| **Swap** | 22 | 92% | **1,870** | **0.192** |
| Inversion | 22 | 92% | 7,130 | 0.306 |

| Mutation Rate ($\times 1/|E|$) | Solved / 24 | Success | Median evals (solved) | Mean time (s) | Mean violations left |
|---|---|---|---|---|---|
| 0.5× | 20 | 83% | 2,610 | 0.329 | 1.0 |
| 1× (default) | 22 | 92% | **2,020** | 0.222 | 1.0 |
| **2×** | **24** | **100%** | 6,520 | **0.137** | — |
| 5× | 10 | 42% | 52,000 | 1.200 | 1.5 |

**Analysis:** **Bit-flip** and **swap** mutation required nearly 4× fewer evaluations than **inversion** (~1,900–2,000 vs. 7,130). Reversing an arbitrary sub-slice in inversion mutates many cells at once across multiple rows/columns, destroying valid partial placements. Swap mutation relocates a bulb without changing total bulb density, which works well once the population reaches near-correct bulb counts, though bit-flip remains more general because it can directly add or remove bulbs. For mutation rate, the classic sweet spot sits near `1×–2×` of $1/|E|$: too low (`0.5×`) causes premature stagnation (83%), while too high (`5×`) degenerates toward random search (42% solved, 52,000 evals).

#### D. Effects of Population Sizes

| Population Size | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| **20** | **24** | **100%** | 3,210 | **0.115** |
| 50 | 23 | 96% | 2,650 | 0.200 |
| 100 (default) | 22 | 92% | **2,020** | 0.222 |
| 200 | 22 | 92% | 3,610 | 0.193 |
| 400 | 23 | 96% | 4,900 | 0.224 |

**Analysis:** On 7×7 puzzles within a 1.5 s budget, smaller populations (`20–50`) complete many more generations (and stagnation restarts when trapped) per second, achieving 96–100% success. A population of `100` achieved the lowest median evaluations on solved runs (`2,020`), while larger populations (`200–400`) incur higher per-generation evaluation overhead (`3,610–4,900` evals) without improving solve rate on this grid size.

#### E. Effects of Local Search (MA Repair Rate)

| Repair Rate | 7×7 Success (24 runs) | 7×7 Median evals | 7×7 Mean time (s) | 10×10 Success (18 runs) | 10×10 Median evals | 10×10 Mean time (s) |
|---|---|---|---|---|---|---|
| 0.0 (plain GA) | 92% (22/24) | 2,020 | 0.222 | 67% (12/18) | 28,100 | 1.140 |
| 0.1 | **100%** (24/24) | 134 | 0.0052 | **100%** (18/18) | 272 | 0.0435 |
| 0.25 | **100%** (24/24) | 107 | 0.0047 | **100%** (18/18) | 171 | **0.0383** |
| 0.5 | **100%** (24/24) | 104 | 0.0054 | **100%** (18/18) | 147 | 0.0416 |
| 1.0 (default) | **100%** (24/24) | **103** | **0.0047** | **100%** (18/18) | **108** | 0.0404 |

**Analysis:** Local search is by far the highest-impact design choice in the entire study. Even applying Lamarckian repair to only **10% of offspring (`repair_rate = 0.1`)** lifts 10×10 success from 67% to 100%, cuts median evaluations by **~103×** (28,100 → 272), and cuts wall-clock time by **~26×** (1.14 s → 0.044 s). Increasing `repair_rate` from `0.1` to `1.0` further reduces evaluations from 272 to 108 with virtually identical wall-clock time (~0.04 s), because fewer generations are needed to offset the per-offspring repair cost.

#### F. Effects of Survivors' Selection Approaches & Elitism

| Survivor Selection | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| Generational (default) | 22 | 92% | 2,020 | 0.222 |
| $(\mu + \lambda)$ truncation | 23 | 96% | 1,550 | 0.188 |
| **Steady-state** | **24** | **100%** | **1,170** | **0.095** |

| Elitism Count (`elite_count`) | Solved / 24 | Success | Median evals (solved) | Mean time (s) |
|---|---|---|---|---|
| 0 (no elitism) | **24** | **100%** | 2,510 | **0.090** |
| 1 (default) | 22 | 92% | 2,020 | 0.222 |
| 2 | **24** | **100%** | 3,440 | 0.182 |
| 5 | 23 | 96% | **1,940** | 0.233 |
| 10 | **24** | **100%** | 2,340 | 0.117 |

**Analysis:** **Steady-state** survivor selection (replacing only the worst 20% each generation) achieved the best overall GA performance across all operator sweeps (**100% solved, 1,170 median evals, 0.095 s**), followed by $(\mu + \lambda)$ truncation (96%, 1,550 evals) and generational replacement (92%, 2,020 evals). Retaining the top 80% of the population across steps preserves diverse, partially solved board sub-regions while still allowing newly improved offspring to enter immediately. For elitism in generational GA, moderate elitism (`1–5`) lowered median evaluations on solved runs (down to `1,940` at `elite_count = 5`), whereas `elite_count = 0` avoided getting locked into a single local optimum on the two harder 7×7 seeds (still tracking global best externally and achieving 100% in 2,510 evals).

*(Note on fitness weights: emphasizing conflict or numbered-cell penalties `(1,3,1)` and `(1,1,3)` mildly improved 7×7 success to 96% over `(1,1,1)` at 92% and `(3,1,1)` at 88%, since conflicts and numbered clues are harder to fix once violated than unlit cells.)*

---

## 10. Conclusion & Limitations

- **Backtracking** with constraint propagation and MRV/tightest-slack ordering is the strongest exact solver for Akari: it solved 100% of all 43 benchmark puzzles in milliseconds and is the only method capable of certifying `PROVEN_UNSOLVABLE`.
- **Plain GA** demonstrates evolutionary progress on small boards (94% on 7×7) but degrades sharply as board size and constraint coupling grow (50% on 10×10, 22% on 14×14 within 3 s). Proper operator choices—especially stronger parent selection (Tournament $k=5$ or Rank), structure-preserving crossover (One-point), balanced mutation ($1\times$–$2\times$ bit-flip/swap), and overlapping survivor replacement (Steady-state or $\mu+\lambda$)—measurably improve GA efficiency.
- **Memetic Algorithm (MA)** closes most of the gap with exact search: Lamarckian domain-specific repair raises 10×10 success to 100% and 14×14 success to 90%, reducing required evaluations by over two orders of magnitude relative to plain GA. On the hardest unique-solution 14×14 puzzles (`public_05_14x14`), MA can still require longer time budgets than Backtracking because greedy local repair cannot look ahead across long deduction chains.

---

## 11. References

1. McPhail, B. (2005). *Light Up is NP-Complete*. Technical Report, Reed College.
2. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
3. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
4. Moscato, P. (1989). *On Evolution, Search, Optimization, Genetic Algorithms and Martial Arts: Towards Memetic Algorithms*. Caltech Concurrent Computation Program Report C3P 826.
5. Krasnogor, N., & Smith, J. (2005). A tutorial for competent memetic algorithms: Model, taxonomy, and design issues. *IEEE Transactions on Evolutionary Computation*, 9(5), 474–488.
6. Eiben, A. E., & Smith, J. E. (2015). *Introduction to Evolutionary Computing* (2nd ed.). Springer.
7. Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
8. Rossi, F., van Beek, P., & Walsh, T. (Eds.). (2006). *Handbook of Constraint Programming*. Elsevier.
9. Public Akari Benchmark Puzzle Sources (documented with full URLs and verification in [`puzzles/public/SOURCES.md`](../puzzles/public/SOURCES.md)): Nikoli / Otto Janko's *Rätsel & Puzzles* (`janko.at/Raetsel/Akari`), Wikipedia *Light Up (puzzle)*, and `puzzle-light-up.com`.
