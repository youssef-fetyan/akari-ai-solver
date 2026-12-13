# Public Akari (Light Up) Benchmark Puzzles

This directory contains 5 authentic, publicly available Akari (Light Up) puzzles across `7x7`, `10x10`, and `14x14` grids collected from reputable public puzzle archives. Every puzzle has been verified using `puzzle_engine.load_puzzle()`, `backtracking.solve_backtracking()`, and `validator.validate_solution()`, and checked for solution uniqueness via exhaustive backtracking search.

## Puzzle Sources & Verification

| File | Size | Difficulty | Public Source | URL / Identifier | Unique Solution | Published Solution Match | BT Nodes (Backtracks) | MA Generations (seeds 0–2, 10 s) |
|---|---|---|---|---|---|---|---|---|
| `public_01_7x7.txt` | 7x7 | hard | puzzle-light-up.com (7x7 Hard Light Up) | https://www.puzzle-light-up.com/?size=2 — Puzzle ID `#6,864,031` (task: `c2g1c2e2b1b2e1c0gBc`) | Yes (1) | N/A (interactive web puzzle) | 8 (2) | 1, 1, 1 (3/3 SOLVED) |
| `public_02_10x10.txt` | 10x10 | medium | Wikipedia — *Light Up (puzzle)* canonical example (`File:Lightup.PNG`) | https://en.wikipedia.org/wiki/Light_Up_(puzzle) · https://commons.wikimedia.org/wiki/File:Lightup.PNG | Yes (1) | Yes (`File:Lightup-solution.PNG`, 19 bulbs) | 5 (2) | 4, 3, 3 (3/3 SOLVED) |
| `public_03_10x10.txt` | 10x10 | medium | Otto Janko's *Rätsel & Puzzles* — Akari Nr. 1 (Author: Nikoli) | https://www.janko.at/Raetsel/Akari/001.a.htm | Yes (1) | Yes (`[solution]` block, 17 bulbs) | 1 (0) | 1, 1, 1 (3/3 SOLVED) |
| `public_04_14x14.txt` | 14x14 | hard | Otto Janko's *Rätsel & Puzzles* — Akari Nr. 188 (Author: Otto Janko) | https://www.janko.at/Raetsel/Akari/188.a.htm (`info: 2738-96-407174868792175-3-975`) | Yes (1) | Yes (`[solution]` block, 30 bulbs) | 8 (3) | 7, 7, 4 (3/3 SOLVED) |
| `public_05_14x14.txt` | 14x14 | hard | Otto Janko's *Rätsel & Puzzles* — Akari Nr. 190 (Author: Otto Janko) | https://www.janko.at/Raetsel/Akari/190.a.htm (`info: 2738-63-564439044656632-5-993`) | Yes (1) | Yes (`[solution]` block, 35 bulbs) | 30 (21) | 548 (TO), 541 (TO), 245 (1/3 SOLVED) |

## Notes

- All 5 puzzles are saved in the canonical `CONTRACTS.md` (C2) `.txt` format with `expected: solvable`.
- All 5 puzzles return `status == "SOLVED"` under `backtracking.solve_backtracking()` and `valid == True` under the independent `validator.validate_solution()`.
- Uniqueness was confirmed by exhaustive search (`_BacktrackingSolver` enumerating up to 2 distinct valid placements without hitting the time limit): every puzzle in this set has **exactly one** valid solution.
- Benchmark command:
  ```bash
  python -m akari --benchmark --puzzles puzzles/public --runs 3 --time-limit 10 --out results/public_puzzles.csv
  python scripts/summarize_results.py --csv results/public_puzzles.csv --out-dir results/public
  ```
