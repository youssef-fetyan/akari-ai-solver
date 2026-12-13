"""
test_phase2_core_cli.py
=======================
Focused unit tests for Phase 2:
  - Fast gene evaluator parity with puzzle_engine.evaluate() and GA fast/slow parity
  - puzzle_engine parser validation (expected header values, duplicate header keys)
  - SolverConfig strict bool and non-finite float rejection
  - Backtracking safety guards (_shortfall non-negativity, branch-cell guard, iterative DFS)
  - benchmark C5 PROVEN_UNSOLVABLE enforcement and CSV formula-injection sanitization
  - main.py CLI error handling and benchmark-only flag guard
  - summarize_results.py unknown-expected, SOLVER_ERROR tracking, print_table([]), numeric CSV
  - run_experiments.py summarise([]), recursive load_puzzles, atomic raw_runs.csv, --merge note
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari.solvers import backtracking as bt
from akari.evaluation import benchmark
from akari.solvers import genetic as ga
from akari import cli as main_mod
from akari.core import engine as puzzle_engine
import run_experiments
import summarize_results
from akari.core.engine import (
    PuzzleFormatError,
    _make_gene_evaluator,
    evaluate,
    genes_to_placement,
    load_puzzle,
    parse_puzzle,
)
from akari.core.types import (
    NOT_FOUND,
    PROVEN_UNSOLVABLE,
    SOLVED,
    SolverConfig,
    SolverResult,
)
from akari.core.validator import validate_solution

SAMPLE_EASY_TEXT = """name: sample_easy
difficulty: easy
expected: solvable

...1...
.#...0.
.......
1..#..1
.......
.0...#.
...1...
"""

SAMPLE_EASY_SOLUTION = {
    (0, 0), (0, 6), (1, 3), (2, 2), (3, 1),
    (3, 5), (4, 4), (5, 3), (6, 0), (6, 6),
}

FOURTEEN_BY_FOURTEEN_01 = (
    Path(__file__).resolve().parents[2] / "puzzles" / "generated" / "14x14" / "gen_14x14_01.txt"
)


# ---------------------------------------------------------------------------
# 1. Fast gene evaluator & puzzle_engine parser validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "puzzle_kind",
    ["sample", "14x14", "no_white", "unsolvable_zero_and_four"],
)
def test_fast_gene_evaluator_matches_engine_evaluate(puzzle_kind):
    if puzzle_kind == "sample":
        puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    elif puzzle_kind == "14x14":
        puzzle = load_puzzle(FOURTEEN_BY_FOURTEEN_01)
    elif puzzle_kind == "no_white":
        puzzle = parse_puzzle("##\n01")
    else:
        puzzle = parse_puzzle("0.4\n...\n.20")

    fast_eval = _make_gene_evaluator(puzzle)
    n = len(puzzle.eligible_cells)
    rng = random.Random(123)

    # Edge vectors (all-0, all-1) plus 100 random vectors
    vectors = [[0] * n, [1] * n]
    for _ in range(100):
        density = rng.uniform(0.0, 1.0)
        vectors.append([1 if rng.random() < density else 0 for _ in range(n)])

    for genes in vectors:
        expected = evaluate(puzzle, genes_to_placement(puzzle, genes))
        assert fast_eval(genes) == (
            expected.unlit,
            expected.conflicts,
            expected.deviation,
        )


def test_ga_fast_path_matches_slow_evaluate_path(monkeypatch):
    """GA using _make_gene_evaluator produces identical results to slow evaluate()."""
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    cfg = SolverConfig(
        time_limit=10.0,
        seed=7,
        population_size=20,
        max_generations=10,
        weights=(1.5, 2.0, 1.0),
        record_history=True,
    )

    fast_res = ga.solve_ga(puzzle, cfg)

    calls = []
    real_eval = puzzle_engine.evaluate

    def spy_eval(p, placement):
        calls.append(1)
        return real_eval(p, placement)

    monkeypatch.setattr(ga, "evaluate", spy_eval)
    slow_res = ga.solve_ga(puzzle, cfg)

    assert len(calls) == slow_res.evaluations
    assert fast_res.status == slow_res.status
    assert fast_res.placement == slow_res.placement
    assert (fast_res.unlit, fast_res.conflicts, fast_res.deviation) == (
        slow_res.unlit,
        slow_res.conflicts,
        slow_res.deviation,
    )
    assert fast_res.weighted_error == slow_res.weighted_error
    assert fast_res.generations == slow_res.generations
    assert fast_res.evaluations == slow_res.evaluations
    assert fast_res.history == slow_res.history


@pytest.mark.parametrize("bad_expected", ["maybe", "yes", "true", "SOLVABLE", "invalid"])
def test_parser_rejects_invalid_expected_header(bad_expected):
    text = f"name: test\nexpected: {bad_expected}\n\n...\n"
    with pytest.raises(PuzzleFormatError, match="Invalid expected"):
        parse_puzzle(text)


@pytest.mark.parametrize("good_expected", ["solvable", "unsolvable", "unknown"])
def test_parser_accepts_valid_expected_headers(good_expected):
    text = f"name: test\nexpected: {good_expected}\n\n...\n"
    puzzle = parse_puzzle(text)
    assert puzzle.expected == good_expected


@pytest.mark.parametrize(
    "dup_header",
    [
        "name: first\nname: second\n\n...\n",
        "name: first\nName: second\n\n...\n",
        "difficulty: easy\ndifficulty: hard\n\n...\n",
        "expected: solvable\nexpected: unsolvable\n\n...\n",
    ],
)
def test_parser_rejects_duplicate_header_keys(dup_header):
    with pytest.raises(PuzzleFormatError, match="Duplicate header key"):
        parse_puzzle(dup_header)


# ---------------------------------------------------------------------------
# 2. SolverConfig bool & non-finite float rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_limit": True},
        {"time_limit": False},
        {"time_limit": float("inf")},
        {"time_limit": float("-inf")},
        {"time_limit": float("nan")},
        {"time_limit": 1.0, "seed": True},
        {"time_limit": 1.0, "seed": False},
        {"time_limit": 1.0, "population_size": True},
        {"time_limit": 1.0, "max_generations": True},
        {"time_limit": 1.0, "max_nodes": True},
        {"time_limit": 1.0, "weights": (True, 1, 1)},
        {"time_limit": 1.0, "weights": (1, False, 1)},
        {"time_limit": 1.0, "weights": (float("inf"), 1, 1)},
        {"time_limit": 1.0, "weights": (1, float("-inf"), 1)},
        {"time_limit": 1.0, "weights": (1, 1, float("nan"))},
        {"time_limit": 1.0, "crossover_rate": True},
        {"time_limit": 1.0, "crossover_rate": float("inf")},
        {"time_limit": 1.0, "mutation_rate": False},
        {"time_limit": 1.0, "mutation_rate": float("inf")},
        {"time_limit": 1.0, "mutation_rate": float("nan")},
        {"time_limit": 1.0, "repair_rate": True},
        {"time_limit": 1.0, "repair_rate": float("inf")},
        {"time_limit": 1.0, "repair_rate": float("nan")},
    ],
)
def test_solver_config_rejects_bools_and_non_finite_floats(kwargs):
    with pytest.raises(ValueError):
        SolverConfig(**kwargs)


# ---------------------------------------------------------------------------
# 3. Backtracking safety guards
# ---------------------------------------------------------------------------


def test_bt_place_bulb_shortfall_never_drifts_negative_on_overflow():
    """Placing more bulbs than a numbered cell requires must not make _shortfall < 0."""
    # Central '1' with four orthogonal white neighbours; place two non-conflicting neighbours.
    puzzle = parse_puzzle("#.#\n.1.\n#.#")
    solver = bt._BacktrackingSolver(puzzle, SolverConfig(time_limit=5.0))
    assert solver._shortfall == 1

    # (0, 1) and (2, 1) are separated by the '1' at (1, 1), so they don't see each other.
    w_top = puzzle.white_cells.index((0, 1))
    w_bot = puzzle.white_cells.index((2, 1))

    assert solver._place_bulb(w_top) is True
    assert solver._shortfall == 0

    mark = len(solver._trail)
    # Second bulb overflows '1' (placed=2 > required=1): must return False and keep shortfall >= 0.
    assert solver._place_bulb(w_bot) is False
    assert solver._shortfall == 0

    # Undoing the overflow bulb must keep shortfall at 0 (not wrongly increment to 1).
    solver._undo(mark)
    assert solver._shortfall == 0

    # Undoing the first bulb restores shortfall to 1.
    solver._undo(0)
    assert solver._shortfall == 1


def test_bt_select_branch_cell_guards_against_negative_index():
    """Corrupted solver state must raise RuntimeError instead of silently returning -1."""
    puzzle = parse_puzzle(".1.")
    solver = bt._BacktrackingSolver(puzzle, SolverConfig(time_limit=5.0))
    # Rule out both white cells artificially without updating _shortfall
    for idx in range(len(solver._cell_state)):
        solver._cell_state[idx] = bt._CellState.RULED_OUT
    with pytest.raises(RuntimeError, match="Backtracking invariant violation"):
        solver._select_branch_cell()

    # Now zero shortfall while leaving an unlit cell with no undecided illuminators
    solver._shortfall = 0
    with pytest.raises(RuntimeError, match="Backtracking invariant violation"):
        solver._select_branch_cell()


def test_bt_iterative_search_avoids_recursion_error_on_deep_board():
    """Iterative DFS solves a deep-branching board even with a low Python recursion limit."""
    # Construct 35 independent 2x2 white blocks separated by '#' walls:
    # each block requires a branching choice, producing depth >= 35 > recursion limit slack.
    block_rows = []
    for _ in range(35):
        block_rows.append("..#..#..")
        block_rows.append("..#..#..")
        block_rows.append("########")
    puzzle = parse_puzzle("\n".join(block_rows))

    old_limit = sys.getrecursionlimit()
    try:
        # Low enough that a recursive _search at depth > 60 would fail with RecursionError
        sys.setrecursionlimit(max(old_limit, 1000))
        result = bt.solve_backtracking(puzzle, SolverConfig(time_limit=5.0))
        assert result.status == SOLVED
        assert validate_solution(puzzle, result.placement).valid
    finally:
        sys.setrecursionlimit(old_limit)

    # Also verify under a tight recursion limit directly
    small_deep = parse_puzzle("\n".join(["..#..", "..#..", "#####"] * 15))
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(50)
        result = bt.solve_backtracking(small_deep, SolverConfig(time_limit=5.0))
        assert result.status == SOLVED
        assert validate_solution(small_deep, result.placement).valid
    finally:
        sys.setrecursionlimit(old_limit)


# ---------------------------------------------------------------------------
# 4. benchmark.py C5 enforcement & CSV formula sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alg_name", ["GA", "MA", "CustomHeuristic"])
def test_benchmark_run_one_downgrades_non_backtracking_proven_unsolvable(
    monkeypatch, alg_name
):
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)

    def bogus_solver(p, cfg):
        return SolverResult(
            algorithm=alg_name,
            puzzle=p.name,
            seed=cfg.seed,
            status=PROVEN_UNSOLVABLE,
            placement=set(),
        )

    monkeypatch.setattr(benchmark, "ALGORITHMS", {alg_name: bogus_solver})
    result = benchmark.run_one(puzzle, alg_name, SolverConfig(time_limit=2.0, seed=0))

    assert result.status == NOT_FOUND
    assert "PROVEN_UNSOLVABLE" in result.message
    assert "Backtracking" in result.message


@pytest.mark.parametrize("dangerous_name", ["=1+1", "+SUM(A1)", "-2+3", "@cmd", " =HYPERLINK()"])
def test_benchmark_csv_sanitizes_formula_injection(monkeypatch, tmp_path, dangerous_name):
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "evil.txt").write_text(
        f"name: {dangerous_name}\ndifficulty: +hard\nexpected: solvable\n\n...\n",
        encoding="utf-8",
    )

    def ok_solver(p, cfg):
        return SolverResult(
            algorithm="GA",
            puzzle=p.name,
            seed=cfg.seed,
            status=SOLVED,
            placement={(0, 1)},
        )

    def crash_solver(p, cfg):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        benchmark,
        "ALGORITHMS",
        {"GA": ok_solver, "MA": crash_solver},
    )
    out = tmp_path / "bench.csv"
    benchmark.run_benchmark(
        puzzles_folder=puzzles,
        algorithms=["GA", "MA"],
        config=SolverConfig(time_limit=2.0),
        runs=1,
        output_path=out,
    )

    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == benchmark.CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 2
    for row in rows:
        assert row["puzzle"].startswith("'")
        assert row["difficulty"].startswith("'")


# ---------------------------------------------------------------------------
# 5. main.py CLI error handling & benchmark-only flag guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["--benchmark", "--runs", "0"],
        ["--benchmark", "--time-limit", "-1"],
        ["--benchmark", "--time-limit", "inf"],
        ["--benchmark", "--weights", "-1", "1", "1"],
        ["--benchmark", "--crossover-rate", "1.5"],
        ["--benchmark", "--mutation-rate", "nan"],
        ["--benchmark", "--repair-rate", "-0.1"],
        ["--benchmark", "--population-size", "0"],
    ],
)
def test_main_invalid_config_exits_cleanly_via_parser_error(argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_mod.main(argv)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err.lower()


@pytest.mark.parametrize(
    "argv",
    [
        ["--runs", "3"],
        ["--time-limit=5"],
        ["--puzzles", "puzzles/generated/7x7"],
        ["--algorithms", "GA"],
        ["--weights", "2", "1", "1"],
    ],
)
def test_main_rejects_benchmark_flags_without_benchmark(argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_mod.main(argv)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "--benchmark" in err


# ---------------------------------------------------------------------------
# 6. summarize_results.py fixes
# ---------------------------------------------------------------------------


def _bench_row(**overrides):
    row = {
        "puzzle": "p1",
        "size": "7x7",
        "difficulty": "easy",
        "expected status": "solvable",
        "algorithm": "GA",
        "seed": "0",
        "status": "SOLVED",
        "validated": "True",
        "elapsed seconds": "0.500000",
        "bulbs": "5",
        "weighted error": "0.0",
        "unlit": "0",
        "conflicts": "0",
        "deviation": "0",
        "generations": "10",
        "evaluations": "1000",
        "nodes": "0",
        "backtracks": "0",
    }
    row.update(overrides)
    return row


def test_summarize_unknown_expected_and_solver_error_handling():
    rows = [
        _bench_row(
            **{
                "expected status": "unknown",
                "status": "SOLVED",
                "validated": "True",
                "elapsed seconds": "0.25",
            }
        ),
        _bench_row(
            **{
                "expected status": "solvable",
                "status": "SOLVED",
                "validated": "True",
                "elapsed seconds": "0.20",
                "evaluations": "500",
                "generations": "5",
                "weighted error": "0.0",
            }
        ),
        _bench_row(
            **{
                "expected status": "solvable",
                "status": "TIMEOUT",
                "validated": "False",
                "elapsed seconds": "1.00",
                "evaluations": "2000",
                "generations": "20",
                "weighted error": "3.0",
            }
        ),
        _bench_row(
            **{
                "expected status": "solvable",
                "status": "SOLVER_ERROR",
                "validated": "False",
                "elapsed seconds": "99.00",
                "evaluations": "",
                "generations": "",
                "weighted error": "",
            }
        ),
    ]

    summary = summarize_results.summarize(rows)
    by_expected = {r["expected"]: r for r in summary}

    # Unknown expected must NOT be treated as solvable
    assert by_expected["unknown"]["success"] is None
    assert by_expected["unknown"]["solved"] == 1

    # SOLVER_ERROR must be counted in errors and excluded from mean_time / unsolved error
    solv = by_expected["solvable"]
    assert solv["runs"] == 3
    assert solv["solved"] == 1
    assert solv["timeout"] == 1
    assert solv["errors"] == 1
    assert solv["success"] == pytest.approx(1 / 3)
    assert solv["mean_time"] == pytest.approx(0.60)  # excludes the 99.0s crash
    assert solv["mean_error_unsolved"] == pytest.approx(3.0)


def test_summarize_print_table_empty_and_numeric_csv(tmp_path, capsys):
    # Must not raise TypeError on empty summary
    summarize_results.print_table([])
    out = capsys.readouterr().out
    assert "Size" in out and "Errors" in out

    rows = [
        _bench_row(
            **{
                "expected status": "solvable",
                "status": "SOLVED",
                "validated": "True",
                "elapsed seconds": "0.125000",
                "evaluations": "185000",
                "generations": "1850",
            }
        ),
        _bench_row(
            **{
                "expected status": "unknown",
                "status": "NOT_FOUND",
                "validated": "False",
                "elapsed seconds": "1.500000",
                "evaluations": "120000",
                "generations": "1200",
                "weighted error": "4.0",
            }
        ),
    ]
    summary = summarize_results.summarize(rows)
    csv_path, md_path = summarize_results.write_summary_files(summary, tmp_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))

    solv_csv = next(r for r in csv_rows if r["Expected"] == "solvable")
    unk_csv = next(r for r in csv_rows if r["Expected"] == "unknown")

    # Machine-readable numeric CSV (no "%", no "-", no forced scientific formatting)
    assert float(solv_csv["Success"]) == pytest.approx(1.0)
    assert float(solv_csv["Median evals"]) == pytest.approx(185000.0)
    assert solv_csv["Mean final error (unsolved)"] == ""
    assert unk_csv["Success"] == ""
    assert float(unk_csv["Mean final error (unsolved)"]) == pytest.approx(4.0)

    # Human-formatted Markdown keeps "%" and "-"
    md_text = md_path.read_text(encoding="utf-8")
    assert "100%" in md_text
    assert "| - |" in md_text


# ---------------------------------------------------------------------------
# 7. run_experiments.py fixes
# ---------------------------------------------------------------------------


def test_run_experiments_summarise_empty_and_cells():
    stats = run_experiments.summarise([])
    assert stats == {
        "runs": 0,
        "solved": 0,
        "success": None,
        "median_evals": None,
        "mean_time": None,
        "mean_violations": None,
    }
    cells = run_experiments._cells("empty", stats)
    assert cells == ["empty", "0", "0", "-", "-", "-", "-"]


def test_run_experiments_load_puzzles_is_recursive(tmp_path):
    nested = tmp_path / "puzzles" / "sub" / "deep"
    nested.mkdir(parents=True)
    (tmp_path / "puzzles" / "top.txt").write_text("name: top\n\n...\n", encoding="utf-8")
    (nested / "inner.txt").write_text("name: inner\n\n.#.\n", encoding="utf-8")

    loaded = run_experiments.load_puzzles(tmp_path / "puzzles", limit=None)
    assert {p.name for p in loaded} == {"top", "inner"}


def test_run_experiments_atomic_raw_runs_and_merge_note(monkeypatch, tmp_path):
    puzzles_dir = tmp_path / "puzzles" / "nested"
    puzzles_dir.mkdir(parents=True)
    (puzzles_dir / "tiny.txt").write_text(
        "name: tiny\ndifficulty: easy\nexpected: solvable\n\n...\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "exp_out"

    # First run: crossover only
    rc1 = run_experiments.main([
        "--only", "crossover",
        "--puzzles", str(tmp_path / "puzzles"),
        "--runs", "1",
        "--seed", "0",
        "--time-limit", "0.5",
        "--out-dir", str(out_dir),
    ])
    assert rc1 == 0
    raw_path = out_dir / "raw_runs.csv"
    original_raw = raw_path.read_text(encoding="utf-8")

    # Simulate an error mid-run during --merge: original raw_runs.csv must remain intact!
    def boom(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(run_experiments, "run_setting", boom)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_experiments.main([
            "--only", "weights",
            "--merge",
            "--puzzles", str(tmp_path / "puzzles"),
            "--runs", "1",
            "--seed", "10",
            "--time-limit", "0.5",
            "--out-dir", str(out_dir),
        ])
    assert raw_path.read_text(encoding="utf-8") == original_raw
    assert not list(out_dir.glob("raw_runs.*.tmp"))

    # Now restore run_setting and complete a real --merge run with different seed
    monkeypatch.undo()
    rc2 = run_experiments.main([
        "--only", "weights",
        "--merge",
        "--puzzles", str(tmp_path / "puzzles"),
        "--runs", "1",
        "--seed", "10",
        "--time-limit", "0.5",
        "--out-dir", str(out_dir),
    ])
    assert rc2 == 0
    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Merged summary (--merge)" in md_text
    assert "mixed settings" in md_text
    assert "GA crossover rate" in md_text
    assert "GA fitness weights" in md_text
