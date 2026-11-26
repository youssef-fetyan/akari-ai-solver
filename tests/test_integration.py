"""
test_integration.py
===================
Purpose: End-to-end checks through benchmark.run_one and run_benchmark.
Owner: Maya
Imports / dependencies: pytest, puzzle_engine, solver_types, benchmark.

Test areas:
    - run_one runs solvers and the returned solutions are checked with the
      independent validator (validated never comes from the solver's claim)
    - A small batch run writes a CSV with exactly the agreed columns
    - Error handling: bad puzzle files, missing/broken solvers, failed evaluate
    - (GUI is covered by a manual smoke checklist, not automated tests)
"""
import csv
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmark
from benchmark import (
    ALGORITHMS, SolverLoadError, SolverUnavailableError, run_benchmark, run_one,
)
from puzzle_engine import evaluate, parse_puzzle
from solver_types import NOT_FOUND, SOLVED, SolverConfig, SolverResult
from validator import validate_solution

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

# Agreed CSV columns (CONTRACTS.md C8), written out literally on purpose.
EXPECTED_COLUMNS = [
    "puzzle", "size", "difficulty", "expected status", "algorithm", "seed",
    "status", "validated", "elapsed seconds", "bulbs", "weighted error",
    "unlit", "conflicts", "deviation", "generations", "evaluations",
    "nodes", "backtracks",
]


@pytest.fixture
def sample_puzzle():
    return parse_puzzle(SAMPLE_EASY_TEXT)


def _fake_solver(label, placement, status=SOLVED, seen_configs=None):
    def solve(puzzle, config):
        if seen_configs is not None:
            seen_configs.append(config)
        return SolverResult(
            algorithm=label,
            puzzle=puzzle.name,
            seed=config.seed,
            status=status,
            placement=set(placement),
        )
    return solve


def test_run_one_validates_returned_solutions(monkeypatch, sample_puzzle):
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Honest": _fake_solver("Honest", SAMPLE_EASY_SOLUTION),
        # Claims SOLVED with an empty placement: run_one must not believe it.
        "Liar": _fake_solver("Liar", set()),
    })
    config = SolverConfig(time_limit=5.0, seed=1)

    honest = run_one(sample_puzzle, "Honest", config)
    assert honest.status == SOLVED
    assert honest.validated is True
    assert honest.elapsed_seconds >= 0
    assert validate_solution(sample_puzzle, honest.placement).valid
    assert (honest.unlit, honest.conflicts, honest.deviation) == (0, 0, 0)

    liar = run_one(sample_puzzle, "Liar", config)
    assert liar.validated is False
    assert liar.status == NOT_FOUND
    assert "validation failed" in liar.message
    assert not validate_solution(sample_puzzle, liar.placement).valid
    assert liar.unlit == len(sample_puzzle.white_cells)


def test_run_one_with_real_solvers_matches_independent_validator():
    puzzle = parse_puzzle("...")
    config = SolverConfig(time_limit=2.0, seed=0)
    available = [name for name in ALGORITHMS if benchmark.is_available(name)]
    if not available:
        pytest.skip("No real solver implemented yet.")
    for name in available:
        result = run_one(puzzle, name, config)
        independent = validate_solution(puzzle, result.placement)
        assert result.validated == independent.valid
        if result.status == SOLVED:
            assert independent.valid


def test_run_benchmark_writes_agreed_columns(monkeypatch, tmp_path):
    puzzles = tmp_path / "puzzles" / "7x7"
    puzzles.mkdir(parents=True)
    (puzzles / "sample_easy.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Backtracking": _fake_solver("Backtracking", SAMPLE_EASY_SOLUTION),
        "GA": _fake_solver("GA", set()),
    })
    out = tmp_path / "nested" / "results.csv"

    returned = run_benchmark(
        puzzles_folder=tmp_path / "puzzles",
        algorithms=["Backtracking", "GA"],
        config=SolverConfig(time_limit=5.0),
        runs=2,
        base_seed=10,
        output_path=out,
    )

    assert returned == out
    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)
    assert len(rows) == 4  # 1 puzzle x 2 algorithms x 2 runs
    assert [r["seed"] for r in rows] == ["10", "11", "10", "11"]
    assert rows[0]["algorithm"] == "Backtracking"
    assert rows[0]["validated"] == "True"
    assert rows[0]["size"] == "7x7"
    assert rows[2]["validated"] == "False"


SAMPLE_EASY_TEXT_NO_NAME = """\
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


def test_run_benchmark_skips_bad_files_and_preserves_config(
    monkeypatch, tmp_path, caplog
):
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    # Write puzzle WITHOUT a name header so load_puzzle falls back to the file stem "good".
    (puzzles / "good.txt").write_text(SAMPLE_EASY_TEXT_NO_NAME, encoding="utf-8")
    (puzzles / "bad.txt").write_text("name: x\n\n..\n.\n", encoding="utf-8")
    seen = []
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION, seen_configs=seen),
    })
    base = SolverConfig(
        time_limit=3.0, population_size=7, crossover_rate=0.5,
        mutation_rate=0.1, max_generations=9, weights=(2, 3, 4),
        repair_rate=0.25, max_nodes=99, record_history=True,
    )

    with caplog.at_level(logging.WARNING, logger="benchmark"):
        out = run_benchmark(
            puzzles_folder=puzzles, config=base, base_seed=5,
            output_path=tmp_path / "out.csv",
        )

    assert "bad.txt" in caplog.text
    rows = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert [r["puzzle"] for r in rows] == ["good"]
    assert len(seen) == 1
    used = seen[0]
    assert used.seed == 5
    for name in ("time_limit", "population_size", "crossover_rate",
                 "mutation_rate", "max_generations", "weights",
                 "repair_rate", "max_nodes", "record_history"):
        assert getattr(used, name) == getattr(base, name)


def test_run_benchmark_default_output_is_in_results_dir(
    monkeypatch, tmp_path
):
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "good.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION),
    })
    monkeypatch.chdir(tmp_path)  # no results/ directory exists yet

    out = run_benchmark(puzzles_folder=puzzles, config=SolverConfig(time_limit=1.0))

    assert out == Path("results") / "benchmark_results.csv"
    assert (tmp_path / "results" / "benchmark_results.csv").is_file()


def test_missing_solver_is_distinct_from_solver_failure(
    monkeypatch, tmp_path, sample_puzzle, caplog
):
    missing = benchmark._load_solver("no_such_solver_module_xyz", "solve", "Ghost")
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Ghost": missing,
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION),
    })
    config = SolverConfig(time_limit=1.0)

    assert not benchmark.is_available("Ghost")
    assert benchmark.is_available("GA")
    with pytest.raises(SolverUnavailableError):
        run_one(sample_puzzle, "Ghost", config)

    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "good.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="benchmark"):
        out = run_benchmark(puzzles_folder=puzzles, config=config,
                            output_path=tmp_path / "o.csv")
    assert "Ghost" in caplog.text
    rows = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert {r["algorithm"] for r in rows} == {"GA"}


def test_real_import_errors_and_missing_functions_are_not_swallowed(
    monkeypatch, tmp_path, sample_puzzle, caplog
):
    (tmp_path / "broken_solver_mod_abc.py").write_text(
        "import definitely_not_installed_pkg_abc\n", encoding="utf-8"
    )
    (tmp_path / "stub_solver_mod_abc.py").write_text(
        '"""stub"""\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = SolverConfig(time_limit=1.0)

    broken = benchmark._load_solver("broken_solver_mod_abc", "solve", "Broken")
    with pytest.raises(SolverLoadError) as info:
        broken(sample_puzzle, config)
    assert isinstance(info.value.__cause__, ImportError)

    stub = benchmark._load_solver("stub_solver_mod_abc", "solve", "Stub")
    with pytest.raises(SolverUnavailableError, match="no function"):
        stub(sample_puzzle, config)

    monkeypatch.setattr(benchmark, "ALGORITHMS", {"Broken": broken})
    with caplog.at_level(logging.ERROR, logger="benchmark"):
        with pytest.raises(SolverLoadError):
            run_benchmark(puzzles_folder=tmp_path, algorithms=["Broken"],
                          config=config, output_path=tmp_path / "o.csv")
    assert "Failed to load Broken" in caplog.text


def test_failed_evaluation_is_not_reported_as_zero_errors(
    monkeypatch, sample_puzzle
):
    # (1, 1) is a '#' cell, so evaluate() raises ValueError for this placement.
    with pytest.raises(ValueError):
        evaluate(sample_puzzle, {(1, 1)})
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Bad": _fake_solver("Bad", {(1, 1)}),
    })

    result = run_one(sample_puzzle, "Bad", SolverConfig(time_limit=1.0))

    assert result.unlit is None
    assert result.conflicts is None
    assert result.deviation is None
    assert result.validated is False
    assert result.status == NOT_FOUND
    assert "could not be evaluated" in result.message


# ---------------------------------------------------------------------------
# T-2 / C-1: Unexpected solver exception inside run_benchmark
# ---------------------------------------------------------------------------

def test_solver_crash_does_not_abort_benchmark(monkeypatch, tmp_path, caplog):
    """A solver that raises RuntimeError must not abort the whole benchmark.

    The failing run should write a SOLVER_ERROR sentinel row and the
    benchmark should continue with subsequent runs and puzzles.
    """
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "p.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")

    call_count = 0

    def crashy_solver(puzzle, config):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("simulated solver crash")
        return SolverResult(
            algorithm="CrashGA",
            puzzle=puzzle.name,
            seed=config.seed,
            status=SOLVED,
            placement=set(SAMPLE_EASY_SOLUTION),
        )

    monkeypatch.setattr(benchmark, "ALGORITHMS", {"CrashGA": crashy_solver})
    out = tmp_path / "out.csv"

    with caplog.at_level(logging.ERROR, logger="benchmark"):
        returned = run_benchmark(
            puzzles_folder=puzzles,
            algorithms=["CrashGA"],
            config=SolverConfig(time_limit=1.0),
            runs=2,
            base_seed=0,
            output_path=out,
        )

    assert returned == out
    rows = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    # run 0 → crash sentinel, run 1 → real result
    assert len(rows) == 2
    assert rows[0]["status"] == "SOLVER_ERROR"
    assert rows[0]["validated"] == "False"
    assert float(rows[0]["elapsed seconds"]) >= 0.0
    assert rows[1]["status"] == SOLVED
    # Error was logged at ERROR level
    assert "crashed" in caplog.text.lower() or "simulated solver crash" in caplog.text


# ---------------------------------------------------------------------------
# T-3 / C-2: weighted_error is correctly computed in run_one
# ---------------------------------------------------------------------------

def test_run_one_computes_weighted_error_for_valid_solution(
    monkeypatch, sample_puzzle
):
    """run_one must set weighted_error from config.weights for a valid result."""
    weights = (2.0, 3.0, 4.0)
    config = SolverConfig(time_limit=5.0, seed=1, weights=weights)
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION),
    })

    result = run_one(sample_puzzle, "GA", config)

    # Known solution → all zero errors, so weighted_error = 0.0
    assert result.weighted_error == 0.0
    assert result.unlit == 0
    assert result.conflicts == 0
    assert result.deviation == 0


def test_run_one_weighted_error_matches_manual_calculation(
    monkeypatch, sample_puzzle
):
    """weighted_error must equal w[0]*unlit + w[1]*conflicts + w[2]*deviation."""
    # Place a single bulb that is valid position but leaves many cells unlit.
    partial_placement = {(0, 0)}
    weights = (1.0, 2.0, 3.0)
    config = SolverConfig(time_limit=5.0, seed=0, weights=weights)
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "GA": _fake_solver("GA", partial_placement, status=NOT_FOUND),
    })

    result = run_one(sample_puzzle, "GA", config)

    expected = (
        weights[0] * result.unlit
        + weights[1] * result.conflicts
        + weights[2] * result.deviation
    )
    assert result.weighted_error == expected
    # Partial placement → non-zero weighted error
    assert result.weighted_error > 0


def test_run_one_weighted_error_none_when_evaluate_fails(
    monkeypatch, sample_puzzle
):
    """weighted_error must be None when evaluate() fails (not 0.0)."""
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Bad": _fake_solver("Bad", {(1, 1)}),  # (1,1) is '#' — evaluate raises
    })

    result = run_one(sample_puzzle, "Bad", SolverConfig(time_limit=1.0))

    assert result.weighted_error is None


def test_run_one_weighted_error_for_ma_and_none_for_backtracking(
    monkeypatch, sample_puzzle
):
    """weighted_error is computed for GA/MA and remains None for Backtracking."""
    partial_placement = {(0, 0)}
    weights = (1.5, 2.0, 3.5)
    config = SolverConfig(time_limit=5.0, seed=0, weights=weights)
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "MA": _fake_solver("MA", partial_placement, status=NOT_FOUND),
        "Backtracking": _fake_solver(
            "Backtracking", partial_placement, status=NOT_FOUND
        ),
    })

    ma_res = run_one(sample_puzzle, "MA", config)
    bt_res = run_one(sample_puzzle, "Backtracking", config)

    expected = (
        weights[0] * ma_res.unlit
        + weights[1] * ma_res.conflicts
        + weights[2] * ma_res.deviation
    )
    assert ma_res.weighted_error == expected
    assert ma_res.weighted_error > 0
    assert bt_res.weighted_error is None
    assert bt_res.unlit == ma_res.unlit
    assert bt_res.conflicts == ma_res.conflicts
    assert bt_res.deviation == ma_res.deviation


def test_run_benchmark_csv_weighted_error_populated(monkeypatch, tmp_path):
    """weighted error column in CSV is numeric for GA/MA and empty for Backtracking."""
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "p.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "Backtracking": _fake_solver("Backtracking", SAMPLE_EASY_SOLUTION),
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION),
        "MA": _fake_solver("MA", {(0, 0)}, status=NOT_FOUND),
    })
    out = tmp_path / "out.csv"

    run_benchmark(
        puzzles_folder=puzzles,
        config=SolverConfig(time_limit=1.0, weights=(1.0, 2.0, 3.0)),
        output_path=out,
    )

    rows = {
        r["algorithm"]: r
        for r in csv.DictReader(out.open(newline="", encoding="utf-8"))
    }
    assert rows["Backtracking"]["weighted error"] == ""
    assert float(rows["GA"]["weighted error"]) == 0.0
    assert float(rows["MA"]["weighted error"]) > 0.0


# ---------------------------------------------------------------------------
# T-4: PROVEN_UNSOLVABLE status does not trigger the validation override
# ---------------------------------------------------------------------------

def test_proven_unsolvable_is_not_overridden_by_validation(
    monkeypatch, sample_puzzle
):
    """PROVEN_UNSOLVABLE with empty placement must stay PROVEN_UNSOLVABLE.

    run_one must only override SOLVED → NOT_FOUND, never other statuses.
    """
    from solver_types import PROVEN_UNSOLVABLE
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "BT": _fake_solver("BT", set(), status=PROVEN_UNSOLVABLE),
    })

    result = run_one(sample_puzzle, "BT", SolverConfig(time_limit=1.0))

    assert result.status == PROVEN_UNSOLVABLE
    # validated is set by the independent validator (empty → invalid → False)
    assert result.validated is False
    # But the status must NOT have been overridden to NOT_FOUND
    assert result.status != NOT_FOUND


# ---------------------------------------------------------------------------
# T-1 / I-5: Empty puzzle folder produces a warning and header-only CSV
# ---------------------------------------------------------------------------

def test_run_benchmark_empty_folder_warns_and_writes_header_only(
    monkeypatch, tmp_path, caplog
):
    """An empty puzzle folder must log a warning and produce a header-only CSV."""
    empty = tmp_path / "empty_puzzles"
    empty.mkdir()
    monkeypatch.setattr(benchmark, "ALGORITHMS", {
        "GA": _fake_solver("GA", SAMPLE_EASY_SOLUTION),
    })
    out = tmp_path / "out.csv"

    with caplog.at_level(logging.WARNING, logger="benchmark"):
        returned = run_benchmark(
            puzzles_folder=empty,
            config=SolverConfig(time_limit=1.0),
            output_path=out,
        )

    assert returned == out
    # Warning logged
    assert "No .txt puzzle files" in caplog.text
    # CSV written with header only — zero data rows
    rows = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert rows == []


# ---------------------------------------------------------------------------
# T-5: run_benchmark rejects runs=0
# ---------------------------------------------------------------------------

def test_run_benchmark_rejects_zero_runs(tmp_path):
    """run_benchmark must raise ValueError when runs < 1."""
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    with pytest.raises(ValueError, match="runs must be at least 1"):
        run_benchmark(
            puzzles_folder=puzzles,
            config=SolverConfig(time_limit=1.0),
            runs=0,
            output_path=tmp_path / "out.csv",
        )


# ---------------------------------------------------------------------------
# T-6 / C-3: Seed reproducibility — config.seed fallback when base_seed omitted
# ---------------------------------------------------------------------------

def test_run_benchmark_seed_fallback_to_config_seed(monkeypatch, tmp_path):
    """When base_seed is not given, run_benchmark must use config.seed as the
    base so that callers who set config.seed get reproducible results."""
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "p.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")

    seen_seeds: list[int] = []

    def recording_solver(puzzle, config):
        seen_seeds.append(config.seed)
        return SolverResult(
            algorithm="Rec",
            puzzle=puzzle.name,
            seed=config.seed,
            status=SOLVED,
            placement=set(SAMPLE_EASY_SOLUTION),
        )

    monkeypatch.setattr(benchmark, "ALGORITHMS", {"Rec": recording_solver})

    # Pass seed via config only (no explicit base_seed)
    run_benchmark(
        puzzles_folder=puzzles,
        algorithms=["Rec"],
        config=SolverConfig(time_limit=1.0, seed=99),
        runs=3,
        # base_seed deliberately omitted
        output_path=tmp_path / "out.csv",
    )

    # Seeds should be 99+0, 99+1, 99+2
    assert seen_seeds == [99, 100, 101]


def test_run_benchmark_explicit_base_seed_overrides_config_seed(
    monkeypatch, tmp_path
):
    """An explicit base_seed must take priority over config.seed."""
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    (puzzles / "p.txt").write_text(SAMPLE_EASY_TEXT, encoding="utf-8")

    seen_seeds: list[int] = []

    def recording_solver(puzzle, config):
        seen_seeds.append(config.seed)
        return SolverResult(
            algorithm="Rec",
            puzzle=puzzle.name,
            seed=config.seed,
            status=SOLVED,
            placement=set(SAMPLE_EASY_SOLUTION),
        )

    monkeypatch.setattr(benchmark, "ALGORITHMS", {"Rec": recording_solver})

    run_benchmark(
        puzzles_folder=puzzles,
        algorithms=["Rec"],
        config=SolverConfig(time_limit=1.0, seed=99),
        runs=2,
        base_seed=10,  # explicit → must win
        output_path=tmp_path / "out.csv",
    )

    # Seeds should be 10+0, 10+1 (not 99-based)
    assert seen_seeds == [10, 11]


# ---------------------------------------------------------------------------
# I-4: SolverConfig validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"time_limit": 0},
    {"time_limit": -1.0},
    {"time_limit": float("nan")},
    {"time_limit": 1.0, "population_size": 0},
    {"time_limit": 1.0, "max_generations": 0},
    {"time_limit": 1.0, "max_nodes": 0},
    {"time_limit": 1.0, "weights": (1.0, 1.0)},
    {"time_limit": 1.0, "weights": (-0.1, 1.0, 1.0)},
    {"time_limit": 1.0, "weights": (1.0, float("nan"), 1.0)},
    {"time_limit": 1.0, "crossover_rate": -0.01},
    {"time_limit": 1.0, "crossover_rate": 1.01},
    {"time_limit": 1.0, "crossover_rate": float("nan")},
    {"time_limit": 1.0, "mutation_rate": -0.5},
    {"time_limit": 1.0, "mutation_rate": 1.5},
    {"time_limit": 1.0, "repair_rate": -0.1},
    {"time_limit": 1.0, "repair_rate": 2.0},
])
def test_solver_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SolverConfig(**kwargs)


def test_solver_config_accepts_valid_boundaries():
    cfg = SolverConfig(
        time_limit=0.1,
        population_size=1,
        max_generations=1,
        max_nodes=1,
        crossover_rate=0.0,
        mutation_rate=1.0,
        repair_rate=0.0,
        weights=(0.0, 0.0, 0.0),
    )
    assert cfg.crossover_rate == 0.0
    assert cfg.mutation_rate == 1.0
    assert cfg.repair_rate == 0.0
    assert cfg.weights == (0.0, 0.0, 0.0)
