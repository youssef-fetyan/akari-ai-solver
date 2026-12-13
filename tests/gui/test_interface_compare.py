"""Tests for the "Compare all" helpers in interface.py (no Tk window needed)."""
import random
from pathlib import Path

import pytest

from akari import gui as interface
from akari.gui import (
    COMPARE_COLUMNS,
    generate_grid,
    grid_to_puzzle,
    NEUTRAL_COLORS,
    STATUS_COLORS,
    comparison_rows,
    comparison_summary,
    convergence_series,
    format_seconds,
    pick_winner,
    run_comparison,
    scale_points,
    status_colors,
    nice_axis,
    x_ticks,
)
from akari.core.engine import load_puzzle
from akari.core.validator import validate_solution
from akari.core.types import (
    NOT_FOUND,
    PROVEN_UNSOLVABLE,
    SOLVED,
    TIMEOUT,
    SolverConfig,
    SolverResult,
)

SAMPLE = Path(__file__).resolve().parents[2] / "puzzles" / "generated" / "7x7" / "sample_easy.txt"


def make_result(status, elapsed=1.0, validated=True, history=None, algorithm="X"):
    result = SolverResult(
        algorithm=algorithm, puzzle="p", seed=0, status=status,
        history=list(history or []),
    )
    result.elapsed_seconds = elapsed
    result.validated = validated
    return result


def test_pick_winner_is_the_fastest_validated_solution():
    runs = [
        ("Backtracking", make_result(SOLVED, elapsed=0.5)),
        ("GA", make_result(SOLVED, elapsed=2.0)),
        ("MA", make_result(SOLVED, elapsed=0.1)),
    ]
    assert pick_winner(runs) == "MA"


def test_pick_winner_ignores_unsolved_and_unvalidated_runs():
    runs = [
        ("Backtracking", make_result(TIMEOUT, elapsed=0.01)),
        ("GA", make_result(SOLVED, elapsed=0.02, validated=False)),
        ("MA", make_result(SOLVED, elapsed=3.0)),
    ]
    assert pick_winner(runs) == "MA"


def test_pick_winner_none_when_nothing_solved():
    runs = [("GA", make_result(TIMEOUT)), ("MA", make_result(NOT_FOUND))]
    assert pick_winner(runs) is None
    assert pick_winner([]) is None


def test_summary_names_winner_and_time():
    runs = [("MA", make_result(SOLVED, elapsed=0.1234))]
    assert comparison_summary(runs) == "Fastest solver: MA (0.123 s)"


def test_summary_when_unsolvable_and_when_unsolved_and_when_empty():
    unsolvable = [
        ("Backtracking", make_result(PROVEN_UNSOLVABLE)),
        ("GA", make_result(TIMEOUT)),
    ]
    assert "unsolvable" in comparison_summary(unsolvable)
    assert "No algorithm solved" in comparison_summary([("GA", make_result(TIMEOUT))])
    assert comparison_summary([]) == "No algorithm could run."


def test_comparison_rows_have_every_table_column():
    runs = [("GA", make_result(TIMEOUT)), ("MA", make_result(SOLVED))]
    rows = comparison_rows(runs)
    assert [row["algorithm"] for row in rows] == ["GA", "MA"]
    for row in rows:
        for key, _title, _width in COMPARE_COLUMNS:
            assert key in row


def test_convergence_series_keeps_only_runs_with_history():
    runs = [
        ("Backtracking", make_result(SOLVED)),
        ("GA", make_result(TIMEOUT, history=[5, 3, 1])),
        ("MA", make_result(SOLVED, history=[2, 0])),
    ]
    assert convergence_series(runs) == {"GA": [5, 3, 1], "MA": [2, 0]}


def test_scale_points_endpoints_and_axes():
    points = scale_points([10, 0], left=50, top=20, width=200, height=100,
                          y_max=10, x_count=2)
    assert points[0] == (50, 20)
    assert points[1] == (250, 120)


def test_scale_points_clamps_and_handles_edges():
    assert scale_points([], 0, 0, 100, 100, 5, 3) == []
    clamped = scale_points([99], 0, 0, 100, 100, 5, 1)
    assert clamped == [(0, 0)]
    zero_max = scale_points([0, 0], 0, 0, 100, 100, 0, 2)
    assert all(y == 100 for _x, y in zero_max)


def test_scale_points_spreads_shorter_series_over_the_same_x_axis():
    points = scale_points([4, 2], left=0, top=0, width=100, height=10,
                          y_max=4, x_count=5)
    assert points[1][0] == 25


def test_status_colors_known_and_unknown():
    for status in (SOLVED, PROVEN_UNSOLVABLE, TIMEOUT, NOT_FOUND):
        assert status_colors(status) == STATUS_COLORS[status]
    assert status_colors("SOMETHING_ELSE") == NEUTRAL_COLORS
    assert status_colors(SOLVED) != status_colors(PROVEN_UNSOLVABLE)


@pytest.fixture(scope="module")
def comparison():
    puzzle = load_puzzle(SAMPLE)
    config = SolverConfig(time_limit=2, seed=0)
    return config, run_comparison(puzzle, config)


def test_run_comparison_runs_every_algorithm_in_order(comparison):
    _config, (runs, errors) = comparison
    assert errors == {}
    assert [name for name, _result in runs] == list(interface.ALGORITHMS)


def test_run_comparison_backtracking_solves_the_easy_sample(comparison):
    _config, (runs, _errors) = comparison
    result = dict(runs)["Backtracking"]
    assert result.status == SOLVED and result.validated


def test_run_comparison_never_claims_a_wrong_solution(comparison):
    _config, (runs, _errors) = comparison
    for _name, result in runs:
        if result.status == SOLVED:
            assert result.validated


def test_run_comparison_uses_the_same_seed_and_leaves_config_alone(comparison):
    config, (runs, _errors) = comparison
    assert {result.seed for _name, result in runs} == {0}
    assert config.record_history is False


def test_run_comparison_with_none_seed_assigns_one_shared_seed():
    puzzle = load_puzzle(SAMPLE)
    config = SolverConfig(time_limit=1, seed=None)
    runs, errors = run_comparison(puzzle, config)
    assert errors == {}
    seeds = {result.seed for _name, result in runs}
    assert len(seeds) == 1
    assert next(iter(seeds)) is not None
    assert config.seed is None


def test_run_comparison_records_history_for_ga_and_ma(comparison):
    _config, (runs, _errors) = comparison
    by_name = dict(runs)
    for name in ("GA", "MA"):
        assert len(by_name[name].history) >= 1, f"{name} recorded no history"


@pytest.mark.parametrize("seconds, text", [
    (8.1554, "8.155"),
    (0.12345, "0.123"),
    (0.023, "0.0230"),
    (0.0004, "0.0004"),
    (0.00002, "<0.0001"),
    (0.0, "<0.0001"),
])
def test_format_seconds_never_shows_a_fast_solver_as_zero(seconds, text):
    assert format_seconds(seconds) == text


def test_log_x_keeps_a_short_run_visible_next_to_a_long_one():
    linear = scale_points([5, 0], 0, 0, 1000, 100, 5, 3712)
    logged = scale_points([5, 0], 0, 0, 1000, 100, 5, 3712, log_x=True)
    assert linear[1][0] < 1
    assert logged[1][0] > 50


def test_log_x_endpoints_match_the_axis():
    points = scale_points([3, 2, 1], 40, 0, 600, 100, 3, 1000, log_x=True)
    assert points[0][0] == 40
    last = scale_points([3] * 1000, 40, 0, 600, 100, 3, 1000, log_x=True)[-1]
    assert last[0] == pytest.approx(640)


def test_log_x_with_one_generation_does_not_divide_by_zero():
    assert scale_points([4], 10, 0, 100, 100, 4, 1, log_x=True) == [(10, 0)]


@pytest.mark.parametrize("maximum, top, ticks", [
    (19, 20, [0, 5, 10, 15, 20]),
    (1, 1, [0, 0.5, 1]),
    (7, 8, [0, 2, 4, 6, 8]),
    (100, 100, [0, 50, 100]),
])
def test_nice_axis_rounds_up_to_tidy_ticks(maximum, top, ticks):
    got_top, got_ticks = nice_axis(maximum)
    assert got_top == pytest.approx(top)
    assert got_ticks == pytest.approx(ticks)


def test_nice_axis_zero_and_always_covers_the_maximum():
    assert nice_axis(0) == (1.0, [0.0, 1.0])
    for maximum in (0.3, 2, 13, 47, 999, 12345):
        top, ticks = nice_axis(maximum)
        assert top >= maximum
        assert ticks[0] == 0 and ticks[-1] == pytest.approx(top)


def test_x_ticks_linear_and_log():
    assert x_ticks(1, False) == [(1, 0.0)]
    assert x_ticks(10, False) == [(1, 0.0), (10, 1.0)]
    ticks = x_ticks(3712, True)
    assert [g for g, _p in ticks] == [1, 10, 100, 1000, 3712]
    assert ticks[0][1] == 0.0 and ticks[-1][1] == 1.0
    positions = [p for _g, p in ticks]
    assert positions == sorted(positions)


def test_x_ticks_drops_a_label_that_would_overlap_the_last_one():
    generations = [g for g, _p in x_ticks(1000, True)]
    assert generations == [1, 10, 100, 1000]


def test_levels_match_the_project_puzzle_sizes():
    assert interface.LEVELS == {"Easy": (7, 7), "Medium": (10, 10), "Hard": (14, 14)}
    assert interface.MAX_SIZE == 14


@pytest.mark.parametrize("level, size", list(interface.LEVELS.items()))
def test_every_level_generates_valid_solvable_puzzles(level, size):
    rows, cols = size
    for seed in range(10):
        grid, planted = generate_grid(rows, cols, random.Random(seed))
        puzzle = grid_to_puzzle(grid, f"random_{rows}x{cols}", level.lower(), "solvable")
        assert (puzzle.rows, puzzle.cols) == size
        assert puzzle.difficulty == level.lower()
        assert validate_solution(puzzle, planted).valid, (level, seed)


@pytest.fixture
def gui():
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk cannot open a window here (no display)")
    root.withdraw()
    window = interface.AkariApp(root)
    yield window
    root.destroy()


def test_level_button_generates_a_puzzle_of_that_level(gui):
    gui._on_generate("Hard")
    assert (gui.puzzle.rows, gui.puzzle.cols) == (14, 14)
    assert gui.puzzle.difficulty == "hard"
    assert gui.puzzle.expected == "solvable"
    gui._on_generate("Easy")
    assert (gui.puzzle.rows, gui.puzzle.cols) == (7, 7)
    assert gui.puzzle.difficulty == "easy"


def test_there_is_one_button_per_level(gui):
    assert len(gui.level_buttons) == len(interface.LEVELS)


def test_advanced_settings_are_hidden_until_toggled(gui):
    assert not gui.advanced_frame.winfo_manager()
    gui._toggle_advanced()
    assert gui.advanced_frame.winfo_manager() == "pack"
    gui._toggle_advanced()
    assert not gui.advanced_frame.winfo_manager()


def test_buttons_that_change_the_puzzle_lock_while_a_solver_runs(gui):
    locked = [gui.run_button, gui.compare_button, gui.open_button,
              gui.new_button, gui.save_button, *gui.level_buttons]
    gui._set_busy(True)
    assert all(button.instate(["disabled"]) for button in locked)
    gui._set_busy(False)
    assert all(button.instate(["!disabled"]) for button in locked)
