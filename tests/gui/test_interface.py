"""
test_interface.py
=================
Tests for interface.py (Salah). Most tests cover the pure helpers and need no
display. The two end-to-end tests build the real window and are skipped when
Tk cannot open one (headless machine).
"""

import ast
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from akari import gui as interface
from akari.gui import (
    CELL_CYCLE,
    FIELD_SPECS,
    FIELDS_USED,
    AkariApp,
    _ResultHolder,
    analyse_placement,
    blank_grid,
    build_config,
    cell_at,
    cycle_cell_char,
    edit_grid,
    format_result,
    generate_grid,
    grid_to_puzzle,
    puzzle_to_text,
    write_puzzle,
)
from akari.core.engine import load_puzzle, parse_puzzle
from akari.evaluation.benchmark import run_one
from akari.core.types import SOLVED, SolverConfig, SolverResult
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


def _default_fields():
    return {key: default for key, _label, default, _hint in FIELD_SPECS}


def test_default_fields_build_the_expected_config():
    config = build_config(_default_fields())
    assert config.time_limit == 10.0
    assert config.seed == 0
    assert config.weights == (1.0, 1.0, 1.0)
    for name in ("population_size", "crossover_rate", "mutation_rate",
                 "max_generations", "repair_rate", "max_nodes"):
        assert getattr(config, name) is None


def test_filled_fields_are_parsed_with_the_right_types():
    fields = _default_fields()
    fields.update(
        time_limit="2.5", seed="7", population_size="50", crossover_rate="0.9",
        mutation_rate="0.02", max_generations="30", repair_rate="0.5",
        max_nodes="1000", w_unlit="1", w_conflicts="5", w_deviation="2",
    )
    config = build_config(fields)
    assert config.time_limit == 2.5 and config.seed == 7
    assert config.population_size == 50 and config.max_generations == 30
    assert config.crossover_rate == 0.9 and config.mutation_rate == 0.02
    assert config.repair_rate == 0.5 and config.max_nodes == 1000
    assert config.weights == (1.0, 5.0, 2.0)


def test_empty_seed_means_no_seed():
    fields = _default_fields()
    fields["seed"] = "  "
    assert build_config(fields).seed is None


@pytest.mark.parametrize(
    "key, value",
    [
        ("time_limit", ""),
        ("time_limit", "abc"),
        ("time_limit", "0"),
        ("seed", "1.5"),
        ("population_size", "0"),
        ("crossover_rate", "1.5"),
        ("w_conflicts", "-1"),
        ("w_unlit", ""),
        ("max_nodes", "x"),
    ],
)
def test_bad_input_raises_value_error(key, value):
    fields = _default_fields()
    fields[key] = value
    with pytest.raises(ValueError):
        build_config(fields)


def test_every_input_field_is_used_by_some_algorithm():
    used = set().union(*FIELDS_USED.values())
    assert {key for key, *_ in FIELD_SPECS} <= used
    assert "population_size" not in FIELDS_USED["Backtracking"]
    assert "repair_rate" in FIELDS_USED["MA"]
    assert "repair_rate" not in FIELDS_USED["GA"]


def test_analysis_of_the_known_solution_has_no_violations():
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    analysis = analyse_placement(puzzle, set(SAMPLE_EASY_SOLUTION))
    assert analysis is not None
    assert analysis.lit == set(puzzle.white_cells)
    assert not analysis.unlit
    assert not analysis.conflict_bulbs
    assert not analysis.violated_numbers


def test_analysis_marks_unlit_cells_and_unmet_numbers():
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    analysis = analyse_placement(puzzle, {(0, 0)})
    assert (0, 0) in analysis.lit
    assert analysis.unlit and (6, 6) in analysis.unlit
    assert (0, 3) in analysis.violated_numbers


def test_analysis_marks_both_bulbs_of_a_conflict():
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    analysis = analyse_placement(puzzle, {(0, 0), (0, 1)})
    assert analysis.conflict_bulbs == {(0, 0), (0, 1)}


def test_analysis_of_an_invalid_placement_is_none():
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    assert analyse_placement(puzzle, {(0, 3)}) is None
    assert analyse_placement(puzzle, {(99, 99)}) is None


def test_format_result_shows_dash_for_missing_values():
    result = SolverResult(
        algorithm="Backtracking", puzzle="p", seed=0, status=SOLVED,
        placement={(0, 0)}, nodes=3,
    )
    result.elapsed_seconds = 0.12345
    text = format_result(result)
    assert text["status"] == SOLVED
    assert text["elapsed"] == "0.123"
    assert text["bulbs"] == "1" and text["nodes"] == "3"
    assert text["weighted"] == "—" and text["unlit"] == "—"
    assert text["validated"] == "—"


def test_holder_returns_each_item_once():
    holder = _ResultHolder()
    assert holder.take() is None
    holder.put("ok", 123)
    assert holder.take() == ("ok", 123)
    assert holder.take() is None


def test_gui_never_imports_a_solver_module_directly():
    """CONTRACTS.md C9: the GUI goes through ALGORITHMS and run_one only."""
    gui_dir = Path(interface.__file__).parent
    imported: set[str] = set()
    for py_file in gui_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
    assert not any(
        mod == "akari.solvers" or mod.startswith("akari.solvers.")
        for mod in imported
    )


@pytest.fixture
def app():
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk cannot open a window here (no display)")
    root.withdraw()
    window = AkariApp(root)
    yield window
    root.destroy()


def _wait_until_idle(window, seconds=15.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        window.master.update()
        if not window.run_button.instate(["disabled"]):
            return True
        time.sleep(0.01)
    return False


def test_run_backtracking_end_to_end_updates_the_result_panel(app):
    app.set_puzzle(parse_puzzle(SAMPLE_EASY_TEXT))
    app.algo_var.set("Backtracking")
    app._update_field_states()
    app._on_run()

    assert _wait_until_idle(app), "worker never delivered a result"
    assert app.result is not None and app.result.status == SOLVED
    assert app.result.validated is True
    assert app.result_vars["status"].get() == SOLVED
    assert app.result_vars["bulbs"].get() == str(len(app.result.placement))
    assert not app.open_button.instate(["disabled"])


def test_fields_are_enabled_per_algorithm(app):
    app.algo_var.set("Backtracking")
    app._update_field_states()
    assert app.entries["max_nodes"].instate(["!disabled"])
    assert app.entries["population_size"].instate(["disabled"])

    app.algo_var.set("MA")
    app._update_field_states()
    assert app.entries["repair_rate"].instate(["!disabled"])
    assert app.entries["max_nodes"].instate(["disabled"])


def test_cell_cycle_goes_white_black_then_0_to_4_and_wraps():
    char, seen = ".", []
    for _ in range(len(CELL_CYCLE)):
        seen.append(char)
        char = cycle_cell_char(char)
    assert "".join(seen) == ".#01234"
    assert char == "."
    assert cycle_cell_char(".", -1) == "4"
    assert cycle_cell_char("4", 1) == "."


def test_edit_grid_changes_exactly_one_cell_and_keeps_the_input():
    grid = ("...", "...")
    new = edit_grid(grid, 1, 2)
    assert new == ("...", "..#")
    assert grid == ("...", "...")
    assert edit_grid(new, 1, 2, -1) == grid


def test_blank_grid_has_the_requested_size():
    grid = blank_grid(2, 5)
    assert grid == (".....", ".....")
    assert parse_puzzle(puzzle_to_text("b", "custom", "unknown", grid)).cols == 5


def test_cell_at_maps_pixels_to_cells_and_rejects_outside_points():
    args = dict(left=10, top=20, size=30, rows=3, cols=4)
    assert cell_at(10, 20, **args) == (0, 0)
    assert cell_at(39, 49, **args) == (0, 0)
    assert cell_at(40, 50, **args) == (1, 1)
    assert cell_at(10 + 4 * 30 - 1, 20 + 3 * 30 - 1, **args) == (2, 3)
    assert cell_at(9, 20, **args) is None
    assert cell_at(10, 19, **args) is None
    assert cell_at(10 + 4 * 30, 20, **args) is None
    assert cell_at(10, 20 + 3 * 30, **args) is None
    assert cell_at(15, 25, left=10, top=20, size=0, rows=3, cols=4) is None


def test_puzzle_text_matches_the_canonical_sample_file_format():
    puzzle = parse_puzzle(SAMPLE_EASY_TEXT)
    text = puzzle_to_text(
        puzzle.name, puzzle.difficulty, puzzle.expected, puzzle.raw_grid
    )
    assert text == SAMPLE_EASY_TEXT


def test_grid_to_puzzle_round_trips_through_the_engine_parser():
    grid = ("1#1", "...")
    puzzle = grid_to_puzzle(grid, "forced", "custom", "unknown")
    assert puzzle.raw_grid == grid
    assert (puzzle.name, puzzle.difficulty, puzzle.expected) == (
        "forced", "custom", "unknown",
    )
    assert puzzle.eligible_cells == ((1, 0), (1, 1), (1, 2))


def test_header_values_cannot_break_the_file_format():
    text = puzzle_to_text("a\nb: c", "  ", "unknown", (".",))
    puzzle = parse_puzzle(text)
    assert puzzle.name == "a b: c" and puzzle.difficulty == "unknown"


def test_write_puzzle_saves_a_loadable_file_named_after_the_file(tmp_path):
    path = tmp_path / "my_puzzle.txt"
    saved = write_puzzle(path, parse_puzzle(SAMPLE_EASY_TEXT))

    assert saved.name == "my_puzzle"
    loaded = load_puzzle(path)
    assert loaded.raw_grid == parse_puzzle(SAMPLE_EASY_TEXT).raw_grid
    assert (loaded.name, loaded.difficulty, loaded.expected) == (
        "my_puzzle", "easy", "solvable",
    )
    assert b"\r" not in path.read_bytes()


GENERATOR_SIZES = [(3, 3), (5, 7), (7, 7), (10, 10), (14, 14)]


@pytest.mark.parametrize("rows, cols", GENERATOR_SIZES)
def test_planted_solution_is_valid_for_every_generated_puzzle(rows, cols):
    """By construction each generated puzzle has the planted valid solution."""
    for seed in range(40):
        grid, bulbs = generate_grid(rows, cols, random.Random(seed))
        puzzle = grid_to_puzzle(grid, "g", "custom", "solvable")
        report = validate_solution(puzzle, bulbs)
        assert report.valid, (rows, cols, seed, report.violations)


@pytest.mark.parametrize("rows, cols", GENERATOR_SIZES)
def test_generated_grid_has_the_requested_shape_and_only_valid_characters(rows, cols):
    grid, _ = generate_grid(rows, cols, random.Random(3))
    assert len(grid) == rows and all(len(line) == cols for line in grid)
    assert set("".join(grid)) <= set(CELL_CYCLE)


def test_generator_is_deterministic_for_a_seed_but_varies_between_seeds():
    first = generate_grid(7, 7, random.Random(5))
    assert first == generate_grid(7, 7, random.Random(5))
    others = {generate_grid(7, 7, random.Random(s))[0] for s in range(10)}
    assert len(others) > 1


def test_generated_puzzles_contain_numbers_and_black_cells():
    grids = [generate_grid(7, 7, random.Random(s))[0] for s in range(10)]
    text = "".join("".join(g) for g in grids)
    assert any(ch in text for ch in "01234")
    assert "#" in text


@pytest.mark.parametrize("seed", range(5))
def test_backtracking_confirms_a_generated_puzzle_is_solvable(seed):
    grid, _ = generate_grid(7, 7, random.Random(seed))
    puzzle = grid_to_puzzle(grid, "g", "custom", "solvable")
    result = run_one(puzzle, "Backtracking", SolverConfig(time_limit=30))
    assert result.status == SOLVED, result.message
    assert result.validated is True


def test_random_button_logic_shows_a_solvable_puzzle(app):
    app._show_generated(7, 7, random.Random(1))
    assert (app.puzzle.rows, app.puzzle.cols) == (7, 7)
    assert app.puzzle.expected == "solvable"
    assert app.puzzle.name == "random_7x7"
    assert app.result is None


def _click(window, row, col, step=1):
    left, top, size = window._geom
    event = SimpleNamespace(x=left + col * size + size // 2,
                            y=top + row * size + size // 2)
    window._on_canvas_click(event, step)


def test_clicking_a_cell_cycles_it_only_in_edit_mode(app):
    app.set_puzzle(parse_puzzle(SAMPLE_EASY_TEXT))
    app.master.update()
    original = app.puzzle.raw_grid

    _click(app, 0, 0)
    assert app.puzzle.raw_grid == original

    app.edit_var.set(True)
    _click(app, 0, 0)
    assert app.puzzle.raw_grid[0][0] == "#"
    _click(app, 0, 0, step=-1)
    assert app.puzzle.raw_grid == original
    assert app.puzzle.expected == "unknown"


def test_editing_clears_the_previous_result(app):
    app.set_puzzle(parse_puzzle(SAMPLE_EASY_TEXT))
    app.algo_var.set("Backtracking")
    app._update_field_states()
    app._on_run()
    assert _wait_until_idle(app)
    assert app.result is not None

    app.edit_var.set(True)
    app.master.update()
    _click(app, 3, 2)
    assert app.result is None
    assert app.result_vars["status"].get() == "—"
