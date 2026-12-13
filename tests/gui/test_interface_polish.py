"""Focused tests for the pure-Tkinter UI/UX polish features in interface.py."""
from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from akari import gui as interface
from akari.core.engine import parse_puzzle
from akari.core.types import SOLVED, SolverResult

SAMPLE_TEXT = """name: sample_polish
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


@pytest.fixture(scope="module")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk cannot open a window here (no display)")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def polished_app(tk_root):
    host = tk.Toplevel(tk_root)
    host.withdraw()
    app = interface.AkariApp(host)
    host.update_idletasks()
    yield app
    if app._comparison_window is not None:
        try:
            if app._comparison_window.winfo_exists():
                app._comparison_window.destroy()
        except tk.TclError:
            pass
    try:
        host.destroy()
    except tk.TclError:
        pass


def test_programmatic_bulb_icon_created_without_external_files(polished_app):
    icon = polished_app._icon_image
    assert isinstance(icon, tk.PhotoImage)
    assert icon.width() == 32 and icon.height() == 32


def test_algo_box_clears_selection_on_select(polished_app):
    polished_app.algo_box.selection_range(0, "end")
    polished_app._on_algo_selected()
    assert not polished_app.algo_box.selection_present()


def test_button_hover_transitions_and_resets_when_busy(polished_app):
    btn = polished_app.run_button
    btn.event_generate("<Enter>")
    assert btn.cget("style") == "Hover.Accent.TButton"
    btn.event_generate("<Leave>")
    assert btn.cget("style") == "Accent.TButton"

    polished_app._set_busy(True)
    btn.event_generate("<Enter>")
    assert btn.cget("style") == "Accent.TButton"
    polished_app._set_busy(False)


def test_board_header_and_clear_bulbs_keep_puzzle_loaded(polished_app):
    puzzle = parse_puzzle(SAMPLE_TEXT)
    polished_app.set_puzzle(puzzle)
    assert "sample_polish" in polished_app.board_title_var.get()
    assert "7\u00d77" in polished_app.board_title_var.get()
    assert polished_app.clear_bulbs_button.instate(["disabled"])

    res = SolverResult(
        algorithm="Backtracking",
        puzzle=puzzle.name,
        seed=0,
        status=SOLVED,
        placement={(0, 0), (0, 6)},
    )
    res.validated = True
    polished_app.result = res
    polished_app._show_result(res)
    polished_app._redraw()

    assert polished_app.clear_bulbs_button.instate(["!disabled"])
    polished_app._on_clear_bulbs()
    assert polished_app.result is None
    assert polished_app.puzzle is puzzle
    assert polished_app.result_vars["status"].get() == "\u2014"
    assert polished_app.clear_bulbs_button.instate(["disabled"])


def test_canvas_hover_highlight_only_on_white_or_editable_cells(polished_app):
    puzzle = parse_puzzle(SAMPLE_TEXT)
    polished_app.set_puzzle(puzzle)
    polished_app.canvas.config(width=420, height=420)
    polished_app.master.update_idletasks()
    polished_app._redraw()
    assert polished_app._geom is not None
    left, top, size = polished_app._geom

    # White cell (0, 0) highlights in normal mode
    polished_app._on_canvas_motion(
        SimpleNamespace(x=left + size // 2, y=top + size // 2)
    )
    assert polished_app._hover_cell == (0, 0)
    assert polished_app.canvas.find_withtag("hover_highlight")

    # Numbered black cell (0, 3) does NOT highlight in normal mode
    polished_app._on_canvas_motion(
        SimpleNamespace(x=left + 3 * size + size // 2, y=top + size // 2)
    )
    assert polished_app._hover_cell is None
    assert not polished_app.canvas.find_withtag("hover_highlight")

    # In edit mode, black cell (0, 3) DOES highlight
    polished_app.edit_var.set(True)
    polished_app._on_canvas_motion(
        SimpleNamespace(x=left + 3 * size + size // 2, y=top + size // 2)
    )
    assert polished_app._hover_cell == (0, 3)
    assert polished_app.canvas.find_withtag("hover_highlight")

    # Leaving canvas clears highlight
    polished_app._on_canvas_leave()
    assert polished_app._hover_cell is None
    assert not polished_app.canvas.find_withtag("hover_highlight")


def test_progressbar_only_visible_while_busy(polished_app):
    assert not polished_app.progress.winfo_manager()
    polished_app._set_busy(True)
    assert polished_app.progress.winfo_manager() == "pack"
    assert polished_app.stress_button.instate(["disabled"])
    polished_app._set_busy(False)
    assert not polished_app.progress.winfo_manager()
    assert polished_app.stress_button.instate(["!disabled"])


def test_hard_stress_button_loads_from_puzzles_hard_dir(polished_app):
    hard_files = interface.list_hard_puzzles()
    assert hard_files, "Expected benchmark puzzles in puzzles/hard/"
    assert len(polished_app.level_buttons) == len(interface.LEVELS)

    polished_app._on_load_hard_stress()
    first_name = polished_app.puzzle.name
    assert first_name == hard_files[0].stem
    if len(hard_files) > 1:
        polished_app._on_load_hard_stress()
        assert polished_app.puzzle.name == hard_files[1].stem


def test_light_dark_theme_toggle_updates_main_and_comparison_window(polished_app):
    puzzle = parse_puzzle(SAMPLE_TEXT)
    polished_app.set_puzzle(puzzle)
    assert polished_app.theme_mode == "light"
    assert polished_app.canvas.cget("background") == interface.THEMES["light"]["card"]

    res = SolverResult(
        algorithm="GA", puzzle=puzzle.name, seed=0, status=SOLVED,
        placement={(0, 0)}, history=[4.0, 1.0, 0.0],
    )
    res.elapsed_seconds = 0.05
    res.validated = True
    polished_app._finish_comparison([("GA", res)], {})
    win = polished_app._comparison_window
    assert win is not None

    polished_app.toggle_theme()
    assert polished_app.theme_mode == "dark"
    assert polished_app.canvas.cget("background") == interface.THEMES["dark"]["card"]
    assert win.chart.cget("background") == interface.THEMES["dark"]["chart_bg"]

    polished_app.toggle_theme()
    assert polished_app.theme_mode == "light"
    assert polished_app.canvas.cget("background") == interface.THEMES["light"]["card"]
    assert win.chart.cget("background") == interface.THEMES["light"]["chart_bg"]
