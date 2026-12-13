"""
test_phase3_gui_generator.py
============================
Focused tests for Phase 3:
  - Headless isolation: puzzle_generator and make_benchmark_puzzles never import tkinter
  - Re-export parity in interface.py for moved generator/serialization helpers
  - make_benchmark_puzzles.build_parser() safety when __doc__ is None / under python -OO
  - AkariApp._set_busy() locks algo_box, edit_check, and parameter entries
  - Consistent validation between _on_run() and _on_compare() for hidden/disabled fields
  - AkariApp._poll() deadlock recovery when worker thread dies without populating _holder
  - ComparisonWindow duplicate-window prevention and canvas.bbox() -> None guard
"""
from __future__ import annotations

import ast
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from akari import gui as interface
import make_benchmark_puzzles
from akari.core import generator as puzzle_generator
from akari.core.engine import parse_puzzle
from akari.core.types import SOLVED, SolverResult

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


def _imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def test_puzzle_generator_and_make_benchmark_puzzles_have_no_tkinter_imports():
    for module_file in (
        ROOT / "src" / "akari" / "core" / "generator.py",
        ROOT / "scripts" / "make_benchmark_puzzles.py",
    ):
        tree = ast.parse(module_file.read_text(encoding="utf-8"))
        imported_full: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_full |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_full.add(node.module)
        assert not any(m == "tkinter" or m.startswith("tkinter.") for m in imported_full)
        assert not any(m == "akari.gui" or m.startswith("akari.gui.") for m in imported_full)
        assert not any(m == "akari.solvers" or m.startswith("akari.solvers.") for m in imported_full)


def test_headless_import_without_tkinter_in_subprocess():
    """Importing akari.core.generator and make_benchmark_puzzles succeeds even if tkinter is unavailable."""
    code = (
        "import sys, random; "
        f"sys.path[:0] = [{str(ROOT / 'src')!r}, {str(ROOT / 'scripts')!r}]; "
        "sys.modules['tkinter'] = None; "
        "from akari.core import generator as puzzle_generator; "
        "import make_benchmark_puzzles; "
        "assert 'tkinter' not in sys.modules or sys.modules['tkinter'] is None; "
        "grid, bulbs = puzzle_generator.generate_grid(5, 5, random.Random(0)); "
        "assert len(grid) == 5 and bulbs; "
        "parser = make_benchmark_puzzles.build_parser(); "
        "assert parser.description"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_interface_reexports_puzzle_generator_symbols():
    for name in (
        "LEVELS",
        "CELL_CYCLE",
        "MAX_SIZE",
        "blank_grid",
        "cycle_cell_char",
        "edit_grid",
        "generate_grid",
        "grid_to_puzzle",
        "puzzle_to_text",
        "write_puzzle",
    ):
        assert getattr(interface, name) is getattr(puzzle_generator, name)


def test_make_benchmark_puzzles_build_parser_handles_none_doc(monkeypatch):
    monkeypatch.setattr(make_benchmark_puzzles, "__doc__", None)
    parser = make_benchmark_puzzles.build_parser()
    assert parser.description == make_benchmark_puzzles.DEFAULT_DESCRIPTION


def test_make_benchmark_puzzles_works_under_python_OO():
    """Running under python -OO strips __doc__ to None; build_parser must not crash."""
    proc = subprocess.run(
        [
            sys.executable,
            "-OO",
            "-c",
            "import sys; "
            f"sys.path[:0] = [{str(ROOT / 'src')!r}, {str(ROOT / 'scripts')!r}]; "
            "import make_benchmark_puzzles as m; "
            "assert m.__doc__ is None; "
            "p = m.build_parser(); "
            "assert p.description",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.fixture(scope="module")
def tk_root():
    import tkinter as tk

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
def gui_app(tk_root):
    import tkinter as tk

    frame_host = tk.Toplevel(tk_root)
    frame_host.withdraw()
    app = interface.AkariApp(frame_host)
    yield app
    if app._comparison_window is not None:
        try:
            if app._comparison_window.winfo_exists():
                app._comparison_window.destroy()
        except tk.TclError:
            pass
    try:
        frame_host.destroy()
    except tk.TclError:
        pass


def test_set_busy_locks_combobox_edit_check_and_entries(gui_app):
    gui_app.algo_var.set("Backtracking")
    gui_app._update_field_states()

    gui_app._set_busy(True)
    assert gui_app.algo_box.instate(["disabled"])
    assert gui_app.edit_check.instate(["disabled"])
    assert all(entry.instate(["disabled"]) for entry in gui_app.entries.values())

    gui_app._set_busy(False)
    assert gui_app.algo_box.instate(["!disabled"])
    assert gui_app.algo_box.instate(["readonly"])
    assert gui_app.edit_check.instate(["!disabled"])
    # Backtracking fields restored, GA/MA-only fields stay disabled
    assert gui_app.entries["time_limit"].instate(["!disabled"])
    assert gui_app.entries["max_nodes"].instate(["!disabled"])
    assert gui_app.entries["population_size"].instate(["disabled"])
    assert gui_app.entries["repair_rate"].instate(["disabled"])


def test_consistent_validation_ignores_hidden_and_disabled_fields(gui_app):
    # Advanced panel is collapsed by default; put invalid value in hidden field
    gui_app.algo_var.set("Backtracking")
    gui_app._update_field_states()
    gui_app.vars["population_size"].set("not-an-int")
    gui_app.vars["repair_rate"].set("999")

    # Both _on_run and _on_compare share _build_ui_config and ignore hidden/disabled fields
    cfg = gui_app._build_ui_config()
    assert cfg.population_size is None
    assert cfg.repair_rate is None

    # Open advanced panel while still on Backtracking: population_size is still disabled
    gui_app._toggle_advanced()
    cfg_bt = gui_app._build_ui_config()
    assert cfg_bt.population_size is None

    # Switch to GA: now population_size IS visible and enabled -> must raise ValueError
    gui_app.algo_var.set("GA")
    gui_app._update_field_states()
    with pytest.raises(ValueError, match="Population size"):
        gui_app._build_ui_config()

    # Fixing population_size succeeds while repair_rate (MA-only, disabled) is still ignored
    gui_app.vars["population_size"].set("40")
    cfg_ga = gui_app._build_ui_config()
    assert cfg_ga.population_size == 40
    assert cfg_ga.repair_rate is None


def test_poll_recovers_cleanly_when_worker_dies_without_result(gui_app):
    # Simulate a worker thread that terminates without calling _holder.put(...)
    dead_worker = threading.Thread(target=lambda: None, daemon=True)
    dead_worker.start()
    dead_worker.join()

    gui_app._set_busy(True)
    gui_app._worker = dead_worker
    gui_app._holder.take()  # ensure empty

    scheduled = []
    gui_app.after = lambda ms, fn: scheduled.append((ms, fn))

    gui_app._poll()

    assert scheduled == []  # did not keep polling forever
    assert gui_app._worker is None
    assert gui_app.run_button.instate(["!disabled"])
    assert gui_app.algo_box.instate(["!disabled"])
    assert gui_app.status_var.get() == "Run failed."
    assert "terminated unexpectedly" in gui_app.message_var.get()


def test_poll_still_delivers_result_if_worker_exited_just_before_check(gui_app):
    dead_worker = threading.Thread(target=lambda: None, daemon=True)
    dead_worker.start()
    dead_worker.join()

    res = SolverResult(
        algorithm="Backtracking",
        puzzle="sample_easy",
        seed=0,
        status=SOLVED,
        placement=set(),
    )
    res.validated = True

    gui_app._set_busy(True)
    gui_app._worker = dead_worker
    gui_app._holder.put("ok", res)

    gui_app._poll()

    assert gui_app._worker is None
    assert gui_app.result is res
    assert gui_app.run_button.instate(["!disabled"])
    assert gui_app.status_var.get() == f"Finished: {SOLVED}"


def _sample_runs():
    ga_res = SolverResult(
        algorithm="GA",
        puzzle="sample_easy",
        seed=0,
        status=SOLVED,
        placement=set(),
        history=[5.0, 2.0, 0.0],
    )
    ga_res.elapsed_seconds = 0.25
    ga_res.validated = True
    ma_res = SolverResult(
        algorithm="MA",
        puzzle="sample_easy",
        seed=0,
        status=SOLVED,
        placement=set(),
        history=[3.0, 0.0],
    )
    ma_res.elapsed_seconds = 0.05
    ma_res.validated = True
    return [("GA", ga_res), ("MA", ma_res)]


def test_comparison_window_prevents_duplicates_and_guards_none_bbox(gui_app, monkeypatch):
    gui_app.set_puzzle(parse_puzzle(SAMPLE_EASY_TEXT))
    runs = _sample_runs()

    gui_app._finish_comparison(runs, {})
    first_win = gui_app._comparison_window
    assert first_win is not None
    assert first_win.winfo_exists()

    # Triggering _finish_comparison again must replace the existing window (no duplicate)
    gui_app._finish_comparison(runs, {})
    second_win = gui_app._comparison_window
    assert second_win is not None
    assert second_win is not first_win
    assert not first_win.winfo_exists()
    assert second_win.winfo_exists()

    # Guard canvas.bbox() returning None in _draw_chart()
    monkeypatch.setattr(second_win.chart, "winfo_width", lambda: 660)
    monkeypatch.setattr(second_win.chart, "winfo_height", lambda: 260)
    monkeypatch.setattr(second_win.chart, "bbox", lambda _item: None)
    second_win._draw_chart()  # must not raise TypeError

    # Destroying the comparison window clears the tracked reference
    second_win.destroy()
    gui_app.master.update()
    assert gui_app._comparison_window is None
