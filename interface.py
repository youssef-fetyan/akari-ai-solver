"""
interface.py
============
Purpose:
    Tkinter GUI: board drawing, hardcoded controls (algorithm, time limit, seed,
    GA/MA fields, repair rate, three weights), puzzle open/edit/save, one-click
    random puzzles per difficulty level, and a worker thread that runs a solver
    without freezing the window.

Owner: Salah

Imports / dependencies:
    benchmark (ALGORITHMS, is_available, run_one), puzzle_engine, solver_types
    (plus standard library: tkinter, threading).
    Must NEVER import a solver file directly.

Used by: main.py (launch_gui).

Threading model (CONTRACTS.md C9)
---------------------------------
Clicking Run starts ONE daemon ``threading.Thread`` that calls ``run_one`` and
stores its outcome in ONE shared ``_ResultHolder``. Only the UI thread touches
widgets: it polls the holder with a short repeating ``after`` timer and
redraws when a result appears. There is no cancel button, because a running
solver cannot be killed; every solver checks ``config.time_limit`` itself.

Pure helpers (``build_config``, ``analyse_placement``, ``format_result``,
``run_comparison`` and the comparison helpers) hold all the non-widget logic so
they can be tested without a display.

Puzzles
-------
Random puzzles come from three difficulty levels that match the project's
puzzle folders: Easy 7x7, Medium 10x10 and Hard 14x14. Every generated puzzle
is solvable by construction. Hand-editing (click a cell to cycle its type) is
the C9 "edit and save" feature; it stays available but is secondary.

Compare all: one worker thread runs every available algorithm on the same
puzzle and seed (through ``run_one``), then the UI thread opens a window with a
comparison table, the fastest solver and a convergence chart drawn on a Canvas
(no matplotlib needed).
"""
from __future__ import annotations

import math
import random
import threading
import tkinter as tk
from dataclasses import dataclass, field, replace
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Optional

from benchmark import ALGORITHMS, is_available, run_one
from puzzle_engine import (
    Puzzle,
    PuzzleFormatError,
    evaluate,
    illuminated_cells,
    load_puzzle,
)
from puzzle_generator import (
    CELL_CYCLE,
    LEVELS,
    MAX_SIZE,
    blank_grid,
    cycle_cell_char,
    edit_grid,
    generate_grid,
    grid_to_puzzle,
    puzzle_to_text,
    write_puzzle,
)
from solver_types import (
    CROSSOVER_TYPES,
    MUTATION_TYPES,
    PARENT_SELECTIONS,
    SOLVED,
    SURVIVOR_SELECTIONS,
    SolverConfig,
    SolverResult,
)

Cell = tuple[int, int]

PUZZLES_DIR = Path(__file__).resolve().parent / "puzzles"
HARD_PUZZLES_DIR = PUZZLES_DIR / "hard"
DEFAULT_PUZZLE = PUZZLES_DIR / "7x7" / "sample_easy.txt"
POLL_MS = 100

COLOR_APP_BG = "#f1f4f9"
COLOR_CARD = "#ffffff"
COLOR_BORDER = "#dce2ee"
COLOR_TEXT = "#182235"
COLOR_MUTED = "#64748b"
COLOR_ACCENT = "#4f46e5"
COLOR_ACCENT_DARK = "#4338ca"
COLOR_HEADER = "#1a2542"

COLOR_WHITE = "#ffffff"
COLOR_LIT = "#fef08a"
COLOR_UNLIT = "#fecaca"
COLOR_BLACK = "#1e2640"
COLOR_GRID = "#cbd5e1"
COLOR_BULB = "#f59e0b"
COLOR_BULB_GLOW = "#fde68a"
COLOR_BULB_SHINE = "#fffbeb"
COLOR_BULB_EDGE = "#b45309"
COLOR_CONFLICT = "#dc2626"
COLOR_CONFLICT_GLOW = "#fecaca"
COLOR_CONFLICT_SHINE = "#fef2f2"
COLOR_NUMBER = "#ffffff"
COLOR_NUMBER_BAD = "#ff8a80"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "app_bg": COLOR_APP_BG,
        "card": COLOR_CARD,
        "border": COLOR_BORDER,
        "divider": "#e6ebf4",
        "tile_bg": "#f5f7fc",
        "tile_border": "#e1e7f4",
        "header_bg": COLOR_HEADER,
        "header_fg": "#ffffff",
        "header_sub": "#aeb9d8",
        "header_btn_bg": "#28365c",
        "header_btn_hover": "#344675",
        "header_btn_fg": "#e2e8f0",
        "header_btn_border": "#3c4e7c",
        "text": COLOR_TEXT,
        "muted": COLOR_MUTED,
        "accent": COLOR_ACCENT,
        "accent_hover": COLOR_ACCENT_DARK,
        "accent_pressed": "#3730a3",
        "accent_disabled": "#b4b2ee",
        "btn_bg": "#eef1f8",
        "btn_hover": "#e0e6f4",
        "btn_pressed": "#d1daee",
        "btn_border": "#d4dceb",
        "btn_hover_border": "#bac6e0",
        "btn_off_bg": "#f3f4f7",
        "btn_off_fg": "#a3a9b8",
        "outline_bg": "#ffffff",
        "outline_hover": "#eef0ff",
        "outline_pressed": "#e0e3ff",
        "level_bg": "#eef0ff",
        "level_fg": COLOR_ACCENT_DARK,
        "level_hover": "#dfe3ff",
        "level_pressed": "#cfd5ff",
        "level_border": "#d4d8ff",
        "level_hover_border": "#a5b4fc",
        "stress_bg": "#fff1f2",
        "stress_fg": "#be123c",
        "stress_hover": "#ffe4e6",
        "stress_pressed": "#fecdd3",
        "stress_border": "#fecdd3",
        "stress_hover_border": "#fda4af",
        "link_hover": "#eef0ff",
        "link_pressed": "#e0e3ff",
        "field_bg": "#ffffff",
        "field_border": "#cfd7e6",
        "field_hover_border": "#94a3b8",
        "field_focus_glow": "#c7d2fe",
        "field_disabled_bg": "#eef1f6",
        "field_disabled_fg": "#94a3b8",
        "progress_trough": "#e2e8f0",
        "tree_bg": "#ffffff",
        "tree_heading_bg": "#eef1f8",
        "board_frame": COLOR_BLACK,
        "white": COLOR_WHITE,
        "lit": COLOR_LIT,
        "unlit": COLOR_UNLIT,
        "black": COLOR_BLACK,
        "grid": COLOR_GRID,
        "number": COLOR_NUMBER,
        "number_bad": COLOR_NUMBER_BAD,
        "hover_white": "#eef2ff",
        "hover_lit": "#fde047",
        "hover_unlit": "#fca5a5",
        "hover_black": "#2b3659",
        "hover_outline": "#6366f1",
        "bulb_glow_outer": "#fef3c7",
        "bulb_glow_mid": "#fde68a",
        "bulb_glow_inner": "#fcd34d",
        "bulb_body": COLOR_BULB,
        "bulb_core": "#fbbf24",
        "bulb_edge": COLOR_BULB_EDGE,
        "bulb_shine": COLOR_BULB_SHINE,
        "conflict_glow_outer": "#fee2e2",
        "conflict_glow_mid": "#fecaca",
        "conflict_glow_inner": "#fca5a5",
        "conflict_body": COLOR_CONFLICT,
        "conflict_core": "#ef4444",
        "conflict_edge": "#991b1b",
        "conflict_shine": COLOR_CONFLICT_SHINE,
        "chart_bg": "#ffffff",
        "chart_title": "#1e293b",
        "chart_grid": "#e2e8f0",
        "chart_axis": "#64748b",
        "chart_label": "#475569",
        "row_SOLVED": "#e8f5e9",
        "row_PROVEN_UNSOLVABLE": "#ffebee",
        "row_TIMEOUT": "#fff8e1",
        "row_NOT_FOUND": "#fff3e0",
        "error_fg": "#b71c1c",
    },
    "dark": {
        "app_bg": "#0f172a",
        "card": "#1e293b",
        "border": "#334155",
        "divider": "#2c3b52",
        "tile_bg": "#152033",
        "tile_border": "#2b3b55",
        "header_bg": "#090f1d",
        "header_fg": "#f8fafc",
        "header_sub": "#94a3b8",
        "header_btn_bg": "#1e293b",
        "header_btn_hover": "#334155",
        "header_btn_fg": "#f1f5f9",
        "header_btn_border": "#475569",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "accent": "#6366f1",
        "accent_hover": "#818cf8",
        "accent_pressed": "#4f46e5",
        "accent_disabled": "#3c4270",
        "btn_bg": "#273549",
        "btn_hover": "#33445e",
        "btn_pressed": "#1e293b",
        "btn_border": "#3b4d68",
        "btn_hover_border": "#586d8f",
        "btn_off_bg": "#182234",
        "btn_off_fg": "#55647c",
        "outline_bg": "#1e293b",
        "outline_hover": "#28325a",
        "outline_pressed": "#313d6e",
        "level_bg": "#252c54",
        "level_fg": "#c7d2fe",
        "level_hover": "#313a6e",
        "level_pressed": "#3c4785",
        "level_border": "#3d4880",
        "level_hover_border": "#6366f1",
        "stress_bg": "#3b1d2a",
        "stress_fg": "#fda4af",
        "stress_hover": "#4d2436",
        "stress_pressed": "#5e2c42",
        "stress_border": "#6b2942",
        "stress_hover_border": "#f43f5e",
        "link_hover": "#252c54",
        "link_pressed": "#313a6e",
        "field_bg": "#0f172a",
        "field_border": "#3b4c68",
        "field_hover_border": "#64748b",
        "field_focus_glow": "#4338ca",
        "field_disabled_bg": "#172033",
        "field_disabled_fg": "#64748b",
        "progress_trough": "#2c3a50",
        "tree_bg": "#1e293b",
        "tree_heading_bg": "#273549",
        "board_frame": "#090f1d",
        "white": "#28354a",
        "lit": "#5c4f1d",
        "unlit": "#5b2430",
        "black": "#0b1120",
        "grid": "#3e4f6a",
        "number": "#f8fafc",
        "number_bad": "#fb7185",
        "hover_white": "#344561",
        "hover_lit": "#716022",
        "hover_unlit": "#732d3c",
        "hover_black": "#172136",
        "hover_outline": "#818cf8",
        "bulb_glow_outer": "#6d5c20",
        "bulb_glow_mid": "#8c701b",
        "bulb_glow_inner": "#b8860b",
        "bulb_body": "#f59e0b",
        "bulb_core": "#fde047",
        "bulb_edge": "#92400e",
        "bulb_shine": "#fffbeb",
        "conflict_glow_outer": "#6d252c",
        "conflict_glow_mid": "#991b1b",
        "conflict_glow_inner": "#b91c1c",
        "conflict_body": "#ef4444",
        "conflict_core": "#f87171",
        "conflict_edge": "#7f1d1d",
        "conflict_shine": "#fef2f2",
        "chart_bg": "#152033",
        "chart_title": "#f1f5f9",
        "chart_grid": "#2a3952",
        "chart_axis": "#64748b",
        "chart_label": "#cbd5e1",
        "row_SOLVED": "#173324",
        "row_PROVEN_UNSOLVABLE": "#3c1a22",
        "row_TIMEOUT": "#3b3015",
        "row_NOT_FOUND": "#3d2614",
        "error_fg": "#fca5a5",
    },
}

PRIMARY_RESULT_KEYS: tuple[str, ...] = ("status", "elapsed", "bulbs", "validated")

_COMMON = {"time_limit", "seed"}
_EVOLUTIONARY = _COMMON | {
    "population_size", "crossover_rate", "mutation_rate", "max_generations",
    "w_unlit", "w_conflicts", "w_deviation",
    "parent_selection", "crossover_type", "mutation_type",
    "survivor_selection", "elite_count",
}
FIELDS_USED: dict[str, set[str]] = {
    "Backtracking": _COMMON | {"max_nodes"},
    "GA": _EVOLUTIONARY,
    "MA": _EVOLUTIONARY | {"repair_rate"},
}

FIELD_SPECS: list[tuple[str, str, str, str]] = [
    ("time_limit", "Time limit (s)", "10", ""),
    ("seed", "Seed", "0", "empty = random"),
    ("population_size", "Population size", "", "default 100"),
    ("crossover_rate", "Crossover rate", "", "default 0.8"),
    ("mutation_rate", "Mutation rate", "", "default 1/genes"),
    ("max_generations", "Max generations", "", "empty = no limit"),
    ("repair_rate", "Repair rate (MA)", "", "default 1.0"),
    ("max_nodes", "Max nodes (BT)", "", "empty = no limit"),
    ("w_unlit", "Weight: unlit", "1", ""),
    ("w_conflicts", "Weight: conflicts", "1", ""),
    ("w_deviation", "Weight: numbers", "1", ""),
]

BASIC_FIELDS = ("time_limit", "seed")

# GA / MA operator options shown in the collapsible panel:
# (key, label, default, allowed values). Names mirror SolverConfig; an empty
# ``allowed`` tuple marks the integer spinbox (elite count).
OPERATOR_SPECS: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("parent_selection", "Parent selection", "tournament", PARENT_SELECTIONS),
    ("crossover_type", "Crossover", "two_point", CROSSOVER_TYPES),
    ("mutation_type", "Mutation", "bit_flip", MUTATION_TYPES),
    ("survivor_selection", "Survivors", "generational", SURVIVOR_SELECTIONS),
    ("elite_count", "Elite count", "1", ()),
]
OPERATOR_DEFAULTS: dict[str, str] = {
    key: default for key, _label, default, _allowed in OPERATOR_SPECS
}

RESULT_ROWS: list[tuple[str, str]] = [
    ("status", "Status"),
    ("validated", "Validated"),
    ("elapsed", "Time (s)"),
    ("bulbs", "Bulbs"),
    ("unlit", "Unlit cells"),
    ("conflicts", "Conflicts"),
    ("deviation", "Number deviation"),
    ("weighted", "Weighted error"),
    ("nodes", "Nodes"),
    ("backtracks", "Backtracks"),
    ("generations", "Generations"),
    ("evaluations", "Evaluations"),
]


def _parse(text: str, kind: type, label: str, required: bool = False):
    """Parse one text field; empty means None unless the field is required."""
    text = text.strip()
    if text == "":
        if required:
            raise ValueError(f"{label} is required.")
        return None
    try:
        return kind(text)
    except ValueError:
        what = "an integer" if kind is int else "a number"
        raise ValueError(f"{label} must be {what}.") from None


def build_config(fields: dict[str, str]) -> SolverConfig:
    """Turn the raw text of the input fields into a validated SolverConfig.

    Empty optional fields become ``None`` (the solver then uses its default).
    Raises ValueError with a readable message on bad input; range checks come
    from ``SolverConfig`` itself, so the GUI and the CLI accept the same values.
    """
    weights = (
        _parse(fields["w_unlit"], float, "Weight (unlit)", True),
        _parse(fields["w_conflicts"], float, "Weight (conflicts)", True),
        _parse(fields["w_deviation"], float, "Weight (numbers)", True),
    )
    operators = {
        key: fields.get(key, default).strip() or default
        for key, default in OPERATOR_DEFAULTS.items()
    }
    elite_count = _parse(operators.pop("elite_count"), int, "Elite count", True)
    return SolverConfig(
        time_limit=_parse(fields["time_limit"], float, "Time limit", True),
        seed=_parse(fields["seed"], int, "Seed"),
        population_size=_parse(fields["population_size"], int, "Population size"),
        crossover_rate=_parse(fields["crossover_rate"], float, "Crossover rate"),
        mutation_rate=_parse(fields["mutation_rate"], float, "Mutation rate"),
        max_generations=_parse(fields["max_generations"], int, "Max generations"),
        weights=weights,
        repair_rate=_parse(fields["repair_rate"], float, "Repair rate"),
        max_nodes=_parse(fields["max_nodes"], int, "Max nodes"),
        elite_count=elite_count,
        **operators,
    )


@dataclass
class BoardAnalysis:
    """What the board drawing needs to know about one placement."""

    lit: set[Cell] = field(default_factory=set)
    unlit: set[Cell] = field(default_factory=set)
    conflict_bulbs: set[Cell] = field(default_factory=set)
    violated_numbers: set[Cell] = field(default_factory=set)


def analyse_placement(
    puzzle: Puzzle, placement: set[Cell]
) -> Optional[BoardAnalysis]:
    """Lit cells (illuminated_cells) and violations (evaluate) for drawing.

    Returns None if the placement cannot be evaluated (invalid coordinates),
    so the board is drawn without highlights instead of crashing.
    """
    try:
        lit = illuminated_cells(puzzle, placement)
        breakdown = evaluate(puzzle, placement)
    except (TypeError, ValueError):
        return None
    conflict_bulbs = {cell for pair in breakdown.conflict_pairs for cell in pair}
    return BoardAnalysis(
        lit=lit,
        unlit=set(breakdown.unlit_cells),
        conflict_bulbs=conflict_bulbs,
        violated_numbers={(r, c) for r, c, _req, _act in breakdown.violated_numbered},
    )


def format_seconds(seconds: float) -> str:
    """Elapsed time with enough digits that a fast solver is not shown as 0.000."""
    if seconds >= 0.1:
        return f"{seconds:.3f}"
    if seconds >= 0.0001:
        return f"{seconds:.4f}"
    return "<0.0001"


def format_result(result: SolverResult) -> dict[str, str]:
    """Text for every row of the result panel (None shown as a dash)."""

    def show(value) -> str:
        return "—" if value is None else str(value)

    weighted = result.weighted_error
    return {
        "status": result.status,
        "validated": show(result.validated),
        "elapsed": format_seconds(result.elapsed_seconds),
        "bulbs": str(len(result.placement)),
        "unlit": show(result.unlit),
        "conflicts": show(result.conflicts),
        "deviation": show(result.deviation),
        "weighted": "—" if weighted is None else f"{weighted:g}",
        "nodes": str(result.nodes),
        "backtracks": str(result.backtracks),
        "generations": str(result.generations),
        "evaluations": str(result.evaluations),
    }


STATUS_COLORS: dict[str, tuple[str, str]] = {
    "SOLVED": ("#2e7d32", "#ffffff"),
    "PROVEN_UNSOLVABLE": ("#c62828", "#ffffff"),
    "TIMEOUT": ("#f9a825", "#000000"),
    "NOT_FOUND": ("#ef6c00", "#ffffff"),
}
NEUTRAL_COLORS = ("#e0e0e0", "#000000")
ROW_TINTS = {
    "SOLVED": "#e8f5e9",
    "PROVEN_UNSOLVABLE": "#ffebee",
    "TIMEOUT": "#fff8e1",
    "NOT_FOUND": "#fff3e0",
}
SERIES_COLORS = {"GA": "#1e88e5", "MA": "#43a047"}

COMPARE_COLUMNS: list[tuple[str, str, int]] = [
    ("algorithm", "Algorithm", 115),
    ("status", "Status", 125),
    ("validated", "Valid", 65),
    ("elapsed", "Time (s)", 85),
    ("bulbs", "Bulbs", 65),
    ("weighted", "Weighted err", 120),
    ("evaluations", "Evaluations", 105),
    ("nodes", "Nodes", 75),
    ("generations", "Generations", 110),
]

ComparisonRun = tuple[str, SolverResult]


def status_colors(status: str) -> tuple[str, str]:
    """(background, foreground) for a status; neutral grey if unknown."""
    return STATUS_COLORS.get(status, NEUTRAL_COLORS)


def run_comparison(
    puzzle: Puzzle, config: SolverConfig
) -> tuple[list[ComparisonRun], dict[str, str]]:
    """Run every available algorithm on ``puzzle`` with the same config/seed.

    History is switched on (on a copy; ``config`` is not modified) so the
    convergence chart has data. If ``config.seed`` is None, one shared random
    seed is drawn so GA and MA still compare on the same seed. Returns
    ``(runs, errors)``: ``runs`` is a list of ``(algorithm name, SolverResult)``
    in ``ALGORITHMS`` order; ``errors`` maps the name of an algorithm that
    could not run to a readable reason.
    """
    shared_seed = config.seed if config.seed is not None else random.randrange(0, 2**31)
    run_config = replace(config, seed=shared_seed, record_history=True)
    runs: list[ComparisonRun] = []
    errors: dict[str, str] = {}
    for name in ALGORITHMS:
        if not is_available(name):
            reason = getattr(ALGORITHMS[name], "unavailable_reason", "not available")
            errors[name] = str(reason)
            continue
        try:
            runs.append((name, run_one(puzzle, name, run_config)))
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return runs, errors


def pick_winner(runs: list[ComparisonRun]) -> Optional[str]:
    """Name of the fastest algorithm that found a VALIDATED solution, or None."""
    solved = [
        (result.elapsed_seconds, name)
        for name, result in runs
        if result.status == SOLVED and result.validated
    ]
    return min(solved)[1] if solved else None


def comparison_rows(runs: list[ComparisonRun]) -> list[dict[str, str]]:
    """Table text for each run: the format_result rows plus the algorithm name."""
    rows = []
    for name, result in runs:
        row = format_result(result)
        row["algorithm"] = name
        rows.append(row)
    return rows


def comparison_summary(
    runs: list[ComparisonRun], errors: Optional[dict[str, str]] = None
) -> str:
    """One line for the top of the comparison window."""
    if not runs:
        return "No algorithm could run."
    winner = pick_winner(runs)
    if winner is not None:
        elapsed = next(r.elapsed_seconds for n, r in runs if n == winner)
        return f"Fastest solver: {winner} ({format_seconds(elapsed)} s)"
    if any(result.status == "PROVEN_UNSOLVABLE" for _n, result in runs):
        return "No solution exists: the search proved this puzzle unsolvable."
    return "No algorithm solved this puzzle within its limits."


def convergence_series(runs: list[ComparisonRun]) -> dict[str, list[float]]:
    """Best-error history of every run that recorded one (GA and MA)."""
    return {name: list(result.history) for name, result in runs if result.history}


def scale_points(
    values: list[float], left: float, top: float, width: float, height: float,
    y_max: float, x_count: int, log_x: bool = False,
) -> list[tuple[float, float]]:
    """Pixel points for one chart series.

    The x axis spreads ``x_count`` generations over ``width`` (the first at
    ``left``, the last at ``left + width``); with ``log_x`` the spacing is
    logarithmic, so a run of a few generations stays visible next to one of
    thousands. The y axis runs from 0 at the bottom (``top + height``) to
    ``y_max`` at the top. Values above ``y_max`` are clamped to the top edge.
    """
    if not values:
        return []
    steps = max(1, x_count - 1)
    scale = y_max if y_max > 0 else 1.0
    points = []
    for index, value in enumerate(values):
        if log_x and x_count > 1:
            x = left + width * math.log(index + 1) / math.log(x_count)
        else:
            x = left + width * index / steps
        y = top + height * (1 - min(max(value, 0), scale) / scale)
        points.append((x, y))
    return points


def nice_axis(maximum: float, target: int = 4) -> tuple[float, list[float]]:
    """Round ``maximum`` up to a tidy axis top and return it with its ticks.

    Steps are 1, 2 or 5 times a power of ten, so 19 becomes top 20 with ticks
    0, 5, 10, 15, 20 instead of 14.25 and 4.75.
    """
    if maximum <= 0:
        return 1.0, [0.0, 1.0]
    raw = maximum / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for multiple in (1, 2, 5, 10):
        step = multiple * magnitude
        if step >= raw:
            break
    count = math.ceil(maximum / step - 1e-9)
    return count * step, [round(i * step, 10) for i in range(count + 1)]


def x_ticks(x_count: int, log_x: bool) -> list[tuple[int, float]]:
    """(generation, position 0..1) for the x axis labels, ending at ``x_count``."""
    if x_count <= 1:
        return [(1, 0.0)]
    span = math.log(x_count) if log_x else x_count - 1

    def position(generation: int) -> float:
        return (math.log(generation) if log_x else generation - 1) / span

    generations = [1]
    if log_x:
        generations = []
        generation = 1
        while generation < x_count:
            generations.append(generation)
            generation *= 10
    ticks = [(g, position(g)) for g in generations]
    if ticks and 1.0 - ticks[-1][1] < 0.06:
        ticks.pop()
    ticks.append((x_count, 1.0))
    return ticks


LOG_X_FROM = 50


def cell_at(
    x: float, y: float, left: int, top: int, size: int, rows: int, cols: int
) -> Optional[Cell]:
    """Board cell under the pixel (x, y), or None if it is outside the board."""
    if size <= 0:
        return None
    col = int((x - left) // size)
    row = int((y - top) // size)
    if 0 <= row < rows and 0 <= col < cols:
        return (row, col)
    return None


class _ResultHolder:
    """The single shared slot between the worker thread and the UI thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: Optional[tuple[str, object]] = None

    def put(self, kind: str, payload: object) -> None:
        with self._lock:
            self._item = (kind, payload)

    def take(self) -> Optional[tuple[str, object]]:
        """Return the stored ("ok" | "error", payload) once, then clear it."""
        with self._lock:
            item, self._item = self._item, None
        return item


def list_hard_puzzles() -> list[Path]:
    """Return sorted benchmark puzzle files from ``puzzles/hard/``."""
    if not HARD_PUZZLES_DIR.is_dir():
        return []
    return sorted(HARD_PUZZLES_DIR.glob("*.txt"))


def _blend_rgb(
    bg: tuple[int, int, int], fg: tuple[int, int, int], alpha: float
) -> tuple[int, int, int]:
    a = min(1.0, max(0.0, alpha))
    return (
        int(round(bg[0] * (1.0 - a) + fg[0] * a)),
        int(round(bg[1] * (1.0 - a) + fg[1] * a)),
        int(round(bg[2] * (1.0 - a) + fg[2] * a)),
    )


def _create_bulb_icon(master: tk.Misc, size: int = 32) -> tk.PhotoImage:
    """Create a crisp programmatic Akari light-bulb icon (no external files)."""
    photo = tk.PhotoImage(master=master, width=size, height=size)
    navy = (30, 42, 74)
    indigo = (79, 70, 229)
    glow = (255, 224, 130)
    bulb_hi = (255, 226, 102)
    bulb_lo = (245, 158, 11)
    bulb_rim = (180, 83, 9)
    shine = (255, 251, 235)
    base_hi = (203, 213, 225)
    base_lo = (100, 116, 139)

    half = (size - 1) / 2.0
    corner_r = size * 0.22
    inner_half = half - corner_r
    cx, cy = half, size * 0.39
    bulb_r = size * 0.23

    for y in range(size):
        row_pixels: list[str] = []
        run_start: Optional[int] = None
        for x in range(size):
            # Signed distance to rounded square icon container
            dx = max(abs(x - half) - inner_half, 0.0)
            dy = max(abs(y - half) - inner_half, 0.0)
            dist_sq = math.hypot(dx, dy) - corner_r
            if dist_sq > 0.35:
                if row_pixels and run_start is not None:
                    photo.put("{" + " ".join(row_pixels) + "}", to=(run_start, y))
                    row_pixels = []
                    run_start = None
                continue

            color = navy
            if dist_sq > -1.35:
                color = _blend_rgb(navy, indigo, 0.72)

            # Soft warm radial glow behind the bulb
            d_bulb = math.hypot(x - cx, y - cy)
            if d_bulb < size * 0.42:
                glow_t = max(0.0, 1.0 - d_bulb / (size * 0.42))
                color = _blend_rgb(color, glow, 0.38 * (glow_t ** 1.6))

            # Bulb globe with subtle shading and rim
            if d_bulb <= bulb_r + 0.8:
                grad = min(1.0, max(0.0, ((x - (cx - bulb_r)) + (y - (cy - bulb_r))) / (4.0 * bulb_r)))
                body = _blend_rgb(bulb_hi, bulb_lo, grad)
                if d_bulb > bulb_r - 0.9:
                    rim_t = min(1.0, max(0.0, (d_bulb - (bulb_r - 0.9)) / 1.1))
                    body = _blend_rgb(body, bulb_rim, rim_t * 0.85)
                if d_bulb <= bulb_r:
                    color = body
                else:
                    edge_a = max(0.0, 1.0 - (d_bulb - bulb_r) / 0.8)
                    color = _blend_rgb(color, body, edge_a)

                # Specular highlight on upper-left of globe
                d_shine = math.hypot((x - (cx - bulb_r * 0.34)) / 1.0, (y - (cy - bulb_r * 0.36)) / 0.85)
                if d_shine < bulb_r * 0.34:
                    shine_a = (1.0 - d_shine / (bulb_r * 0.34)) ** 1.3
                    color = _blend_rgb(color, shine, 0.88 * shine_a)

            # Bulb neck & metallic screw base
            rel_x = abs(x - cx)
            if size * 0.59 <= y <= size * 0.65 and rel_x <= size * 0.13:
                color = _blend_rgb(bulb_lo, bulb_rim, 0.35)
            elif size * 0.66 <= y <= size * 0.80 and rel_x <= size * 0.115:
                ridge = (y % 2 == 0)
                color = base_hi if ridge else base_lo
            elif size * 0.80 < y <= size * 0.85 and rel_x <= size * 0.065:
                color = base_lo

            if run_start is None:
                run_start = x
            row_pixels.append(f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}")
        if row_pixels and run_start is not None:
            photo.put("{" + " ".join(row_pixels) + "}", to=(run_start, y))
    return photo


def _flat_button(
    style: ttk.Style, name: str, *, bg: str, fg: str, hover: str, pressed: str,
    border: str, hover_border: str, off_bg: str, off_fg: str, font: tuple,
    padding: tuple,
) -> None:
    """Configure a flat ttk button style plus its paired ``Hover.<name>`` style."""
    style.configure(
        name, background=bg, foreground=fg, bordercolor=border,
        lightcolor=bg, darkcolor=bg, focuscolor=bg, relief="flat",
        borderwidth=1, font=font, padding=padding,
    )
    states = [("disabled", off_bg), ("pressed", pressed), ("active", hover)]
    border_states = [("disabled", off_bg), ("pressed", hover_border), ("active", hover_border)]
    style.map(
        name, background=states, lightcolor=states, darkcolor=states,
        bordercolor=border_states, foreground=[("disabled", off_fg)],
    )

    hover_name = f"Hover.{name}"
    style.configure(
        hover_name, background=hover, foreground=fg, bordercolor=hover_border,
        lightcolor=hover, darkcolor=hover, focuscolor=hover, relief="flat",
        borderwidth=1, font=font, padding=padding,
    )
    hover_states = [("disabled", off_bg), ("pressed", pressed), ("active", hover)]
    style.map(
        hover_name, background=hover_states, lightcolor=hover_states,
        darkcolor=hover_states, bordercolor=border_states,
        foreground=[("disabled", off_fg)],
    )


def apply_theme(root: tk.Misc, theme: str = "light") -> None:
    """Flat, modern card theme for every ttk widget (light or dark, clam)."""
    p = THEMES.get(theme, THEMES["light"])
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    base = ("Segoe UI", 10)
    root.configure(background=p["app_bg"])

    style.configure(
        ".", background=p["app_bg"], foreground=p["text"], font=base,
        bordercolor=p["border"],
    )
    style.configure("TFrame", background=p["app_bg"])
    style.configure(
        "Card.TFrame", background=p["card"], bordercolor=p["border"],
        relief="solid", borderwidth=1,
    )
    style.configure("Inner.TFrame", background=p["card"])
    style.configure(
        "MetricTile.TFrame", background=p["tile_bg"], bordercolor=p["tile_border"],
        relief="solid", borderwidth=1,
    )
    style.configure("Card.TLabel", background=p["card"], foreground=p["text"])
    style.configure(
        "BoardTitle.TLabel", background=p["card"], foreground=p["text"],
        font=("Segoe UI Semibold", 10),
    )
    style.configure(
        "Muted.TLabel", background=p["card"], foreground=p["muted"],
        font=("Segoe UI", 9),
    )
    style.configure(
        "CardTitle.TLabel", background=p["card"], foreground=p["accent"],
        font=("Segoe UI Semibold", 9),
    )
    style.configure(
        "Value.TLabel", background=p["card"], foreground=p["text"],
        font=("Segoe UI Semibold", 10),
    )
    style.configure(
        "MetricLabel.TLabel", background=p["tile_bg"], foreground=p["muted"],
        font=("Segoe UI", 8),
    )
    style.configure(
        "MetricValue.TLabel", background=p["tile_bg"], foreground=p["text"],
        font=("Segoe UI Semibold", 12),
    )
    style.configure(
        "Status.TLabel", background=p["app_bg"], foreground=p["muted"],
        font=("Segoe UI", 9),
    )
    style.configure(
        "Card.TCheckbutton", background=p["card"], foreground=p["text"],
        indicatorbackground=p["field_bg"], indicatorforeground=p["accent"],
    )
    style.map(
        "Card.TCheckbutton",
        background=[("active", p["card"])],
        foreground=[("disabled", p["field_disabled_fg"])],
    )
    style.configure(
        "Slim.Horizontal.TProgressbar",
        troughcolor=p["progress_trough"], background=p["accent"],
        bordercolor=p["progress_trough"], lightcolor=p["accent"],
        darkcolor=p["accent"], thickness=5, troughrelief="flat", borderwidth=0,
    )

    _flat_button(
        style, "TButton", bg=p["btn_bg"], fg=p["text"], hover=p["btn_hover"],
        pressed=p["btn_pressed"], border=p["btn_border"],
        hover_border=p["btn_hover_border"], off_bg=p["btn_off_bg"],
        off_fg=p["btn_off_fg"], font=base, padding=(10, 6),
    )
    _flat_button(
        style, "Small.TButton", bg=p["btn_bg"], fg=p["text"], hover=p["btn_hover"],
        pressed=p["btn_pressed"], border=p["btn_border"],
        hover_border=p["btn_hover_border"], off_bg=p["btn_off_bg"],
        off_fg=p["btn_off_fg"], font=("Segoe UI Semibold", 9), padding=(9, 3),
    )
    _flat_button(
        style, "Accent.TButton", bg=p["accent"], fg="#ffffff",
        hover=p["accent_hover"], pressed=p["accent_pressed"], border=p["accent"],
        hover_border=p["accent_hover"], off_bg=p["accent_disabled"],
        off_fg="#ffffff", font=("Segoe UI Semibold", 11), padding=(12, 9),
    )
    _flat_button(
        style, "Outline.TButton", bg=p["outline_bg"], fg=p["accent"],
        hover=p["outline_hover"], pressed=p["outline_pressed"], border=p["accent"],
        hover_border=p["accent_hover"], off_bg=p["btn_off_bg"],
        off_fg=p["btn_off_fg"], font=("Segoe UI Semibold", 11), padding=(12, 9),
    )
    _flat_button(
        style, "Level.TButton", bg=p["level_bg"], fg=p["level_fg"],
        hover=p["level_hover"], pressed=p["level_pressed"], border=p["level_border"],
        hover_border=p["level_hover_border"], off_bg=p["btn_off_bg"],
        off_fg=p["btn_off_fg"], font=("Segoe UI Semibold", 10), padding=(8, 8),
    )
    _flat_button(
        style, "Stress.TButton", bg=p["stress_bg"], fg=p["stress_fg"],
        hover=p["stress_hover"], pressed=p["stress_pressed"],
        border=p["stress_border"], hover_border=p["stress_hover_border"],
        off_bg=p["btn_off_bg"], off_fg=p["btn_off_fg"],
        font=("Segoe UI Semibold", 9), padding=(10, 6),
    )
    _flat_button(
        style, "Link.TButton", bg=p["card"], fg=p["accent"], hover=p["link_hover"],
        pressed=p["link_pressed"], border=p["card"], hover_border=p["link_hover"],
        off_bg=p["card"], off_fg=p["btn_off_fg"],
        font=("Segoe UI Semibold", 9), padding=(4, 4),
    )

    field_look = dict(
        fieldbackground=p["field_bg"], foreground=p["text"],
        insertcolor=p["text"], bordercolor=p["field_border"],
        lightcolor=p["field_bg"], darkcolor=p["field_bg"],
        borderwidth=1, padding=(7, 5),
    )
    style.configure("TEntry", **field_look)
    style.configure("TCombobox", arrowcolor=p["muted"], **field_look)
    style.map(
        "TEntry",
        fieldbackground=[("disabled", p["field_disabled_bg"])],
        foreground=[("disabled", p["field_disabled_fg"])],
        bordercolor=[("focus", p["accent"]), ("active", p["field_hover_border"])],
        lightcolor=[("focus", p["field_focus_glow"])],
        darkcolor=[("focus", p["field_focus_glow"])],
    )
    style.map(
        "TCombobox",
        fieldbackground=[
            ("disabled", p["field_disabled_bg"]),
            ("readonly", p["field_bg"]),
        ],
        foreground=[
            ("disabled", p["field_disabled_fg"]),
            ("readonly", p["text"]),
        ],
        selectbackground=[("readonly", p["field_bg"])],
        selectforeground=[("readonly", p["text"])],
        bordercolor=[("focus", p["accent"]), ("active", p["field_hover_border"])],
        lightcolor=[("focus", p["field_focus_glow"])],
        darkcolor=[("focus", p["field_focus_glow"])],
    )

    try:
        root.option_add("*TCombobox*Listbox.background", p["field_bg"])
        root.option_add("*TCombobox*Listbox.foreground", p["text"])
        root.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
        root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        root.option_add("*TCombobox*Listbox.font", base)
    except tk.TclError:
        pass

    style.configure(
        "Treeview", background=p["tree_bg"], fieldbackground=p["tree_bg"],
        foreground=p["text"], rowheight=28, bordercolor=p["border"], font=base,
    )
    style.configure(
        "Treeview.Heading", background=p["tree_heading_bg"], foreground=p["text"],
        font=("Segoe UI Semibold", 10), relief="flat", padding=6,
    )
    style.map("Treeview.Heading", background=[("active", p["btn_hover"])])


ADVANCED_CLOSED = "GA / MA settings and weights  \u25b8"
ADVANCED_OPEN = "GA / MA settings and weights  \u25be"


class AkariApp(ttk.Frame):
    """Main window: board and result on the left, controls on the right."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.theme_mode = "light"
        apply_theme(master, self.theme_mode)
        self._icon_image: Optional[tk.PhotoImage] = None
        self._install_window_icon(master)
        self.pack(fill="both", expand=True)

        self.puzzle: Optional[Puzzle] = None
        self.result: Optional[SolverResult] = None
        self._holder = _ResultHolder()
        self._worker: Optional[threading.Thread] = None
        self._comparison_window: Optional[ComparisonWindow] = None
        self.edit_var = tk.BooleanVar(value=False)
        self._geom: Optional[tuple[int, int, int]] = None
        self._hover_cell: Optional[Cell] = None
        self._last_analysis: Optional[BoardAnalysis] = None
        self._hard_index = 0
        self._is_busy = False

        self.vars: dict[str, tk.StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        self.result_vars: dict[str, tk.StringVar] = {}
        self.level_buttons: list[ttk.Button] = []
        self._hover_buttons: list[tuple[ttk.Button, str]] = []

        self._idle_clear_id: Optional[str] = None
        self._build_widgets()
        self._update_field_states()
        self._clear_algo_selection()
        self._idle_clear_id = self.after_idle(self._clear_algo_selection)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._load_default_puzzle()

    def _on_destroy(self, event) -> None:
        if event.widget is not self:
            return
        if self._idle_clear_id is not None:
            try:
                self.after_cancel(self._idle_clear_id)
            except tk.TclError:
                pass
            self._idle_clear_id = None
        try:
            self.progress.stop()
        except tk.TclError:
            pass

    def _palette(self) -> dict[str, str]:
        return THEMES.get(self.theme_mode, THEMES["light"])

    def _install_window_icon(self, master: tk.Misc) -> None:
        """Replace the default Tk feather icon with a programmatic Akari bulb."""
        try:
            toplevel = master.winfo_toplevel()
            icon = _create_bulb_icon(toplevel, size=32)
            self._icon_image = icon
            setattr(toplevel, "_akari_icon", icon)
            toplevel.iconphoto(isinstance(toplevel, tk.Tk), icon)
        except tk.TclError:
            pass

    def _bind_button_hover(self, button: ttk.Button, base_style: str) -> None:
        """Subtle <Enter>/<Leave> style and cursor transition on action buttons."""
        hover_style = f"Hover.{base_style}"
        self._hover_buttons.append((button, base_style))

        def on_enter(_event) -> None:
            if button.instate(["!disabled"]):
                button.configure(style=hover_style, cursor="hand2")

        def on_leave(_event) -> None:
            button.configure(style=base_style, cursor="")

        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)

    def _reset_button_hovers(self) -> None:
        for button, base_style in self._hover_buttons:
            button.configure(style=base_style, cursor="")

    def _clear_algo_selection(self) -> None:
        self._idle_clear_id = None
        try:
            if self.winfo_exists():
                self.algo_box.selection_clear()
        except tk.TclError:
            pass

    def _on_algo_selected(self, _event=None) -> None:
        self._clear_algo_selection()
        self._update_field_states()

    @staticmethod
    def _make_card(parent: tk.Misc, title: str) -> ttk.Frame:
        """A bordered card with a small coloured title; caller places it."""
        card = ttk.Frame(parent, style="Card.TFrame", padding=12)
        ttk.Label(card, text=title.upper(), style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 8),
        )
        return card

    def _build_widgets(self) -> None:
        p = self._palette()
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._header = tk.Frame(self, background=p["header_bg"])
        self._header.grid(row=0, column=0, columnspan=2, sticky="ew")
        self._header_title = tk.Label(
            self._header, text="Akari Solver", font=("Segoe UI Semibold", 15),
            foreground=p["header_fg"], background=p["header_bg"],
        )
        self._header_title.pack(side="left", padx=(18, 12), pady=10)
        self._header_subtitle = tk.Label(
            self._header, text="Light Up puzzles  \u00b7  Backtracking  \u00b7  GA  \u00b7  MA",
            font=("Segoe UI", 10), foreground=p["header_sub"],
            background=p["header_bg"],
        )
        self._header_subtitle.pack(side="left")

        self.theme_button = tk.Button(
            self._header, text="\u263e Dark", font=("Segoe UI Semibold", 9),
            background=p["header_btn_bg"], foreground=p["header_btn_fg"],
            activebackground=p["header_btn_hover"],
            activeforeground=p["header_btn_fg"],
            relief="flat", borderwidth=0, highlightthickness=1,
            highlightbackground=p["header_btn_border"],
            highlightcolor=p["header_btn_border"],
            padx=11, pady=4, command=self.toggle_theme,
        )
        self.theme_button.pack(side="right", padx=(0, 16), pady=8)
        self.theme_button.bind(
            "<Enter>",
            lambda _e: self.theme_button.configure(
                background=self._palette()["header_btn_hover"], cursor="hand2",
            ),
        )
        self.theme_button.bind(
            "<Leave>",
            lambda _e: self.theme_button.configure(
                background=self._palette()["header_btn_bg"], cursor="",
            ),
        )

        left = ttk.Frame(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=14)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        board_card = ttk.Frame(left, style="Card.TFrame", padding=(12, 10, 12, 12))
        board_card.grid(row=0, column=0, sticky="nsew")
        board_card.columnconfigure(0, weight=1)
        board_card.rowconfigure(2, weight=1)

        board_head = ttk.Frame(board_card, style="Inner.TFrame")
        board_head.grid(row=0, column=0, sticky="ew")
        ttk.Label(board_head, text="BOARD", style="CardTitle.TLabel").pack(side="left")
        ttk.Label(board_head, text="\u00b7", style="Muted.TLabel").pack(
            side="left", padx=6,
        )
        self.board_title_var = tk.StringVar(value="No puzzle loaded")
        ttk.Label(
            board_head, textvariable=self.board_title_var, style="BoardTitle.TLabel",
        ).pack(side="left")
        self.clear_bulbs_button = ttk.Button(
            board_head, text="Clear bulbs", style="Small.TButton",
            command=self._on_clear_bulbs,
        )
        self.clear_bulbs_button.pack(side="right")
        self._bind_button_hover(self.clear_bulbs_button, "Small.TButton")

        self._board_divider = tk.Frame(board_card, height=1, background=p["divider"])
        self._board_divider.grid(row=1, column=0, sticky="ew", pady=(8, 8))

        self.canvas = tk.Canvas(
            board_card, width=520, height=420, background=p["card"],
            highlightthickness=0,
        )
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self._redraw())
        self.canvas.bind("<Button-1>", lambda e: self._on_canvas_click(e, 1))
        self.canvas.bind("<Button-3>", lambda e: self._on_canvas_click(e, -1))
        self.canvas.bind("<Button-2>", lambda e: self._on_canvas_click(e, -1))
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

        result_card = ttk.Frame(left, style="Card.TFrame", padding=12)
        result_card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self._result_head = ttk.Frame(result_card, style="Inner.TFrame")
        self._result_head.pack(fill="x", pady=(0, 8))
        ttk.Label(self._result_head, text="RESULT", style="CardTitle.TLabel").pack(
            side="left",
        )
        self.badge = tk.Label(
            self._result_head, font=("Segoe UI Semibold", 9), padx=10, pady=1,
        )

        self.progress = ttk.Progressbar(
            result_card, mode="indeterminate", style="Slim.Horizontal.TProgressbar",
        )

        row_labels = dict(RESULT_ROWS)
        primary_row = ttk.Frame(result_card, style="Inner.TFrame")
        primary_row.pack(fill="x", pady=(0, 10))
        for column, key in enumerate(PRIMARY_RESULT_KEYS):
            primary_row.columnconfigure(column, weight=1, uniform="primary_tile")
            tile = ttk.Frame(
                primary_row, style="MetricTile.TFrame", padding=(10, 6),
            )
            tile.grid(
                row=0, column=column, sticky="ew",
                padx=(0 if column == 0 else 8, 0),
            )
            ttk.Label(
                tile, text=row_labels[key].upper(), style="MetricLabel.TLabel",
            ).pack(anchor="w")
            var = tk.StringVar(value="\u2014")
            ttk.Label(tile, textvariable=var, style="MetricValue.TLabel").pack(
                anchor="w", pady=(2, 0),
            )
            self.result_vars[key] = var

        secondary_rows = [
            (key, label) for key, label in RESULT_ROWS
            if key not in PRIMARY_RESULT_KEYS
        ]
        secondary = ttk.Frame(result_card, style="Inner.TFrame")
        secondary.pack(fill="x")
        per_row = 4
        for column in range(per_row):
            secondary.columnconfigure(column, weight=1, uniform="secondary_tile")
        for index, (key, label) in enumerate(secondary_rows):
            tile = ttk.Frame(secondary, style="Inner.TFrame")
            tile.grid(
                row=index // per_row, column=index % per_row, sticky="w",
                padx=(0, 12), pady=(0, 6),
            )
            ttk.Label(tile, text=label, style="Muted.TLabel").pack(anchor="w")
            var = tk.StringVar(value="\u2014")
            ttk.Label(tile, textvariable=var, style="Value.TLabel").pack(anchor="w")
            self.result_vars[key] = var

        self.message_var = tk.StringVar(value="")
        ttk.Label(
            result_card, textvariable=self.message_var, style="Muted.TLabel",
            wraplength=560, justify="left",
        ).pack(anchor="w", pady=(2, 0))

        side = ttk.Frame(self)
        side.grid(row=1, column=1, sticky="ns", padx=(8, 16), pady=14)

        puzzle_card = self._make_card(side, "Puzzle")
        puzzle_card.pack(fill="x", pady=(0, 10))
        self.puzzle_info = tk.StringVar(value="No puzzle loaded")
        ttk.Label(
            puzzle_card, textvariable=self.puzzle_info, style="Card.TLabel",
            wraplength=300, justify="left", font=("Segoe UI Semibold", 10),
        ).pack(anchor="w")
        ttk.Label(
            puzzle_card, text="Generate a random puzzle (always solvable)",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(10, 4))
        levels = ttk.Frame(puzzle_card, style="Inner.TFrame")
        levels.pack(fill="x")
        for column, (label, (rows, cols)) in enumerate(LEVELS.items()):
            levels.columnconfigure(column, weight=1, uniform="level")
            button = ttk.Button(
                levels, text=f"{label}  {rows}\u00d7{cols}", style="Level.TButton",
                command=lambda name=label: self._on_generate(name),
            )
            button.grid(
                row=0, column=column, sticky="ew",
                padx=(0 if column == 0 else 4, 0),
            )
            self._bind_button_hover(button, "Level.TButton")
            self.level_buttons.append(button)

        self.stress_button = ttk.Button(
            puzzle_card, text="Hard (stress)  \u00b7  load benchmark",
            style="Stress.TButton", command=self._on_load_hard_stress,
        )
        self.stress_button.pack(fill="x", pady=(6, 0))
        self._bind_button_hover(self.stress_button, "Stress.TButton")

        files = ttk.Frame(puzzle_card, style="Inner.TFrame")
        files.pack(fill="x", pady=(10, 0))
        files.columnconfigure(0, weight=1, uniform="file")
        files.columnconfigure(1, weight=1, uniform="file")
        self.open_button = ttk.Button(
            files, text="Open file\u2026", command=self._on_open,
        )
        self.open_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._bind_button_hover(self.open_button, "TButton")
        self.save_button = ttk.Button(
            files, text="Save\u2026", command=self._on_save,
        )
        self.save_button.grid(row=0, column=1, sticky="ew")
        self._bind_button_hover(self.save_button, "TButton")

        editor = ttk.Frame(puzzle_card, style="Inner.TFrame")
        editor.pack(fill="x", pady=(10, 0))
        self.edit_check = ttk.Checkbutton(
            editor, text="Edit cells", variable=self.edit_var,
            command=self._on_edit_toggle, style="Card.TCheckbutton",
        )
        self.edit_check.pack(side="left")
        self.new_button = ttk.Button(
            editor, text="Blank grid\u2026", command=self._on_new,
        )
        self.new_button.pack(side="right")
        self._bind_button_hover(self.new_button, "TButton")
        ttk.Label(
            puzzle_card, style="Muted.TLabel", wraplength=300, justify="left",
            text="Edit mode: click a cell to cycle  .  #  0-4  (right-click goes back).",
        ).pack(anchor="w", pady=(4, 0))

        solver_card = self._make_card(side, "Solver")
        solver_card.pack(fill="x", pady=(0, 10))
        basic = ttk.Frame(solver_card, style="Inner.TFrame")
        basic.pack(fill="x")
        self.advanced_frame = ttk.Frame(solver_card, style="Inner.TFrame")

        ttk.Label(basic, text="Algorithm", style="Card.TLabel").grid(
            row=0, column=0, sticky="w", pady=3,
        )
        self.algo_var = tk.StringVar(value=next(iter(ALGORITHMS)))
        self.algo_box = ttk.Combobox(
            basic, textvariable=self.algo_var, values=list(ALGORITHMS),
            state="readonly", width=14,
        )
        self.algo_box.grid(row=0, column=1, sticky="w", pady=3, padx=(10, 0))
        self.algo_box.bind("<<ComboboxSelected>>", self._on_algo_selected)
        self.algo_box.bind("<FocusOut>", lambda _e: self._clear_algo_selection())

        basic_row, advanced_row = 1, 0
        for key, label, default, hint in FIELD_SPECS:
            parent = basic if key in BASIC_FIELDS else self.advanced_frame
            row = basic_row if key in BASIC_FIELDS else advanced_row
            var = tk.StringVar(value=default)
            ttk.Label(parent, text=label, style="Card.TLabel").grid(
                row=row, column=0, sticky="w", pady=3,
            )
            entry = ttk.Entry(parent, textvariable=var, width=10)
            entry.grid(row=row, column=1, sticky="w", pady=3, padx=(10, 0))
            if hint:
                ttk.Label(parent, text=hint, style="Muted.TLabel").grid(
                    row=row, column=2, sticky="w", padx=(8, 0),
                )
            if key in BASIC_FIELDS:
                basic_row += 1
            else:
                advanced_row += 1
            self.vars[key] = var
            self.entries[key] = entry

        # Operator options: compact 2-column sub-grid inside the collapsible
        # panel so expanding it keeps the sidebar height manageable.
        ops_frame = ttk.Frame(self.advanced_frame, style="Inner.TFrame")
        ops_frame.grid(
            row=advanced_row, column=0, columnspan=3, sticky="ew", pady=(6, 0),
        )
        ops_frame.columnconfigure(0, weight=1, uniform="op_col")
        ops_frame.columnconfigure(1, weight=1, uniform="op_col")
        for idx, (key, label, default, allowed) in enumerate(OPERATOR_SPECS):
            var = tk.StringVar(value=default)
            if allowed:
                cell = ttk.Frame(ops_frame, style="Inner.TFrame")
                cell.grid(
                    row=idx // 2, column=idx % 2, sticky="ew",
                    padx=(0 if idx % 2 == 0 else 8, 0), pady=2,
                )
                ttk.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w")
                widget = ttk.Combobox(
                    cell, textvariable=var, values=allowed,
                    state="readonly", width=13,
                )
                widget.pack(fill="x", pady=(1, 0))
            else:
                cell = ttk.Frame(ops_frame, style="Inner.TFrame")
                cell.grid(
                    row=idx // 2, column=0, columnspan=2, sticky="w", pady=(4, 0),
                )
                ttk.Label(cell, text=label, style="Card.TLabel").pack(side="left")
                widget = ttk.Spinbox(
                    cell, textvariable=var, from_=0, to=50,
                    increment=1, width=5,
                )
                widget.pack(side="left", padx=(10, 0))
            self.vars[key] = var
            self.entries[key] = widget
        advanced_row += 1

        self.advanced_toggle = ttk.Button(
            solver_card, text=ADVANCED_CLOSED, style="Link.TButton",
            command=self._toggle_advanced,
        )
        self.advanced_toggle.pack(anchor="w", pady=(6, 0))
        self._bind_button_hover(self.advanced_toggle, "Link.TButton")

        run_row = ttk.Frame(side)
        run_row.pack(fill="x")
        run_row.columnconfigure(0, weight=1, uniform="run")
        run_row.columnconfigure(1, weight=1, uniform="run")
        self.run_button = ttk.Button(
            run_row, text="Run", style="Accent.TButton", command=self._on_run,
        )
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._bind_button_hover(self.run_button, "Accent.TButton")
        self.compare_button = ttk.Button(
            run_row, text="Compare all", style="Outline.TButton",
            command=self._on_compare,
        )
        self.compare_button.grid(row=0, column=1, sticky="ew")
        self._bind_button_hover(self.compare_button, "Outline.TButton")
        self.status_var = tk.StringVar(value="Pick a level or open a puzzle, then press Run.")
        self.status_label = ttk.Label(
            side, textvariable=self.status_var, style="Status.TLabel",
            wraplength=320, justify="left",
        )
        self.status_label.pack(anchor="w", pady=(8, 0))

    def toggle_theme(self) -> None:
        """Switch smoothly between Light and Dark themes."""
        self.theme_mode = "dark" if self.theme_mode == "light" else "light"
        self._apply_current_theme()

    def _apply_current_theme(self) -> None:
        p = self._palette()
        apply_theme(self.winfo_toplevel(), self.theme_mode)
        self._header.configure(background=p["header_bg"])
        self._header_title.configure(
            background=p["header_bg"], foreground=p["header_fg"],
        )
        self._header_subtitle.configure(
            background=p["header_bg"], foreground=p["header_sub"],
        )
        self.theme_button.configure(
            text="\u2600 Light" if self.theme_mode == "dark" else "\u263e Dark",
            background=p["header_btn_bg"], foreground=p["header_btn_fg"],
            activebackground=p["header_btn_hover"],
            activeforeground=p["header_btn_fg"],
            highlightbackground=p["header_btn_border"],
            highlightcolor=p["header_btn_border"],
        )
        self._board_divider.configure(background=p["divider"])
        self.canvas.configure(background=p["card"])
        self._redraw()
        win = self._comparison_window
        if win is not None:
            try:
                if win.winfo_exists():
                    win.apply_theme_colors(self.theme_mode)
            except tk.TclError:
                pass

    def _sync_clear_button(self) -> None:
        can_clear = (not self._is_busy) and (self.result is not None)
        self.clear_bulbs_button.state(["!disabled"] if can_clear else ["disabled"])
        if not can_clear:
            self.clear_bulbs_button.configure(style="Small.TButton", cursor="")

    def _on_clear_bulbs(self) -> None:
        """Clear the current solution from the board without reloading the puzzle."""
        if self._busy() or self.puzzle is None or self.result is None:
            return
        self.result = None
        self._clear_result_panel()
        self.status_var.set("Bulbs cleared. Press Run.")
        self._redraw()

    def _on_load_hard_stress(self) -> None:
        """Quick-load the next benchmark puzzle from ``puzzles/hard/``."""
        if self._busy():
            return
        files = list_hard_puzzles()
        if not files:
            messagebox.showinfo(
                "No stress puzzles",
                f"No puzzle files were found in {HARD_PUZZLES_DIR}.",
            )
            return
        index = self._hard_index % len(files)
        path = files[index]
        self._hard_index = (index + 1) % len(files)
        try:
            puzzle = load_puzzle(path)
        except (PuzzleFormatError, OSError, UnicodeDecodeError) as exc:
            messagebox.showerror("Cannot open stress puzzle", str(exc))
            return
        self.set_puzzle(puzzle)
        self.status_var.set(
            f"Loaded stress instance ({index + 1}/{len(files)}): "
            f"{puzzle.name}. Press Run."
        )

    def _toggle_advanced(self) -> None:
        """Show or hide the GA/MA fields and the weights."""
        if self.advanced_frame.winfo_manager():
            self.advanced_frame.pack_forget()
            self.advanced_toggle.config(text=ADVANCED_CLOSED)
        else:
            self.advanced_frame.pack(
                fill="x", pady=(6, 0), after=self.advanced_toggle,
            )
            self.advanced_toggle.config(text=ADVANCED_OPEN)

    def _update_field_states(self) -> None:
        """Enable only the fields the selected algorithm reads."""
        used = FIELDS_USED.get(self.algo_var.get(), set(self.entries))
        for key, entry in self.entries.items():
            entry.state(["!disabled"] if key in used else ["disabled"])

    def _load_default_puzzle(self) -> None:
        try:
            self.set_puzzle(load_puzzle(DEFAULT_PUZZLE))
        except (OSError, PuzzleFormatError):
            self._redraw()

    def set_puzzle(self, puzzle: Puzzle) -> None:
        """Show ``puzzle`` and forget any previous result."""
        self.puzzle = puzzle
        self.result = None
        self._hover_cell = None
        self.board_title_var.set(f"{puzzle.name}  ({puzzle.rows}\u00d7{puzzle.cols})")
        self.puzzle_info.set(
            f"{puzzle.name}  ({puzzle.rows}\u00d7{puzzle.cols})\n"
            f"difficulty: {puzzle.difficulty}   expected: {puzzle.expected}"
        )
        self._clear_result_panel()
        self.status_var.set("Puzzle loaded. Press Run.")
        self._redraw()

    def _on_open(self) -> None:
        initial = PUZZLES_DIR if PUZZLES_DIR.is_dir() else Path.cwd()
        filename = filedialog.askopenfilename(
            title="Open puzzle",
            initialdir=str(initial),
            filetypes=[("Puzzle files", "*.txt"), ("All files", "*.*")],
        )
        if not filename:
            return
        try:
            puzzle = load_puzzle(filename)
        except (PuzzleFormatError, OSError, UnicodeDecodeError) as exc:
            messagebox.showerror("Cannot open puzzle", str(exc))
            return
        self.set_puzzle(puzzle)

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _set_busy(self, busy: bool) -> None:
        """Lock controls that mutate the puzzle or solver settings while running."""
        self._is_busy = busy
        flag = ["disabled"] if busy else ["!disabled"]
        controls = (
            self.run_button, self.compare_button, self.open_button,
            self.new_button, self.save_button, self.stress_button,
            *self.level_buttons, self.edit_check, self.algo_box,
        )
        for widget in controls:
            widget.state(flag)
        if busy:
            self._reset_button_hovers()
            for entry in self.entries.values():
                entry.state(["disabled"])
            if not self.progress.winfo_manager():
                self.progress.pack(fill="x", pady=(0, 8), after=self._result_head)
            self.progress.start(14)
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self._update_field_states()
        self._sync_clear_button()

    def _on_edit_toggle(self) -> None:
        self.canvas.config(cursor="hand2" if self.edit_var.get() else "")
        self._draw_hover()

    def _on_canvas_motion(self, event) -> None:
        if self.puzzle is None or self._geom is None:
            self._on_canvas_leave()
            return
        cell = cell_at(
            event.x, event.y, *self._geom, self.puzzle.rows, self.puzzle.cols,
        )
        if cell is not None and not (
            self.edit_var.get() or self.puzzle.raw_grid[cell[0]][cell[1]] == "."
        ):
            cell = None
        if cell == self._hover_cell:
            return
        self._hover_cell = cell
        self._draw_hover()

    def _on_canvas_leave(self, _event=None) -> None:
        if self._hover_cell is not None:
            self._hover_cell = None
            self.canvas.delete("hover_highlight")

    def _draw_hover(self) -> None:
        """Draw a subtle hover highlight over the hovered white/editable cell."""
        canvas = self.canvas
        canvas.delete("hover_highlight")
        cell = self._hover_cell
        puzzle = self.puzzle
        if cell is None or puzzle is None or self._geom is None:
            return
        row, col = cell
        if not (0 <= row < puzzle.rows and 0 <= col < puzzle.cols):
            return
        char = puzzle.raw_grid[row][col]
        if not (self.edit_var.get() or char == "."):
            return

        left, top, size = self._geom
        x0, y0 = left + col * size, top + row * size
        x1, y1 = x0 + size, y0 + size
        p = self._palette()
        analysis = self._last_analysis
        if char == ".":
            if analysis is not None and cell in analysis.lit:
                fill = p["hover_lit"]
            elif analysis is not None and cell in analysis.unlit:
                fill = p["hover_unlit"]
            else:
                fill = p["hover_white"]
        else:
            fill = p["hover_black"]

        canvas.create_rectangle(
            x0 + 1, y0 + 1, x1 - 1, y1 - 1,
            fill=fill, outline=p["hover_outline"], width=2,
            tags=("hover_highlight",),
        )
        if canvas.find_withtag("fg"):
            canvas.tag_lower("hover_highlight", "fg")

    def _replace_grid(self, grid: tuple[str, ...], name: str) -> None:
        """Show an edited grid. Editing makes any known answer stale."""
        self.set_puzzle(grid_to_puzzle(grid, name, "custom", "unknown"))
        self.status_var.set("Edited puzzle. Press Run or Save.")

    def _on_canvas_click(self, event, step: int) -> None:
        if not self.edit_var.get() or self.puzzle is None or self._geom is None:
            return
        if self._busy():
            return
        cell = cell_at(
            event.x, event.y, *self._geom, self.puzzle.rows, self.puzzle.cols
        )
        if cell is None:
            return
        grid = edit_grid(self.puzzle.raw_grid, cell[0], cell[1], step)
        self._replace_grid(grid, self.puzzle.name)

    def _ask_size(self, title: str) -> Optional[tuple[int, int]]:
        """Ask for rows and columns; None if the person cancels."""
        rows = simpledialog.askinteger(
            title, f"Rows (1-{MAX_SIZE}):",
            initialvalue=3, minvalue=1, maxvalue=MAX_SIZE, parent=self,
        )
        if rows is None:
            return None
        cols = simpledialog.askinteger(
            title, f"Columns (1-{MAX_SIZE}):",
            initialvalue=rows, minvalue=1, maxvalue=MAX_SIZE, parent=self,
        )
        if cols is None:
            return None
        return rows, cols

    def _on_new(self) -> None:
        if self._busy():
            return
        size = self._ask_size("Blank grid")
        if size is None:
            return
        self._replace_grid(blank_grid(*size), "custom")
        self.edit_var.set(True)
        self._on_edit_toggle()

    def _on_generate(self, level: str) -> None:
        """A level button: generate a puzzle of that level's size."""
        if self._busy():
            return
        rows, cols = LEVELS[level]
        self._show_generated(rows, cols, random.Random(), level)

    def _show_generated(
        self, rows: int, cols: int, rng: random.Random, level: Optional[str] = None
    ) -> None:
        """Show a new random puzzle that is guaranteed to have a solution."""
        grid, _planted = generate_grid(rows, cols, rng)
        difficulty = level.lower() if level else "custom"
        self.set_puzzle(
            grid_to_puzzle(grid, f"random_{rows}x{cols}", difficulty, "solvable")
        )
        kind = f"{level} puzzle" if level else "puzzle"
        self.status_var.set(f"Random {kind} (it has a solution). Press Run.")

    def _on_save(self) -> None:
        if self.puzzle is None or self._busy():
            return
        custom = PUZZLES_DIR / "custom"
        initial = custom if custom.is_dir() else (
            PUZZLES_DIR if PUZZLES_DIR.is_dir() else Path.cwd()
        )
        filename = filedialog.asksaveasfilename(
            title="Save puzzle", initialdir=str(initial),
            defaultextension=".txt",
            filetypes=[("Puzzle files", "*.txt"), ("All files", "*.*")],
        )
        if not filename:
            return
        try:
            saved = write_puzzle(Path(filename), self.puzzle)
        except OSError as exc:
            messagebox.showerror("Cannot save puzzle", str(exc))
            return
        self.set_puzzle(saved)
        self.status_var.set(f"Saved to {filename}")

    def _active_field_keys(self) -> set[str]:
        """Return parameter keys that are currently both visible and enabled."""
        used = FIELDS_USED.get(self.algo_var.get(), set(self.vars))
        if not self.advanced_frame.winfo_manager():
            return used & set(BASIC_FIELDS)
        return used

    def _build_ui_config(self) -> SolverConfig:
        """Build a SolverConfig from currently active (visible & enabled) fields.

        Hidden or algorithm-disabled fields fall back to their defaults so
        switching algorithms or collapsing the advanced panel never triggers
        unexpected validation errors from fields the user cannot edit.
        """
        active = self._active_field_keys()
        defaults = {key: default for key, _label, default, _hint in FIELD_SPECS}
        defaults.update(OPERATOR_DEFAULTS)
        return build_config({
            key: var.get() if key in active else defaults[key]
            for key, var in self.vars.items()
        })

    def _on_run(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        if self.puzzle is None:
            messagebox.showinfo("No puzzle", "Open a puzzle first.")
            return
        try:
            config = self._build_ui_config()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        algorithm = self.algo_var.get()
        self._holder.take()
        self._set_busy(True)
        self.status_var.set(
            f"Running {algorithm} (time limit {config.time_limit:g} s)..."
        )
        self._worker = threading.Thread(
            target=self._work, args=(self.puzzle, algorithm, config), daemon=True,
        )
        self._worker.start()
        self.after(POLL_MS, self._poll)

    def _work(self, puzzle: Puzzle, algorithm: str, config: SolverConfig) -> None:
        """Worker thread: no widget access, only run_one and the holder."""
        try:
            self._holder.put("ok", run_one(puzzle, algorithm, config))
        except Exception as exc:
            self._holder.put("error", exc)

    def _poll(self) -> None:
        """UI thread: check the holder; redraw when a result has appeared."""
        item = self._holder.take()
        if item is None:
            if self._worker is not None and not self._worker.is_alive():
                # Re-check once in case the worker delivered right before exit.
                item = self._holder.take()
            if item is None:
                if self._worker is None or not self._worker.is_alive():
                    self._worker = None
                    self._set_busy(False)
                    self.result = None
                    self._clear_result_panel()
                    text = "Worker thread terminated unexpectedly without returning a result."
                    self.status_var.set("Run failed.")
                    self.message_var.set(text)
                    self._redraw()
                    return
                self.after(POLL_MS, self._poll)
                return

        kind, payload = item
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
        self._set_busy(False)
        if kind == "ok":
            self.result = payload
            self._show_result(payload)
            self.status_var.set(f"Finished: {payload.status}")
        elif kind == "compare":
            self._finish_comparison(*payload)
            return
        else:
            self.result = None
            self._clear_result_panel()
            text = f"{type(payload).__name__}: {payload}"
            self.status_var.set("Run failed.")
            self.message_var.set(text)
            messagebox.showerror("Run failed", text)
        self._redraw()

    def _on_compare(self) -> None:
        if self._busy():
            return
        if self.puzzle is None:
            messagebox.showinfo("No puzzle", "Open a puzzle first.")
            return
        try:
            config = self._build_ui_config()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self._holder.take()
        self._set_busy(True)
        self.status_var.set(
            f"Comparing {len(ALGORITHMS)} algorithms on the same seed "
            f"(up to {config.time_limit:g} s each)..."
        )
        self._worker = threading.Thread(
            target=self._compare_work, args=(self.puzzle, config), daemon=True,
        )
        self._worker.start()
        self.after(POLL_MS, self._poll)

    def _compare_work(self, puzzle: Puzzle, config: SolverConfig) -> None:
        """Worker thread: no widget access, only run_comparison and the holder."""
        try:
            self._holder.put("compare", run_comparison(puzzle, config))
        except Exception as exc:
            self._holder.put("error", exc)

    def _finish_comparison(
        self, runs: list[ComparisonRun], errors: dict[str, str]
    ) -> None:
        """UI thread: show the winner on the board and open the comparison window."""
        if not runs:
            self.result = None
            self._clear_result_panel()
            text = "; ".join(f"{name}: {why}" for name, why in errors.items())
            self.status_var.set("Comparison failed.")
            self.message_var.set(text)
            messagebox.showerror("Comparison failed", text or "No algorithm ran.")
            self._redraw()
            return

        winner = pick_winner(runs)
        shown_name, shown = next(
            ((n, r) for n, r in runs if n == winner), runs[0]
        )
        self.result = shown
        self._show_result(shown)
        if errors:
            self.message_var.set(
                "Not run: " + "; ".join(f"{n}: {why}" for n, why in errors.items())
            )
        self.status_var.set(
            "Comparison finished. " + comparison_summary(runs, errors).rstrip(".")
            + f". The board and result panel show {shown_name}."
        )
        self._redraw()
        existing = self._comparison_window
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.destroy()
            except tk.TclError:
                pass
        win = ComparisonWindow(
            self.winfo_toplevel(), self.puzzle, runs, errors, theme=self.theme_mode,
        )
        self._comparison_window = win
        win.bind(
            "<Destroy>",
            lambda e, w=win: setattr(self, "_comparison_window", None)
            if e.widget is w and self._comparison_window is w
            else None,
        )
        win.lift()

    def _clear_result_panel(self) -> None:
        for var in self.result_vars.values():
            var.set("\u2014")
        self.message_var.set("")
        self._set_badge("")
        self._sync_clear_button()

    def _show_result(self, result: SolverResult) -> None:
        for key, text in format_result(result).items():
            self.result_vars[key].set(text)
        self.message_var.set(result.message)
        self._set_badge(result.status)
        self._sync_clear_button()

    def _set_badge(self, status: str) -> None:
        """Show the status as a coloured badge in the result header, or hide it."""
        if not status:
            self.badge.pack_forget()
            return
        background, foreground = status_colors(status)
        self.badge.config(text=status, background=background, foreground=foreground)
        self.badge.pack(side="right")

    def _redraw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        p = self._palette()

        puzzle = self.puzzle
        self._geom = None
        self._last_analysis = None
        if puzzle is None:
            canvas.create_text(
                width // 2, height // 2, text="Pick a level or open a puzzle",
                fill=p["muted"], font=("Segoe UI", 14),
            )
            return

        margin = 14
        size = max(8, min((width - 2 * margin) // puzzle.cols,
                          (height - 2 * margin) // puzzle.rows))
        left = (width - size * puzzle.cols) // 2
        top = (height - size * puzzle.rows) // 2
        self._geom = (left, top, size)
        right, bottom = left + size * puzzle.cols, top + size * puzzle.rows

        placement = self.result.placement if self.result is not None else set()
        analysis = (
            analyse_placement(puzzle, placement) if self.result is not None else None
        )
        self._last_analysis = analysis

        canvas.create_rectangle(
            left - 4, top - 4, right + 4, bottom + 4,
            fill=p["board_frame"], outline="",
        )
        for row in range(puzzle.rows):
            for col in range(puzzle.cols):
                x0, y0 = left + col * size, top + row * size
                x1, y1 = x0 + size, y0 + size
                char = puzzle.raw_grid[row][col]
                cell = (row, col)

                if char == ".":
                    fill = p["white"]
                    if analysis is not None:
                        if cell in analysis.lit:
                            fill = p["lit"]
                        elif cell in analysis.unlit:
                            fill = p["unlit"]
                else:
                    fill = p["black"]
                canvas.create_rectangle(
                    x0, y0, x1, y1, fill=fill, outline=p["grid"],
                )

                if char in "01234":
                    bad = analysis is not None and cell in analysis.violated_numbers
                    canvas.create_text(
                        (x0 + x1) // 2, (y0 + y1) // 2, text=char,
                        fill=p["number_bad"] if bad else p["number"],
                        font=("Segoe UI", max(8, int(size * 0.5)), "bold"),
                        tags=("fg",),
                    )

                if cell in placement:
                    in_conflict = (
                        analysis is not None and cell in analysis.conflict_bulbs
                    )
                    self._draw_bulb(
                        (x0 + x1) / 2, (y0 + y1) / 2, size * 0.3, in_conflict,
                    )
        self._draw_hover()

    def _draw_bulb(self, cx: float, cy: float, radius: float, conflict: bool) -> None:
        """A bulb with a layered radial glow halo and crisp specular highlight."""
        p = self._palette()
        if conflict:
            halo_outer = p["conflict_glow_outer"]
            halo_mid = p["conflict_glow_mid"]
            halo_inner = p["conflict_glow_inner"]
            body = p["conflict_body"]
            core = p["conflict_core"]
            edge = p["conflict_edge"]
            shine = p["conflict_shine"]
        else:
            halo_outer = p["bulb_glow_outer"]
            halo_mid = p["bulb_glow_mid"]
            halo_inner = p["bulb_glow_inner"]
            body = p["bulb_body"]
            core = p["bulb_core"]
            edge = p["bulb_edge"]
            shine = p["bulb_shine"]

        canvas = self.canvas
        for scale, color in (
            (1.56, halo_outer),
            (1.32, halo_mid),
            (1.13, halo_inner),
        ):
            r = radius * scale
            canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                fill=color, outline="", tags=("fg",),
            )

        body_r = radius * 0.96
        canvas.create_oval(
            cx - body_r, cy - body_r, cx + body_r, cy + body_r,
            fill=body, outline=edge, width=max(1.2, radius * 0.14), tags=("fg",),
        )
        core_r = radius * 0.68
        core_dx = -radius * 0.08
        core_dy = -radius * 0.08
        canvas.create_oval(
            cx + core_dx - core_r, cy + core_dy - core_r,
            cx + core_dx + core_r, cy + core_dy + core_r,
            fill=core, outline="", tags=("fg",),
        )
        canvas.create_oval(
            cx - radius * 0.56, cy - radius * 0.62,
            cx - radius * 0.12, cy - radius * 0.18,
            fill=shine, outline="", tags=("fg",),
        )
        canvas.create_oval(
            cx - radius * 0.05, cy - radius * 0.64,
            cx + radius * 0.12, cy - radius * 0.47,
            fill=shine, outline="", tags=("fg",),
        )


class ComparisonWindow(tk.Toplevel):
    """The "Compare all" result: table, fastest solver and a convergence chart."""

    def __init__(
        self, master: tk.Misc, puzzle: Puzzle,
        runs: list[ComparisonRun], errors: dict[str, str],
        theme: str = "light",
    ) -> None:
        super().__init__(master)
        self.runs = runs
        self._theme = theme if theme in THEMES else "light"
        p = THEMES[self._theme]
        self.configure(background=p["app_bg"])
        self.title(f"Comparison - {puzzle.name} ({puzzle.rows}x{puzzle.cols})")
        self.minsize(900, 540)

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)

        ttk.Label(
            body, text=comparison_summary(runs, errors),
            font=("Segoe UI Semibold", 13),
        ).grid(row=0, column=0, sticky="w")

        keys = [key for key, _title, _width in COMPARE_COLUMNS]
        self._tree = ttk.Treeview(
            body, columns=keys, show="headings",
            height=max(1, len(runs)), selectmode="none",
        )
        for key, title, width in COMPARE_COLUMNS:
            self._tree.heading(key, text=title)
            self._tree.column(
                key, width=width, stretch=True,
                anchor="w" if key == "algorithm" else "center",
            )
        for row, (_name, result) in zip(comparison_rows(runs), runs):
            self._tree.insert(
                "", "end", values=[row[key] for key in keys], tags=(result.status,),
            )
        self._tree.grid(row=1, column=0, sticky="ew", pady=10)

        self.chart = tk.Canvas(
            body, width=660, height=260, background=p["chart_bg"],
            highlightthickness=1, highlightbackground=p["border"],
        )
        self.chart.grid(row=2, column=0, sticky="nsew")
        self.chart.bind("<Configure>", lambda _event: self._draw_chart())

        self._error_label: Optional[ttk.Label] = None
        if errors:
            self._error_label = ttk.Label(
                body, foreground=p["error_fg"], wraplength=640,
                text="Not run: " + "; ".join(f"{n}: {why}" for n, why in errors.items()),
            )
            self._error_label.grid(row=3, column=0, sticky="w", pady=(6, 0))
        close_btn = ttk.Button(body, text="Close", command=self.destroy)
        close_btn.grid(row=4, column=0, sticky="e", pady=(10, 0))
        close_btn.bind(
            "<Enter>", lambda _e: close_btn.configure(style="Hover.TButton", cursor="hand2"),
        )
        close_btn.bind(
            "<Leave>", lambda _e: close_btn.configure(style="TButton", cursor=""),
        )
        self.apply_theme_colors(self._theme)

    def apply_theme_colors(self, theme: str) -> None:
        """Update comparison window colors when Light/Dark theme toggles."""
        self._theme = theme if theme in THEMES else "light"
        p = THEMES[self._theme]
        self.configure(background=p["app_bg"])
        for status in ROW_TINTS:
            tint = p.get(f"row_{status}", ROW_TINTS[status])
            self._tree.tag_configure(status, background=tint, foreground=p["text"])
        self.chart.configure(
            background=p["chart_bg"], highlightbackground=p["border"],
        )
        if self._error_label is not None:
            self._error_label.configure(foreground=p["error_fg"])
        self._draw_chart()

    def _draw_chart(self) -> None:
        """Best weighted error per generation, one line per GA/MA run."""
        canvas = self.chart
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 120 or height < 100:
            return
        p = THEMES.get(self._theme, THEMES["light"])
        series = convergence_series(self.runs)
        if not series:
            canvas.create_text(
                width // 2, height // 2, justify="center", fill=p["chart_label"],
                text="No convergence history to draw\n(only GA and MA record it).",
                font=("Segoe UI", 11),
            )
            return

        left, right, top, bottom = 60, 24, 34, 40
        plot_w, plot_h = width - left - right, height - top - bottom
        x_count = max(len(values) for values in series.values())
        y_max, y_ticks = nice_axis(max(max(values) for values in series.values()))
        log_x = x_count >= LOG_X_FROM

        canvas.create_text(
            left, 14, anchor="w", fill=p["chart_title"],
            text="Best weighted error per generation",
            font=("Segoe UI", 10, "bold"),
        )
        small = ("Segoe UI", 8)
        for tick in y_ticks:
            y = top + plot_h * (1 - tick / y_max)
            canvas.create_line(left, y, left + plot_w, y, fill=p["chart_grid"])
            canvas.create_text(
                left - 6, y, anchor="e", fill=p["chart_label"], font=small,
                text=f"{tick:g}",
            )
        canvas.create_line(left, top, left, top + plot_h, fill=p["chart_axis"])
        canvas.create_line(
            left, top + plot_h, left + plot_w, top + plot_h, fill=p["chart_axis"],
        )
        for generation, position in x_ticks(x_count, log_x):
            x = left + plot_w * position
            canvas.create_line(
                x, top + plot_h, x, top + plot_h + 4, fill=p["chart_axis"],
            )
            canvas.create_text(
                x, top + plot_h + 5, anchor="n", text=str(generation),
                fill=p["chart_label"], font=small,
            )
        canvas.create_text(
            left + plot_w / 2, height - 6, anchor="s",
            text=(
                "Generation (log scale; 1 = initial population)" if log_x
                else "Generation (1 = initial population)"
            ),
            fill=p["chart_title"], font=("Segoe UI", 9),
        )

        for name, values in series.items():
            color = SERIES_COLORS.get(name, "#8e24aa")
            points = scale_points(
                values, left, top, plot_w, plot_h, y_max, x_count, log_x,
            )
            if len(points) >= 2:
                canvas.create_line(
                    *[coord for point in points for coord in point],
                    fill=color, width=2,
                )
            for x, y in (points if len(points) <= 40 else points[-1:]):
                canvas.create_oval(
                    x - 3, y - 3, x + 3, y + 3, fill=color, outline=color,
                )

        legend_x = left + plot_w
        for name in reversed(list(series)):
            item = canvas.create_text(
                legend_x, 14, anchor="e", text=f"\u25a0 {name}",
                fill=SERIES_COLORS.get(name, "#8e24aa"),
                font=("Segoe UI", 10, "bold"),
            )
            bbox = canvas.bbox(item)
            if bbox is not None:
                legend_x = bbox[0] - 14
            else:
                legend_x -= max(40, len(name) * 9 + 24)


def launch_gui() -> None:
    """Entry point called by ``main.py``: open the window and run until closed."""
    root = tk.Tk()
    root.title("Akari Solver")
    root.minsize(1040, 700)
    root.geometry("1160x760")
    AkariApp(root)
    root.mainloop()
