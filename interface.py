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
    parse_puzzle,
    visible_cells,
)
from solver_types import SOLVED, SolverConfig, SolverResult

Cell = tuple[int, int]

PUZZLES_DIR = Path(__file__).resolve().parent / "puzzles"
DEFAULT_PUZZLE = PUZZLES_DIR / "7x7" / "sample_easy.txt"
POLL_MS = 100

LEVELS: dict[str, tuple[int, int]] = {
    "Easy": (7, 7),
    "Medium": (10, 10),
    "Hard": (14, 14),
}

COLOR_APP_BG = "#f3f5fa"
COLOR_CARD = "#ffffff"
COLOR_BORDER = "#dde2ee"
COLOR_TEXT = "#1f2937"
COLOR_MUTED = "#6b7280"
COLOR_ACCENT = "#4f46e5"
COLOR_ACCENT_DARK = "#4338ca"
COLOR_HEADER = "#1e2a4a"

COLOR_WHITE = "#ffffff"
COLOR_LIT = "#ffec99"
COLOR_UNLIT = "#ffd6d6"
COLOR_BLACK = "#1f2540"
COLOR_GRID = "#c9d0e0"
COLOR_BULB = "#ffb300"
COLOR_BULB_GLOW = "#ffe082"
COLOR_BULB_SHINE = "#fff3c4"
COLOR_BULB_EDGE = "#b27c00"
COLOR_CONFLICT = "#e53935"
COLOR_CONFLICT_GLOW = "#ffcdd2"
COLOR_CONFLICT_SHINE = "#ff8a80"
COLOR_NUMBER = "#ffffff"
COLOR_NUMBER_BAD = "#ff8a80"

_COMMON = {"time_limit", "seed"}
_EVOLUTIONARY = _COMMON | {
    "population_size", "crossover_rate", "mutation_rate", "max_generations",
    "w_unlit", "w_conflicts", "w_deviation",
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


CELL_CYCLE = ".#01234"
MAX_SIZE = 14


def cycle_cell_char(char: str, step: int = 1) -> str:
    """Next (step=1) or previous (step=-1) cell type in ``CELL_CYCLE``."""
    return CELL_CYCLE[(CELL_CYCLE.index(char) + step) % len(CELL_CYCLE)]


def edit_grid(
    grid: tuple[str, ...], row: int, col: int, step: int = 1
) -> tuple[str, ...]:
    """A new grid with one cell cycled; the input grid is not modified."""
    line = grid[row]
    new_line = line[:col] + cycle_cell_char(line[col], step) + line[col + 1:]
    return grid[:row] + (new_line,) + grid[row + 1:]


def blank_grid(rows: int, cols: int) -> tuple[str, ...]:
    """An all-white grid."""
    return tuple("." * cols for _ in range(rows))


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


def puzzle_to_text(
    name: str, difficulty: str, expected: str, grid: tuple[str, ...]
) -> str:
    """Canonical puzzle file text (CONTRACTS.md C2): header, blank line, grid."""

    def clean(value: str) -> str:
        return " ".join(str(value).split()) or "unknown"

    lines = [
        f"name: {clean(name)}",
        f"difficulty: {clean(difficulty)}",
        f"expected: {clean(expected)}",
        "",
        *grid,
    ]
    return "\n".join(lines) + "\n"


def grid_to_puzzle(
    grid: tuple[str, ...], name: str, difficulty: str, expected: str
) -> Puzzle:
    """Build a Puzzle from a grid by going through the engine's own parser."""
    return parse_puzzle(puzzle_to_text(name, difficulty, expected, grid))


def write_puzzle(path: Path, puzzle: Puzzle) -> Puzzle:
    """Save ``puzzle`` in the canonical format; the name becomes the file stem.

    Returns the puzzle as saved (re-parsed from the text that was written).
    """
    saved = grid_to_puzzle(
        puzzle.raw_grid, path.stem, puzzle.difficulty, puzzle.expected
    )
    text = puzzle_to_text(
        saved.name, saved.difficulty, saved.expected, saved.raw_grid
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    return saved


def generate_grid(
    rows: int,
    cols: int,
    rng: random.Random,
    black_density: float = 0.18,
    numbered_share: float = 0.6,
) -> tuple[tuple[str, ...], set[Cell]]:
    """Random puzzle that is solvable by construction.

    1. Scatter black cells.
    2. Plant a solution: go through the white cells in random order and put a
       bulb on every cell that is not lit yet. A cell that is not lit is not
       seen by any bulb, so the new bulb never conflicts with an old one, and
       in the end every white cell is lit.
    3. Turn some black cells into numbered cells whose number is the real count
       of planted bulbs next to them.

    The planted placement is a valid solution (zero unlit, conflicts and
    deviation). Returns ``(grid, planted_bulbs)``.
    """
    base = tuple(
        "".join("#" if rng.random() < black_density else "." for _ in range(cols))
        for _ in range(rows)
    )
    puzzle = grid_to_puzzle(base, "generated", "custom", "solvable")

    whites = list(puzzle.white_cells)
    rng.shuffle(whites)
    bulbs: set[Cell] = set()
    lit: set[Cell] = set()
    for cell in whites:
        if cell not in lit:
            bulbs.add(cell)
            lit |= visible_cells(puzzle, cell)

    out = [list(line) for line in base]
    for row in range(rows):
        for col in range(cols):
            if base[row][col] != "#" or rng.random() >= numbered_share:
                continue
            count = sum(
                (row + dr, col + dc) in bulbs
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            out[row][col] = str(count)
    return tuple("".join(line) for line in out), bulbs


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


def _flat_button(
    style: ttk.Style, name: str, *, bg: str, fg: str, hover: str, pressed: str,
    border: str, off_bg: str, off_fg: str, font: tuple, padding: tuple,
) -> None:
    """Configure a flat ttk button style (clam draws its edges with light/dark)."""
    style.configure(
        name, background=bg, foreground=fg, bordercolor=border,
        lightcolor=bg, darkcolor=bg, focuscolor=bg, relief="flat",
        borderwidth=1, font=font, padding=padding,
    )
    states = [("disabled", off_bg), ("pressed", pressed), ("active", hover)]
    style.map(
        name, background=states, lightcolor=states, darkcolor=states,
        foreground=[("disabled", off_fg)],
    )


def apply_theme(root: tk.Misc) -> None:
    """Flat, light "card" look for every ttk widget (built-in clam theme)."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    base = ("Segoe UI", 10)
    root.configure(background=COLOR_APP_BG)

    style.configure(
        ".", background=COLOR_APP_BG, foreground=COLOR_TEXT, font=base,
        bordercolor=COLOR_BORDER,
    )
    style.configure(
        "Card.TFrame", background=COLOR_CARD, bordercolor=COLOR_BORDER,
        relief="solid", borderwidth=1,
    )
    style.configure("Inner.TFrame", background=COLOR_CARD)
    style.configure("Card.TLabel", background=COLOR_CARD)
    style.configure(
        "Muted.TLabel", background=COLOR_CARD, foreground=COLOR_MUTED,
        font=("Segoe UI", 9),
    )
    style.configure(
        "CardTitle.TLabel", background=COLOR_CARD, foreground=COLOR_ACCENT,
        font=("Segoe UI Semibold", 9),
    )
    style.configure(
        "Value.TLabel", background=COLOR_CARD, font=("Segoe UI Semibold", 11),
    )
    style.configure("Status.TLabel", foreground=COLOR_MUTED)
    style.configure("Card.TCheckbutton", background=COLOR_CARD)
    style.map("Card.TCheckbutton", background=[("active", COLOR_CARD)])

    _flat_button(
        style, "TButton", bg="#eef1f8", fg=COLOR_TEXT, hover="#e1e7f5",
        pressed="#d3dbef", border="#d5dbea", off_bg="#f3f4f7", off_fg="#a3a9b8",
        font=base, padding=(10, 6),
    )
    _flat_button(
        style, "Accent.TButton", bg=COLOR_ACCENT, fg="#ffffff",
        hover=COLOR_ACCENT_DARK, pressed="#3730a3", border=COLOR_ACCENT,
        off_bg="#b4b2ee", off_fg="#ffffff", font=("Segoe UI Semibold", 11),
        padding=(12, 9),
    )
    _flat_button(
        style, "Outline.TButton", bg="#ffffff", fg=COLOR_ACCENT, hover="#f1f0ff",
        pressed="#e6e4ff", border=COLOR_ACCENT, off_bg="#f3f4f7",
        off_fg="#a3a9b8", font=("Segoe UI Semibold", 11), padding=(12, 9),
    )
    _flat_button(
        style, "Level.TButton", bg="#eef0ff", fg=COLOR_ACCENT_DARK,
        hover="#e0e3ff", pressed="#d0d5ff", border="#d4d8ff", off_bg="#f3f4f7",
        off_fg="#a3a9b8", font=("Segoe UI Semibold", 10), padding=(8, 9),
    )
    _flat_button(
        style, "Link.TButton", bg=COLOR_CARD, fg=COLOR_ACCENT, hover="#f1f0ff",
        pressed="#e6e4ff", border=COLOR_CARD, off_bg=COLOR_CARD, off_fg="#a3a9b8",
        font=("Segoe UI Semibold", 9), padding=(2, 4),
    )

    field_look = dict(
        fieldbackground="#ffffff", bordercolor=COLOR_BORDER,
        lightcolor="#ffffff", darkcolor="#ffffff", padding=4,
    )
    style.configure("TEntry", **field_look)
    style.configure("TCombobox", arrowcolor=COLOR_MUTED, **field_look)
    style.map(
        "TEntry", fieldbackground=[("disabled", "#eef0f5")],
        foreground=[("disabled", "#9ca3af")],
        bordercolor=[("focus", COLOR_ACCENT)],
    )
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", "#eef0f5"), ("readonly", "#ffffff")],
        foreground=[("disabled", "#9ca3af")],
        bordercolor=[("focus", COLOR_ACCENT)],
    )

    style.configure(
        "Treeview", background="#ffffff", fieldbackground="#ffffff",
        rowheight=28, bordercolor=COLOR_BORDER, font=base,
    )
    style.configure(
        "Treeview.Heading", background="#eef1f8", foreground=COLOR_TEXT,
        font=("Segoe UI Semibold", 10), relief="flat", padding=6,
    )


ADVANCED_CLOSED = "GA / MA settings and weights  \u25b8"
ADVANCED_OPEN = "GA / MA settings and weights  \u25be"


class AkariApp(ttk.Frame):
    """Main window: board and result on the left, controls on the right."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        apply_theme(master)
        self.pack(fill="both", expand=True)

        self.puzzle: Optional[Puzzle] = None
        self.result: Optional[SolverResult] = None
        self._holder = _ResultHolder()
        self._worker: Optional[threading.Thread] = None
        self.edit_var = tk.BooleanVar(value=False)
        self._geom: Optional[tuple[int, int, int]] = None

        self.vars: dict[str, tk.StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        self.result_vars: dict[str, tk.StringVar] = {}
        self.level_buttons: list[ttk.Button] = []

        self._build_widgets()
        self._update_field_states()
        self._load_default_puzzle()

    @staticmethod
    def _make_card(parent: tk.Misc, title: str) -> ttk.Frame:
        """A white bordered card with a small coloured title; caller places it."""
        card = ttk.Frame(parent, style="Card.TFrame", padding=12)
        ttk.Label(card, text=title.upper(), style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 8),
        )
        return card

    def _build_widgets(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = tk.Frame(self, background=COLOR_HEADER)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(
            header, text="Akari Solver", font=("Segoe UI Semibold", 15),
            foreground="#ffffff", background=COLOR_HEADER,
        ).pack(side="left", padx=(18, 12), pady=10)
        tk.Label(
            header, text="Light Up puzzles  \u00b7  Backtracking  \u00b7  GA  \u00b7  MA",
            font=("Segoe UI", 10), foreground="#aab4d4", background=COLOR_HEADER,
        ).pack(side="left")

        left = ttk.Frame(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=16)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            left, width=520, height=420, background=COLOR_APP_BG,
            highlightthickness=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self._redraw())
        self.canvas.bind("<Button-1>", lambda e: self._on_canvas_click(e, 1))
        self.canvas.bind("<Button-3>", lambda e: self._on_canvas_click(e, -1))
        self.canvas.bind("<Button-2>", lambda e: self._on_canvas_click(e, -1))

        result_card = ttk.Frame(left, style="Card.TFrame", padding=12)
        result_card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        result_head = ttk.Frame(result_card, style="Inner.TFrame")
        result_head.pack(fill="x", pady=(0, 8))
        ttk.Label(result_head, text="RESULT", style="CardTitle.TLabel").pack(
            side="left",
        )
        self.badge = tk.Label(
            result_head, font=("Segoe UI Semibold", 10), padx=10, pady=1,
        )
        tiles = ttk.Frame(result_card, style="Inner.TFrame")
        tiles.pack(fill="x")
        per_row = 6
        for column in range(per_row):
            tiles.columnconfigure(column, weight=1, uniform="tile")
        for index, (key, label) in enumerate(RESULT_ROWS):
            tile = ttk.Frame(tiles, style="Inner.TFrame")
            tile.grid(
                row=index // per_row, column=index % per_row, sticky="w",
                padx=(0, 12), pady=(0, 8),
            )
            ttk.Label(tile, text=label, style="Muted.TLabel").pack(anchor="w")
            var = tk.StringVar(value="\u2014")
            ttk.Label(tile, textvariable=var, style="Value.TLabel").pack(anchor="w")
            self.result_vars[key] = var
        self.message_var = tk.StringVar(value="")
        ttk.Label(
            result_card, textvariable=self.message_var, style="Muted.TLabel",
            wraplength=560, justify="left",
        ).pack(anchor="w")

        side = ttk.Frame(self)
        side.grid(row=1, column=1, sticky="ns", padx=(8, 16), pady=16)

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
            button.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0))
            self.level_buttons.append(button)

        files = ttk.Frame(puzzle_card, style="Inner.TFrame")
        files.pack(fill="x", pady=(10, 0))
        files.columnconfigure(0, weight=1, uniform="file")
        files.columnconfigure(1, weight=1, uniform="file")
        self.open_button = ttk.Button(files, text="Open file\u2026", command=self._on_open)
        self.open_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.save_button = ttk.Button(files, text="Save\u2026", command=self._on_save)
        self.save_button.grid(row=0, column=1, sticky="ew")

        editor = ttk.Frame(puzzle_card, style="Inner.TFrame")
        editor.pack(fill="x", pady=(10, 0))
        ttk.Checkbutton(
            editor, text="Edit cells", variable=self.edit_var,
            command=self._on_edit_toggle, style="Card.TCheckbutton",
        ).pack(side="left")
        self.new_button = ttk.Button(editor, text="Blank grid\u2026", command=self._on_new)
        self.new_button.pack(side="right")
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
            row=0, column=0, sticky="w", pady=2,
        )
        self.algo_var = tk.StringVar(value=next(iter(ALGORITHMS)))
        algo_box = ttk.Combobox(
            basic, textvariable=self.algo_var, values=list(ALGORITHMS),
            state="readonly", width=14,
        )
        algo_box.grid(row=0, column=1, sticky="w", pady=2, padx=(10, 0))
        algo_box.bind("<<ComboboxSelected>>", lambda _e: self._update_field_states())

        basic_row, advanced_row = 1, 0
        for key, label, default, hint in FIELD_SPECS:
            parent = basic if key in BASIC_FIELDS else self.advanced_frame
            row = basic_row if key in BASIC_FIELDS else advanced_row
            var = tk.StringVar(value=default)
            ttk.Label(parent, text=label, style="Card.TLabel").grid(
                row=row, column=0, sticky="w", pady=2,
            )
            entry = ttk.Entry(parent, textvariable=var, width=10)
            entry.grid(row=row, column=1, sticky="w", pady=2, padx=(10, 0))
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

        self.advanced_toggle = ttk.Button(
            solver_card, text=ADVANCED_CLOSED, style="Link.TButton",
            command=self._toggle_advanced,
        )
        self.advanced_toggle.pack(anchor="w", pady=(6, 0))

        run_row = ttk.Frame(side)
        run_row.pack(fill="x")
        run_row.columnconfigure(0, weight=1, uniform="run")
        run_row.columnconfigure(1, weight=1, uniform="run")
        self.run_button = ttk.Button(
            run_row, text="Run", style="Accent.TButton", command=self._on_run,
        )
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.compare_button = ttk.Button(
            run_row, text="Compare all", style="Accent.TButton",
            command=self._on_compare,
        )
        self.compare_button.grid(row=0, column=1, sticky="ew")
        self.status_var = tk.StringVar(value="Pick a level or open a puzzle, then press Run.")
        self.status_label = ttk.Label(
            side, textvariable=self.status_var, style="Status.TLabel",
            wraplength=320, justify="left",
        )
        self.status_label.pack(anchor="w", pady=(8, 0))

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
        """Lock the buttons that would change the puzzle while a solver runs."""
        flag = ["disabled"] if busy else ["!disabled"]
        buttons = (
            self.run_button, self.compare_button, self.open_button,
            self.new_button, self.save_button, *self.level_buttons,
        )
        for button in buttons:
            button.state(flag)

    def _on_edit_toggle(self) -> None:
        self.canvas.config(cursor="hand2" if self.edit_var.get() else "")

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

    def _on_run(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        if self.puzzle is None:
            messagebox.showinfo("No puzzle", "Open a puzzle first.")
            return
        used = FIELDS_USED.get(self.algo_var.get(), set(self.vars))
        defaults = {key: default for key, _label, default, _hint in FIELD_SPECS}
        try:
            config = build_config({
                key: var.get() if key in used else defaults[key]
                for key, var in self.vars.items()
            })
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
            self.after(POLL_MS, self._poll)
            return

        kind, payload = item
        if self._worker is not None:
            self._worker.join(timeout=1.0)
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
            config = build_config({key: var.get() for key, var in self.vars.items()})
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
        if self._worker is not None:
            self._worker.join(timeout=1.0)
        self._set_busy(False)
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
        ComparisonWindow(self.winfo_toplevel(), self.puzzle, runs, errors)

    def _clear_result_panel(self) -> None:
        for var in self.result_vars.values():
            var.set("\u2014")
        self.message_var.set("")
        self._set_badge("")

    def _show_result(self, result: SolverResult) -> None:
        for key, text in format_result(result).items():
            self.result_vars[key].set(text)
        self.message_var.set(result.message)
        self._set_badge(result.status)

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

        puzzle = self.puzzle
        self._geom = None
        if puzzle is None:
            canvas.create_text(
                width // 2, height // 2, text="Pick a level or open a puzzle",
                fill=COLOR_MUTED, font=("Segoe UI", 14),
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

        canvas.create_rectangle(
            left - 4, top - 4, right + 4, bottom + 4, fill=COLOR_BLACK, outline="",
        )
        for row in range(puzzle.rows):
            for col in range(puzzle.cols):
                x0, y0 = left + col * size, top + row * size
                x1, y1 = x0 + size, y0 + size
                char = puzzle.raw_grid[row][col]
                cell = (row, col)

                if char == ".":
                    fill = COLOR_WHITE
                    if analysis is not None:
                        if cell in analysis.lit:
                            fill = COLOR_LIT
                        elif cell in analysis.unlit:
                            fill = COLOR_UNLIT
                else:
                    fill = COLOR_BLACK
                canvas.create_rectangle(
                    x0, y0, x1, y1, fill=fill, outline=COLOR_GRID,
                )

                if char in "01234":
                    bad = analysis is not None and cell in analysis.violated_numbers
                    canvas.create_text(
                        (x0 + x1) // 2, (y0 + y1) // 2, text=char,
                        fill=COLOR_NUMBER_BAD if bad else COLOR_NUMBER,
                        font=("Segoe UI", max(8, int(size * 0.5)), "bold"),
                    )

                if cell in placement:
                    in_conflict = (
                        analysis is not None and cell in analysis.conflict_bulbs
                    )
                    self._draw_bulb(
                        (x0 + x1) / 2, (y0 + y1) / 2, size * 0.3, in_conflict,
                    )

    def _draw_bulb(self, cx: float, cy: float, radius: float, conflict: bool) -> None:
        """A bulb with a soft glow and a small highlight."""
        glow = COLOR_CONFLICT_GLOW if conflict else COLOR_BULB_GLOW
        body = COLOR_CONFLICT if conflict else COLOR_BULB
        shine = COLOR_CONFLICT_SHINE if conflict else COLOR_BULB_SHINE
        canvas = self.canvas
        canvas.create_oval(
            cx - radius * 1.5, cy - radius * 1.5, cx + radius * 1.5, cy + radius * 1.5,
            fill=glow, outline="",
        )
        canvas.create_oval(
            cx - radius, cy - radius, cx + radius, cy + radius,
            fill=body, outline=COLOR_BULB_EDGE, width=2,
        )
        canvas.create_oval(
            cx - radius * 0.55, cy - radius * 0.65, cx - radius * 0.1, cy - radius * 0.2,
            fill=shine, outline="",
        )


class ComparisonWindow(tk.Toplevel):
    """The "Compare all" result: table, fastest solver and a convergence chart."""

    def __init__(
        self, master: tk.Misc, puzzle: Puzzle,
        runs: list[ComparisonRun], errors: dict[str, str],
    ) -> None:
        super().__init__(master)
        self.runs = runs
        self.configure(background=COLOR_APP_BG)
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
        tree = ttk.Treeview(
            body, columns=keys, show="headings",
            height=max(1, len(runs)), selectmode="none",
        )
        for key, title, width in COMPARE_COLUMNS:
            tree.heading(key, text=title)
            tree.column(
                key, width=width, stretch=True,
                anchor="w" if key == "algorithm" else "center",
            )
        for status, tint in ROW_TINTS.items():
            tree.tag_configure(status, background=tint)
        for row, (_name, result) in zip(comparison_rows(runs), runs):
            tree.insert(
                "", "end", values=[row[key] for key in keys], tags=(result.status,),
            )
        tree.grid(row=1, column=0, sticky="ew", pady=10)

        self.chart = tk.Canvas(
            body, width=660, height=260, background="#ffffff",
            highlightthickness=1, highlightbackground=COLOR_BORDER,
        )
        self.chart.grid(row=2, column=0, sticky="nsew")
        self.chart.bind("<Configure>", lambda _event: self._draw_chart())

        if errors:
            ttk.Label(
                body, foreground="#b71c1c", wraplength=640,
                text="Not run: " + "; ".join(f"{n}: {why}" for n, why in errors.items()),
            ).grid(row=3, column=0, sticky="w", pady=(6, 0))
        ttk.Button(body, text="Close", command=self.destroy).grid(
            row=4, column=0, sticky="e", pady=(10, 0),
        )

    def _draw_chart(self) -> None:
        """Best weighted error per generation, one line per GA/MA run."""
        canvas = self.chart
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 120 or height < 100:
            return
        series = convergence_series(self.runs)
        if not series:
            canvas.create_text(
                width // 2, height // 2, justify="center", fill="#666",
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
            left, 14, anchor="w", fill="#333",
            text="Best weighted error per generation",
            font=("Segoe UI", 10, "bold"),
        )
        small = ("Segoe UI", 8)
        for tick in y_ticks:
            y = top + plot_h * (1 - tick / y_max)
            canvas.create_line(left, y, left + plot_w, y, fill="#e6e6e6")
            canvas.create_text(
                left - 6, y, anchor="e", fill="#666", font=small, text=f"{tick:g}",
            )
        canvas.create_line(left, top, left, top + plot_h, fill="#555")
        canvas.create_line(left, top + plot_h, left + plot_w, top + plot_h, fill="#555")
        for generation, position in x_ticks(x_count, log_x):
            x = left + plot_w * position
            canvas.create_line(x, top + plot_h, x, top + plot_h + 4, fill="#555")
            canvas.create_text(
                x, top + plot_h + 5, anchor="n", text=str(generation),
                fill="#666", font=small,
            )
        canvas.create_text(
            left + plot_w / 2, height - 6, anchor="s",
            text=(
                "Generation (log scale; 1 = initial population)" if log_x
                else "Generation (1 = initial population)"
            ),
            fill="#333", font=("Segoe UI", 9),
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
            legend_x = canvas.bbox(item)[0] - 14


def launch_gui() -> None:
    """Entry point called by ``main.py``: open the window and run until closed."""
    root = tk.Tk()
    root.title("Akari Solver")
    root.minsize(1020, 680)
    root.geometry("1140x740")
    AkariApp(root)
    root.mainloop()
