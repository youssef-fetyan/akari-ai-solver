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
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

from akari.core.engine import (
    Puzzle,
    PuzzleFormatError,
    load_puzzle,
)
from akari.core.generator import (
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
from akari.core.types import (
    CROSSOVER_TYPES,
    MUTATION_TYPES,
    PARENT_SELECTIONS,
    SOLVED,
    SURVIVOR_SELECTIONS,
    SolverConfig,
    SolverResult,
)
from akari.evaluation.benchmark import ALGORITHMS, is_available, run_one
from akari.gui.board import (
    COLOR_ACCENT,
    COLOR_ACCENT_DARK,
    COLOR_APP_BG,
    COLOR_BLACK,
    COLOR_BORDER,
    COLOR_BULB,
    COLOR_BULB_EDGE,
    COLOR_BULB_GLOW,
    COLOR_BULB_SHINE,
    COLOR_CARD,
    COLOR_CONFLICT,
    COLOR_CONFLICT_GLOW,
    COLOR_CONFLICT_SHINE,
    COLOR_GRID,
    COLOR_HEADER,
    COLOR_LIT,
    COLOR_MUTED,
    COLOR_NUMBER,
    COLOR_NUMBER_BAD,
    COLOR_TEXT,
    COLOR_UNLIT,
    COLOR_WHITE,
    NEUTRAL_COLORS,
    STATUS_COLORS,
    THEMES,
    BoardAnalysis,
    Cell,
    analyse_placement,
    cell_at,
    draw_board,
    draw_bulb,
    draw_hover,
    format_result,
    format_seconds,
    status_colors,
)
from akari.gui.compare import (
    COMPARE_COLUMNS,
    LOG_X_FROM,
    ROW_TINTS,
    SERIES_COLORS,
    ComparisonRun,
    ComparisonWindow,
    comparison_rows,
    comparison_summary,
    convergence_series,
    nice_axis,
    pick_winner,
    run_comparison,
    scale_points,
    x_ticks,
)
from akari.gui.dialogs import (
    DEFAULT_PUZZLE,
    HARD_PUZZLES_DIR,
    PUZZLES_DIR,
    ask_board_size,
    ask_open_puzzle_path,
    ask_save_puzzle_path,
    list_hard_puzzles,
)

POLL_MS = 100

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
        filename = ask_open_puzzle_path()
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
        draw_hover(
            self.canvas,
            self._palette(),
            self.puzzle,
            self._geom,
            self._hover_cell,
            self.edit_var.get(),
            self._last_analysis,
        )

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
        return ask_board_size(self, title)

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
        filename = ask_save_puzzle_path()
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
        self._geom, self._last_analysis = draw_board(
            self.canvas, self._palette(), self.puzzle, self.result,
        )
        self._draw_hover()

    def _draw_bulb(self, cx: float, cy: float, radius: float, conflict: bool) -> None:
        """A bulb with a layered radial glow halo and crisp specular highlight."""
        draw_bulb(self.canvas, self._palette(), cx, cy, radius, conflict)


def launch_gui() -> None:
    """Entry point called by ``akari.cli``: open the window and run until closed."""
    root = tk.Tk()
    root.title("Akari Solver")
    root.minsize(1040, 700)
    root.geometry("1160x760")
    AkariApp(root)
    root.mainloop()
