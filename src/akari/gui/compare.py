"""Compare-all helpers and Tkinter ComparisonWindow with convergence chart."""

from __future__ import annotations

from dataclasses import replace
import math
import random
import tkinter as tk
from tkinter import ttk
from typing import Optional

from akari.core.engine import Puzzle
from akari.core.types import SOLVED, SolverConfig, SolverResult
from akari.evaluation.benchmark import ALGORITHMS, is_available, run_one
from akari.gui.board import THEMES, format_result, format_seconds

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
LOG_X_FROM = 50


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
