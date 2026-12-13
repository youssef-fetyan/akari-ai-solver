"""Board geometry, placement analysis, palettes, formatting, and canvas drawing."""

from __future__ import annotations

from dataclasses import dataclass, field
import tkinter as tk
from typing import Optional

from akari.core.engine import Puzzle, evaluate, illuminated_cells
from akari.core.types import SolverResult

Cell = tuple[int, int]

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
        "header_btn_hover": "#33445e",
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

STATUS_COLORS: dict[str, tuple[str, str]] = {
    "SOLVED": ("#2e7d32", "#ffffff"),
    "PROVEN_UNSOLVABLE": ("#c62828", "#ffffff"),
    "TIMEOUT": ("#f9a825", "#000000"),
    "NOT_FOUND": ("#ef6c00", "#ffffff"),
}
NEUTRAL_COLORS = ("#e0e0e0", "#000000")


def status_colors(status: str) -> tuple[str, str]:
    """(background, foreground) for a status; neutral grey if unknown."""
    return STATUS_COLORS.get(status, NEUTRAL_COLORS)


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


def draw_bulb(
    canvas: tk.Canvas,
    palette: dict[str, str],
    cx: float,
    cy: float,
    radius: float,
    conflict: bool,
) -> None:
    """Draw a bulb with a layered radial glow halo and crisp specular highlight."""
    if conflict:
        halo_outer = palette["conflict_glow_outer"]
        halo_mid = palette["conflict_glow_mid"]
        halo_inner = palette["conflict_glow_inner"]
        body = palette["conflict_body"]
        core = palette["conflict_core"]
        edge = palette["conflict_edge"]
        shine = palette["conflict_shine"]
    else:
        halo_outer = palette["bulb_glow_outer"]
        halo_mid = palette["bulb_glow_mid"]
        halo_inner = palette["bulb_glow_inner"]
        body = palette["bulb_body"]
        core = palette["bulb_core"]
        edge = palette["bulb_edge"]
        shine = palette["bulb_shine"]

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


def draw_hover(
    canvas: tk.Canvas,
    palette: dict[str, str],
    puzzle: Optional[Puzzle],
    geom: Optional[tuple[int, int, int]],
    hover_cell: Optional[Cell],
    edit_mode: bool,
    analysis: Optional[BoardAnalysis],
) -> None:
    """Draw a subtle hover highlight over the hovered white/editable cell."""
    canvas.delete("hover_highlight")
    if hover_cell is None or puzzle is None or geom is None:
        return
    row, col = hover_cell
    if not (0 <= row < puzzle.rows and 0 <= col < puzzle.cols):
        return
    char = puzzle.raw_grid[row][col]
    if not (edit_mode or char == "."):
        return

    left, top, size = geom
    x0, y0 = left + col * size, top + row * size
    x1, y1 = x0 + size, y0 + size
    if char == ".":
        if analysis is not None and hover_cell in analysis.lit:
            fill = palette["hover_lit"]
        elif analysis is not None and hover_cell in analysis.unlit:
            fill = palette["hover_unlit"]
        else:
            fill = palette["hover_white"]
    else:
        fill = palette["hover_black"]

    canvas.create_rectangle(
        x0 + 1, y0 + 1, x1 - 1, y1 - 1,
        fill=fill, outline=palette["hover_outline"], width=2,
        tags=("hover_highlight",),
    )
    if canvas.find_withtag("fg"):
        canvas.tag_lower("hover_highlight", "fg")


def draw_board(
    canvas: tk.Canvas,
    palette: dict[str, str],
    puzzle: Optional[Puzzle],
    result: Optional[SolverResult],
) -> tuple[Optional[tuple[int, int, int]], Optional[BoardAnalysis]]:
    """Render ``puzzle`` and optional ``result`` onto ``canvas``."""
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()

    if puzzle is None:
        canvas.create_text(
            width // 2, height // 2, text="Pick a level or open a puzzle",
            fill=palette["muted"], font=("Segoe UI", 14),
        )
        return None, None

    margin = 14
    size = max(
        8,
        min((width - 2 * margin) // puzzle.cols, (height - 2 * margin) // puzzle.rows),
    )
    left = (width - size * puzzle.cols) // 2
    top = (height - size * puzzle.rows) // 2
    geom = (left, top, size)
    right, bottom = left + size * puzzle.cols, top + size * puzzle.rows

    placement = result.placement if result is not None else set()
    analysis = analyse_placement(puzzle, placement) if result is not None else None

    canvas.create_rectangle(
        left - 4, top - 4, right + 4, bottom + 4,
        fill=palette["board_frame"], outline="",
    )
    for row in range(puzzle.rows):
        for col in range(puzzle.cols):
            x0, y0 = left + col * size, top + row * size
            x1, y1 = x0 + size, y0 + size
            char = puzzle.raw_grid[row][col]
            cell = (row, col)

            if char == ".":
                fill = palette["white"]
                if analysis is not None:
                    if cell in analysis.lit:
                        fill = palette["lit"]
                    elif cell in analysis.unlit:
                        fill = palette["unlit"]
            else:
                fill = palette["black"]
            canvas.create_rectangle(
                x0, y0, x1, y1, fill=fill, outline=palette["grid"],
            )

            if char in "01234":
                bad = analysis is not None and cell in analysis.violated_numbers
                canvas.create_text(
                    (x0 + x1) // 2, (y0 + y1) // 2, text=char,
                    fill=palette["number_bad"] if bad else palette["number"],
                    font=("Segoe UI", max(8, int(size * 0.5)), "bold"),
                    tags=("fg",),
                )

            if cell in placement:
                in_conflict = (
                    analysis is not None and cell in analysis.conflict_bulbs
                )
                draw_bulb(
                    canvas, palette,
                    (x0 + x1) / 2, (y0 + y1) / 2, size * 0.3, in_conflict,
                )

    return geom, analysis
