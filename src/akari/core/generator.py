"""
puzzle_generator.py
===================
Purpose:
    Pure-Python, headless Akari puzzle generation, grid-editing, and canonical
    ``.txt`` serialization helpers. Extracted from ``interface.py`` so CLI
    scripts (such as ``make_benchmark_puzzles.py``) can run in headless
    environments without importing ``tkinter``.

Imports / dependencies:
    puzzle_engine (plus standard library: pathlib, random).
    Must NEVER import tkinter or any solver module.

Used by: interface.py, make_benchmark_puzzles.py, tests.
"""
from __future__ import annotations

import random
from pathlib import Path

from akari.core.engine import Puzzle, parse_puzzle, visible_cells

Cell = tuple[int, int]

LEVELS: dict[str, tuple[int, int]] = {
    "Easy": (7, 7),
    "Medium": (10, 10),
    "Hard": (14, 14),
}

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
