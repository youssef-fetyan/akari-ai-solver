"""Puzzle picker, save, board-size dialogs, and default puzzle directory helpers."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog
from typing import Optional

from akari.core.generator import MAX_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PUZZLES_DIR = PROJECT_ROOT / "puzzles"
HARD_PUZZLES_DIR = PUZZLES_DIR / "hard"
DEFAULT_PUZZLE = PUZZLES_DIR / "generated" / "7x7" / "sample_easy.txt"


def list_hard_puzzles() -> list[Path]:
    """Return sorted benchmark puzzle files from ``puzzles/hard/``."""
    if not HARD_PUZZLES_DIR.is_dir():
        return []
    return sorted(HARD_PUZZLES_DIR.glob("*.txt"))


def ask_board_size(parent: tk.Misc, title: str) -> Optional[tuple[int, int]]:
    """Prompt for rows and columns; return None if cancelled."""
    rows = simpledialog.askinteger(
        title,
        f"Rows (1-{MAX_SIZE}):",
        initialvalue=3,
        minvalue=1,
        maxvalue=MAX_SIZE,
        parent=parent,
    )
    if rows is None:
        return None
    cols = simpledialog.askinteger(
        title,
        f"Columns (1-{MAX_SIZE}):",
        initialvalue=rows,
        minvalue=1,
        maxvalue=MAX_SIZE,
        parent=parent,
    )
    if cols is None:
        return None
    return rows, cols


def ask_open_puzzle_path() -> str:
    """Open a file chooser rooted at ``PUZZLES_DIR`` (or CWD)."""
    initial = PUZZLES_DIR if PUZZLES_DIR.is_dir() else Path.cwd()
    return filedialog.askopenfilename(
        title="Open puzzle",
        initialdir=str(initial),
        filetypes=[("Puzzle files", "*.txt"), ("All files", "*.*")],
    )


def ask_save_puzzle_path() -> str:
    """Open a save-file chooser rooted at ``puzzles/custom/`` (or fallback)."""
    custom = PUZZLES_DIR / "custom"
    initial = (
        custom
        if custom.is_dir()
        else (PUZZLES_DIR if PUZZLES_DIR.is_dir() else Path.cwd())
    )
    return filedialog.asksaveasfilename(
        title="Save puzzle",
        initialdir=str(initial),
        defaultextension=".txt",
        filetypes=[("Puzzle files", "*.txt"), ("All files", "*.*")],
    )
