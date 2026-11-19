"""
puzzle_engine.py
================
Purpose:
    Core Akari model. Parses puzzle files into an immutable Puzzle, precomputes
    segments / neighbours / eligible cells, evaluates placements (raw, unweighted
    error counts), and converts between gene vectors and placements.

Owner: Fetyan

Imports / dependencies:
    Standard library only. Imports NO other project file.

Used by: everyone (solvers, validator tests, benchmark, GUI).

Contents:
    - Puzzle                (immutable, read-only)
    - ErrorBreakdown        (raw unlit, conflicts, deviation + detail lists)
    - PuzzleFormatError
    - load_puzzle
    - parse_puzzle
    - visible_cells         (result includes the queried cell itself)
    - illuminated_cells     (all white cells lit by a placement; used by the GUI)
    - evaluate
    - genes_to_placement
    - placement_to_genes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PuzzleFormatError(Exception):
    """Raised when a puzzle file or string is malformed."""


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class NumberedCell(NamedTuple):
    """A numbered black cell with its position, required count, and adjacent whites."""
    row: int
    col: int
    number: int
    adjacent_whites: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ErrorBreakdown:
    """Raw, unweighted evaluation result.

    Counts:
        unlit      – number of white cells not illuminated by any bulb.
        conflicts  – number of *unique* pairwise bulb conflicts across all
                     segments: sum_s C(k_s, 2).
        deviation  – sum over numbered cells of |actual – required|.

    Detail lists (for GUI highlighting):
        unlit_cells       – the specific unlit white cells.
        conflict_pairs    – list of (cell_a, cell_b) pairs that conflict.
        violated_numbered – list of (row, col, required, actual) for each
                           numbered cell whose constraint is not met.
    """
    unlit: int
    conflicts: int
    deviation: int
    unlit_cells: tuple[tuple[int, int], ...]
    conflict_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    violated_numbered: tuple[tuple[int, int, int, int], ...]

    @property
    def total_error(self) -> int:
        return self.unlit + self.conflicts + self.deviation


# ---------------------------------------------------------------------------
# Puzzle (immutable)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Puzzle:
    """Immutable Akari puzzle representation with precomputed structures.

    All fields are frozen and use immutable types (tuple, frozenset) so no
    solver can mutate the puzzle state.
    """
    # --- dimensions ---
    rows: int
    cols: int

    # --- metadata ---
    name: str
    difficulty: str
    expected: str

    # --- raw grid (tuple of strings, each string is one row) ---
    raw_grid: tuple[str, ...]

    # --- precomputed cell sets ---
    white_cells: tuple[tuple[int, int], ...]
    numbered_cells: tuple[NumberedCell, ...]

    # --- segments (maximal runs of white cells) ---
    h_segments: tuple[tuple[tuple[int, int], ...], ...]
    v_segments: tuple[tuple[tuple[int, int], ...], ...]

    # --- per-cell segment lookup (cell -> (h_segment, v_segment)) ---
    _h_seg_index: dict = field(default_factory=dict, repr=False, compare=False)
    _v_seg_index: dict = field(default_factory=dict, repr=False, compare=False)

    # --- forbidden / eligible ---
    forbidden_cells: frozenset[tuple[int, int]] = frozenset()
    eligible_cells: tuple[tuple[int, int], ...] = ()

    # --- fast white-cell membership ---
    _white_set: frozenset = field(default=frozenset(), repr=False, compare=False)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_VALID_GRID_CHARS = frozenset(".#01234")
_HEADER_KEYS = frozenset(("name", "difficulty", "expected"))


def _parse_header_and_grid(text: str) -> tuple[dict[str, str], list[str]]:
    """Split raw text into metadata dict and grid rows.

    Raises PuzzleFormatError on malformed input.
    """
    lines = text.splitlines()

    # Separate header lines from grid lines.
    # Header lines are `key: value` lines before the first blank line (or
    # before the first line that looks like a grid row).
    header: dict[str, str] = {}
    idx = 0

    while idx < len(lines):
        stripped = lines[idx].strip()
        # Blank line signals end of header section.
        if stripped == "":
            idx += 1
            break
        # Try to parse as key: value
        if ":" in stripped:
            key, _, value = stripped.partition(":")
            key = key.strip().lower()
            if key in _HEADER_KEYS:
                header[key] = value.strip()
                idx += 1
                continue
        # Not a header line — this must be the first grid row (no blank
        # separator between missing header and grid).
        break

    # Skip any additional blank lines between header and grid.
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1

    # Remaining non-blank lines are the grid.
    grid_rows: list[str] = []
    for line in lines[idx:]:
        # Strip whitespace, then remove any internal spaces (hand-edited files).
        row = line.strip().replace(" ", "")
        if row == "":
            continue  # skip trailing blank lines
        grid_rows.append(row)

    return header, grid_rows


def _validate_grid(grid_rows: list[str]) -> None:
    """Validate grid rows, raising PuzzleFormatError on problems."""
    if not grid_rows:
        raise PuzzleFormatError("Puzzle grid is empty (no grid rows found).")

    expected_len = len(grid_rows[0])
    if expected_len == 0:
        raise PuzzleFormatError("Puzzle grid has an empty first row.")

    for i, row in enumerate(grid_rows):
        if len(row) != expected_len:
            raise PuzzleFormatError(
                f"Inconsistent row length at row {i}: expected {expected_len}, "
                f"got {len(row)}."
            )
        for ch in row:
            if ch not in _VALID_GRID_CHARS:
                raise PuzzleFormatError(
                    f"Invalid character '{ch}' at row {i}."
                )


def _build_puzzle(header: dict[str, str], grid_rows: list[str],
                  fallback_name: str = "unknown") -> Puzzle:
    """Build an immutable Puzzle from validated header and grid rows."""
    nrows = len(grid_rows)
    ncols = len(grid_rows[0])

    raw_grid = tuple(grid_rows)

    # --- classify cells ---
    white_list: list[tuple[int, int]] = []
    white_set: set[tuple[int, int]] = set()
    black_numbered: list[tuple[int, int, int]] = []  # (r, c, num)

    for r in range(nrows):
        for c in range(ncols):
            ch = raw_grid[r][c]
            if ch == ".":
                white_list.append((r, c))
                white_set.add((r, c))
            elif ch in "01234":
                black_numbered.append((r, c, int(ch)))

    # --- numbered cells with their adjacent whites ---
    _DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
    numbered: list[NumberedCell] = []
    for r, c, num in black_numbered:
        adj: list[tuple[int, int]] = []
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if (nr, nc) in white_set:
                adj.append((nr, nc))
        numbered.append(NumberedCell(r, c, num, tuple(adj)))

    # --- forbidden cells (white neighbours of a 0-cell) ---
    forbidden: set[tuple[int, int]] = set()
    for nc in numbered:
        if nc.number == 0:
            for cell in nc.adjacent_whites:
                forbidden.add(cell)

    # --- eligible cells (white minus forbidden, in row-major order) ---
    eligible = tuple(cell for cell in white_list if cell not in forbidden)

    # --- horizontal segments ---
    h_segments: list[tuple[tuple[int, int], ...]] = []
    for r in range(nrows):
        seg: list[tuple[int, int]] = []
        for c in range(ncols):
            if (r, c) in white_set:
                seg.append((r, c))
            else:
                if seg:
                    h_segments.append(tuple(seg))
                    seg = []
        if seg:
            h_segments.append(tuple(seg))

    # --- vertical segments ---
    v_segments: list[tuple[tuple[int, int], ...]] = []
    for c in range(ncols):
        seg = []
        for r in range(nrows):
            if (r, c) in white_set:
                seg.append((r, c))
            else:
                if seg:
                    v_segments.append(tuple(seg))
                    seg = []
        if seg:
            v_segments.append(tuple(seg))

    # --- per-cell segment index ---
    h_seg_index: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for seg in h_segments:
        for cell in seg:
            h_seg_index[cell] = seg

    v_seg_index: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for seg in v_segments:
        for cell in seg:
            v_seg_index[cell] = seg

    # --- metadata ---
    name = header.get("name", fallback_name)
    difficulty = header.get("difficulty", "unknown")
    expected = header.get("expected", "unknown")

    return Puzzle(
        rows=nrows,
        cols=ncols,
        name=name,
        difficulty=difficulty,
        expected=expected,
        raw_grid=raw_grid,
        white_cells=tuple(white_list),
        numbered_cells=tuple(numbered),
        h_segments=tuple(h_segments),
        v_segments=tuple(v_segments),
        _h_seg_index=h_seg_index,
        _v_seg_index=v_seg_index,
        forbidden_cells=frozenset(forbidden),
        eligible_cells=eligible,
        _white_set=frozenset(white_set),
    )


# ---------------------------------------------------------------------------
# Public parsing API
# ---------------------------------------------------------------------------

def parse_puzzle(text: str) -> Puzzle:
    """Parse a puzzle from a text string.

    Returns an immutable Puzzle, or raises PuzzleFormatError.
    """
    header, grid_rows = _parse_header_and_grid(text)
    _validate_grid(grid_rows)
    return _build_puzzle(header, grid_rows)


def load_puzzle(filepath: str | Path) -> Puzzle:
    """Load a puzzle from a file path.

    Missing ``name`` header defaults to the file stem.
    Returns an immutable Puzzle, or raises PuzzleFormatError / FileNotFoundError.
    """
    path = Path(filepath)
    text = path.read_text(encoding="utf-8")
    header, grid_rows = _parse_header_and_grid(text)
    _validate_grid(grid_rows)
    fallback_name = path.stem
    return _build_puzzle(header, grid_rows, fallback_name=fallback_name)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def visible_cells(puzzle: Puzzle, cell: tuple[int, int]) -> set[tuple[int, int]]:
    """Return the set of white cells a bulb at *cell* would illuminate.

    **Includes *cell* itself.** The result equals the union of the cell's
    horizontal and vertical segment entries — which is precisely the set of
    cells that could illuminate *cell* if a bulb were placed on any of them.

    Raises ValueError if *cell* is not a white cell in the puzzle.
    """
    r, c = cell
    if cell not in puzzle._white_set:
        raise ValueError(
            f"Cell ({r}, {c}) is not a white cell in this puzzle."
        )
    h_seg = puzzle._h_seg_index[cell]
    v_seg = puzzle._v_seg_index[cell]
    # Union the two segments; cell is in both so no double counting issues.
    return set(h_seg) | set(v_seg)


def illuminated_cells(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Return the set of all white cells illuminated by *placement*.

    Includes the bulb cells themselves (each bulb illuminates its own cell).
    Uses direct segment-index lookups instead of building temporary sets via
    ``visible_cells`` for better performance on large placements.
    """
    lit: set[tuple[int, int]] = set()
    for bulb in placement:
        if bulb in puzzle._white_set:
            lit.update(puzzle._h_seg_index[bulb])
            lit.update(puzzle._v_seg_index[bulb])
    return lit


def evaluate(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> ErrorBreakdown:
    """Evaluate a placement and return an ErrorBreakdown.

    Raises ValueError if any coordinate in *placement* is out of bounds or
    not a white cell.

    The evaluation uses precomputed segments for speed.
    """
    # --- validate placement coordinates ---
    for cell in placement:
        r, c = cell
        if r < 0 or r >= puzzle.rows or c < 0 or c >= puzzle.cols:
            raise ValueError(
                f"Bulb at ({r}, {c}) is out of bounds "
                f"(grid is {puzzle.rows}×{puzzle.cols})."
            )
        if cell not in puzzle._white_set:
            raise ValueError(
                f"Bulb at ({r}, {c}) is not a white cell "
                f"(grid value is '{puzzle.raw_grid[r][c]}')."
            )

    placement_set = frozenset(placement)

    # --- unlit cells (bulb-driven illumination pass) ---
    lit: set[tuple[int, int]] = set()
    for bulb in placement_set:
        lit.update(puzzle._h_seg_index[bulb])
        lit.update(puzzle._v_seg_index[bulb])
    unlit_list = [c for c in puzzle.white_cells if c not in lit]

    # --- conflicts (only inspect segments that contain ≥ 1 bulb) ---
    conflict_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    total_conflicts = 0

    # Group bulbs by their segment (using segment tuple identity as key).
    seen_segments: dict[int, list[tuple[int, int]]] = {}
    for bulb in placement_set:
        for seg in (puzzle._h_seg_index[bulb], puzzle._v_seg_index[bulb]):
            seg_id = id(seg)
            if seg_id not in seen_segments:
                seen_segments[seg_id] = []
            seen_segments[seg_id].append(bulb)

    for bulbs_in_seg in seen_segments.values():
        k = len(bulbs_in_seg)
        if k >= 2:
            total_conflicts += k * (k - 1) // 2
            # enumerate all pairs for the detail list
            for i in range(k):
                for j in range(i + 1, k):
                    conflict_pairs.append((bulbs_in_seg[i], bulbs_in_seg[j]))

    # --- deviation ---
    violated: list[tuple[int, int, int, int]] = []
    total_deviation = 0
    for nc in puzzle.numbered_cells:
        actual = sum(1 for adj in nc.adjacent_whites if adj in placement_set)
        dev = abs(actual - nc.number)
        if dev > 0:
            total_deviation += dev
            violated.append((nc.row, nc.col, nc.number, actual))

    return ErrorBreakdown(
        unlit=len(unlit_list),
        conflicts=total_conflicts,
        deviation=total_deviation,
        unlit_cells=tuple(unlit_list),
        conflict_pairs=tuple(conflict_pairs),
        violated_numbered=tuple(violated),
    )


# ---------------------------------------------------------------------------
# Gene <-> Placement conversion
# ---------------------------------------------------------------------------

def genes_to_placement(
    puzzle: Puzzle, genes: list[int] | tuple[int, ...]
) -> set[tuple[int, int]]:
    """Convert a 0/1 gene vector (aligned with ``puzzle.eligible_cells``)
    into a placement (set of bulb coordinates).

    Raises ValueError if the gene vector length does not match.
    """
    if len(genes) != len(puzzle.eligible_cells):
        raise ValueError(
            f"Gene vector length {len(genes)} does not match "
            f"eligible cell count {len(puzzle.eligible_cells)}."
        )
    return {
        puzzle.eligible_cells[i]
        for i, g in enumerate(genes)
        if g
    }


def placement_to_genes(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> list[int]:
    """Convert a placement (set of bulb coordinates) into a 0/1 gene vector
    aligned with ``puzzle.eligible_cells``.

    Bulbs on forbidden cells are silently mapped to 0 (they are outside the
    eligible list). This is deliberate so the round-trip is clean for any
    placement that only uses eligible cells.
    """
    return [1 if cell in placement else 0 for cell in puzzle.eligible_cells]
