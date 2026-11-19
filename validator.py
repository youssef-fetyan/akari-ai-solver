"""
validator.py
============
Purpose:
    Independent, strict pass/fail check of a placement against all five Akari
    rules. Reads ONLY the raw grid and dimensions from the Puzzle (never the
    precomputed segments), so it can catch bugs in puzzle_engine.py.

Owner: Fetyan

Imports / dependencies:
    Standard library only. Imports NO other project file (it receives a Puzzle
    object but must not import puzzle_engine).

Used by: benchmark.py (run_one), GUI (optional display), tests.

Contents:
    - Violation             (type, cells)
    - ValidationReport      (valid flag + list of violations)
    - validate_solution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Any


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class Violation(NamedTuple):
    """A single rule violation."""
    type: str
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of validate_solution: a valid flag plus a list of violations."""
    valid: bool
    violations: tuple[Violation, ...]


# ---------------------------------------------------------------------------
# Helpers (all work from raw grid only)
# ---------------------------------------------------------------------------

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _is_white(raw_grid: tuple[str, ...], r: int, c: int,
              nrows: int, ncols: int) -> bool:
    """True if (r, c) is in-bounds and is a white cell ('.')."""
    return 0 <= r < nrows and 0 <= c < ncols and raw_grid[r][c] == "."


def _is_black(raw_grid: tuple[str, ...], r: int, c: int,
              nrows: int, ncols: int) -> bool:
    """True if (r, c) is out-of-bounds OR is a black cell (not '.')."""
    if r < 0 or r >= nrows or c < 0 or c >= ncols:
        return True
    return raw_grid[r][c] != "."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_solution(puzzle: Any, placement: set[tuple[int, int]]) -> ValidationReport:
    """Validate a placement against all Akari rules, using ONLY
    ``puzzle.raw_grid``, ``puzzle.rows``, and ``puzzle.cols``.

    Rules checked:
        1. Every bulb is within bounds and on a white cell.
        2. No two bulbs see each other (no unobstructed horizontal/vertical
           line of sight between any two bulbs).
        3. Every numbered black cell has exactly the required number of
           orthogonally adjacent bulbs.
        4. Every white cell is illuminated (contains a bulb or is seen by a
           bulb along an unobstructed row/column).

    Returns a ValidationReport with ``valid=True`` only if zero violations.
    """
    raw_grid: tuple[str, ...] = puzzle.raw_grid
    nrows: int = puzzle.rows
    ncols: int = puzzle.cols

    violations: list[Violation] = []
    placement_set = frozenset(placement)

    # ------------------------------------------------------------------
    # Rule 1: every bulb is in-bounds and on a white cell.
    # ------------------------------------------------------------------
    for r, c in placement_set:
        if r < 0 or r >= nrows or c < 0 or c >= ncols:
            violations.append(Violation("bulb_out_of_bounds", ((r, c),)))
        elif raw_grid[r][c] != ".":
            violations.append(Violation("bulb_on_non_white", ((r, c),)))

    # Build valid_bulbs: only in-bounds, white-cell bulbs participate in
    # Rules 2–4 so an invalid bulb on a black cell cannot cause phantom
    # conflicts or count toward numbered-cell constraints.
    valid_bulbs = frozenset(
        pos for pos in placement_set
        if _is_white(raw_grid, pos[0], pos[1], nrows, ncols)
    )

    # ------------------------------------------------------------------
    # Rule 2: no two bulbs share an unobstructed line of sight.
    # ------------------------------------------------------------------
    # For each bulb, walk right and down. Do NOT break on finding a bulb
    # — continue walking to find all conflict pairs in the segment
    # (3 bulbs in one segment must report all 3 unique pairs). Break
    # only on a black cell or the grid edge.
    for r, c in valid_bulbs:
        # Walk right
        for dc in range(1, ncols - c):
            nc = c + dc
            if _is_black(raw_grid, r, nc, nrows, ncols):
                break
            if (r, nc) in valid_bulbs:
                pair = tuple(sorted(((r, c), (r, nc))))
                violations.append(Violation("bulb_conflict", (pair[0], pair[1])))
        # Walk down
        for dr in range(1, nrows - r):
            nr = r + dr
            if _is_black(raw_grid, nr, c, nrows, ncols):
                break
            if (nr, c) in valid_bulbs:
                pair = tuple(sorted(((r, c), (nr, c))))
                violations.append(Violation("bulb_conflict", (pair[0], pair[1])))

    # ------------------------------------------------------------------
    # Rule 3: numbered black cells have exactly N adjacent bulbs.
    # ------------------------------------------------------------------
    for r in range(nrows):
        for c in range(ncols):
            ch = raw_grid[r][c]
            if ch in "01234":
                required = int(ch)
                actual = 0
                for dr, dc in _DIRS:
                    nr, nc = r + dr, c + dc
                    if (nr, nc) in valid_bulbs:
                        actual += 1
                if actual != required:
                    violations.append(
                        Violation("numbered_cell_wrong",
                                  ((r, c),))
                    )

    # ------------------------------------------------------------------
    # Rule 4: every white cell must be illuminated.
    # ------------------------------------------------------------------
    for r in range(nrows):
        for c in range(ncols):
            if raw_grid[r][c] != ".":
                continue
            # Check if (r, c) is a bulb — it illuminates itself.
            if (r, c) in valid_bulbs:
                continue
            # Walk in all four directions from (r, c) looking for a bulb.
            lit = False
            # Up
            for dr in range(1, r + 1):
                nr = r - dr
                if _is_black(raw_grid, nr, c, nrows, ncols):
                    break
                if (nr, c) in valid_bulbs:
                    lit = True
                    break
            if not lit:
                # Down
                for dr in range(1, nrows - r):
                    nr = r + dr
                    if _is_black(raw_grid, nr, c, nrows, ncols):
                        break
                    if (nr, c) in valid_bulbs:
                        lit = True
                        break
            if not lit:
                # Left
                for dc in range(1, c + 1):
                    nc = c - dc
                    if _is_black(raw_grid, r, nc, nrows, ncols):
                        break
                    if (r, nc) in valid_bulbs:
                        lit = True
                        break
            if not lit:
                # Right
                for dc in range(1, ncols - c):
                    nc = c + dc
                    if _is_black(raw_grid, r, nc, nrows, ncols):
                        break
                    if (r, nc) in valid_bulbs:
                        lit = True
                        break
            if not lit:
                violations.append(Violation("unlit_cell", ((r, c),)))

    return ValidationReport(
        valid=len(violations) == 0,
        violations=tuple(violations),
    )
