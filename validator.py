"""
validator.py
============
Purpose:
    Independent, strict pass/fail check of a placement against all five Akari
    rules (as summarised in README.md). Reads ONLY the raw grid and dimensions
    from the Puzzle (never the precomputed segments), so it can catch bugs in
    puzzle_engine.py.

Owner: Fetyan

Imports / dependencies:
    Standard library only. Imports NO other project file (it receives a Puzzle
    object but must not import puzzle_engine).

Used by: benchmark.py (run_one), GUI (optional display), tests.

Contents:
    - Violation             (type, cells)
    - ValidationReport      (valid flag + tuple of violations)
    - validate_solution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class Violation(NamedTuple):
    """A single rule violation."""
    type: str
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of validate_solution: a valid flag plus a tuple of violations."""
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
    """Validate a placement against all five Akari rules, using ONLY
    ``puzzle.raw_grid``, ``puzzle.rows``, and ``puzzle.cols``.

    Checks performed (using Akari's orthogonal light propagation rule -- a bulb
    lights its own cell and white cells in its row/column up to the first black
    cell or board edge):
        1. Every bulb is within bounds and on a white cell.
        2. No two bulbs see each other along an unobstructed row or column.
        3. Every numbered black cell (0-4) has exactly the required number of
           orthogonally adjacent bulbs.
        4. Every white cell is illuminated by at least one bulb.

    Returns a deterministic ValidationReport with ``valid=True`` only if zero
    violations are found.
    """
    raw_grid: tuple[str, ...] = puzzle.raw_grid
    nrows: int = puzzle.rows
    ncols: int = puzzle.cols

    violations: list[Violation] = []
    placement_set = frozenset(placement)

    # ------------------------------------------------------------------
    # Check 1: every bulb is in-bounds and on a white cell.
    # ------------------------------------------------------------------
    for r, c in sorted(placement_set):
        if r < 0 or r >= nrows or c < 0 or c >= ncols:
            violations.append(Violation("bulb_out_of_bounds", ((r, c),)))
        elif raw_grid[r][c] != ".":
            violations.append(Violation("bulb_on_non_white", ((r, c),)))

    # Build valid_bulbs: only in-bounds, white-cell bulbs participate in
    # Checks 2-4 so an invalid bulb cannot illuminate cells, cause phantom
    # conflicts, or count toward numbered-cell constraints.
    valid_bulbs = frozenset(
        pos for pos in placement_set
        if _is_white(raw_grid, pos[0], pos[1], nrows, ncols)
    )

    # ------------------------------------------------------------------
    # Check 2: no two bulbs share an unobstructed line of sight.
    # ------------------------------------------------------------------
    # For each valid bulb in row-major order, walk right and down. Do NOT
    # break on finding a bulb -- continue walking to report all C(k, 2)
    # unique conflict pairs in the segment. Break only on a black cell or
    # the grid edge.
    for r, c in sorted(valid_bulbs):
        # Walk right
        for dc in range(1, ncols - c):
            nc = c + dc
            if _is_black(raw_grid, r, nc, nrows, ncols):
                break
            if (r, nc) in valid_bulbs:
                violations.append(Violation("bulb_conflict", ((r, c), (r, nc))))
        # Walk down
        for dr in range(1, nrows - r):
            nr = r + dr
            if _is_black(raw_grid, nr, c, nrows, ncols):
                break
            if (nr, c) in valid_bulbs:
                violations.append(Violation("bulb_conflict", ((r, c), (nr, c))))

    # ------------------------------------------------------------------
    # Check 3: numbered black cells have exactly N adjacent bulbs.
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
                        Violation("numbered_cell_wrong", ((r, c),))
                    )

    # ------------------------------------------------------------------
    # Check 4: every white cell must be illuminated.
    # ------------------------------------------------------------------
    for r in range(nrows):
        for c in range(ncols):
            if raw_grid[r][c] != ".":
                continue
            # Check if (r, c) is a bulb -- it illuminates itself.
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