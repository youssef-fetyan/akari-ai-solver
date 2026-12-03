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
    - NumberedCell          (position, required number, adjacent white cells)
    - ErrorBreakdown        (raw unlit, conflicts, deviation + detail tuples)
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
from itertools import compress
from pathlib import Path
from typing import Callable, NamedTuple, Sequence


class PuzzleFormatError(Exception):
    """Raised when a puzzle file or string is malformed."""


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
        unlit      -- number of white cells not illuminated by any bulb.
        conflicts  -- number of *unique* pairwise bulb conflicts across all
                      segments: sum_s C(k_s, 2).
        deviation  -- sum over numbered cells of |actual - required|.

    Detail tuples (deterministic order, for GUI highlighting):
        unlit_cells       -- unlit white cells in row-major order.
        conflict_pairs    -- sorted (cell_a, cell_b) pairs with cell_a < cell_b.
        violated_numbered -- (row, col, required, actual) in row-major order
                             for each numbered cell whose constraint is not met.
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


@dataclass(frozen=True, slots=True)
class Puzzle:
    """Immutable Akari puzzle representation with precomputed structures.

    All public fields use immutable types (tuple, frozenset) so no solver can
    mutate the puzzle state.
    """
    rows: int
    cols: int

    name: str
    difficulty: str
    expected: str

    raw_grid: tuple[str, ...]

    white_cells: tuple[tuple[int, int], ...]
    numbered_cells: tuple[NumberedCell, ...]

    h_segments: tuple[tuple[tuple[int, int], ...], ...]
    v_segments: tuple[tuple[tuple[int, int], ...], ...]

    _h_seg_index: dict = field(default_factory=dict, repr=False, compare=False)
    _v_seg_index: dict = field(default_factory=dict, repr=False, compare=False)

    forbidden_cells: frozenset[tuple[int, int]] = frozenset()
    eligible_cells: tuple[tuple[int, int], ...] = ()

    _white_set: frozenset = field(default=frozenset(), repr=False, compare=False)


_VALID_GRID_CHARS = frozenset(".#01234")
_HEADER_KEYS = frozenset(("name", "difficulty", "expected"))
_VALID_EXPECTED_VALUES = frozenset(("solvable", "unsolvable", "unknown"))


def _parse_header_and_grid(text: str) -> tuple[dict[str, str], list[str]]:
    """Split raw text into metadata dict and grid rows.

    Raises PuzzleFormatError on malformed input (unknown header keys,
    duplicate header keys, blank lines inside the grid, etc.).
    """
    lines = text.splitlines()

    header: dict[str, str] = {}
    idx = 0

    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped == "":
            idx += 1
            break
        if ":" in stripped:
            key, _, value = stripped.partition(":")
            key = key.strip().lower()
            if key not in _HEADER_KEYS:
                raise PuzzleFormatError(f"Unknown header key '{key}'.")
            if key in header:
                raise PuzzleFormatError(f"Duplicate header key '{key}'.")
            header[key] = value.strip()
            idx += 1
            continue
        break

    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1

    grid_rows: list[str] = []
    seen_trailing_blank = False
    for line in lines[idx:]:
        row = "".join(line.split())
        if row == "":
            seen_trailing_blank = True
            continue
        if seen_trailing_blank:
            raise PuzzleFormatError("Blank line found inside puzzle grid.")
        grid_rows.append(row)

    return header, grid_rows


def _validate_grid(grid_rows: list[str]) -> None:
    """Validate grid rows, raising PuzzleFormatError on problems."""
    if not grid_rows:
        raise PuzzleFormatError("Puzzle grid is empty (no grid rows found).")

    expected_len = len(grid_rows[0])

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

    white_list: list[tuple[int, int]] = []
    white_set: set[tuple[int, int]] = set()
    black_numbered: list[tuple[int, int, int]] = []

    for r in range(nrows):
        for c in range(ncols):
            ch = raw_grid[r][c]
            if ch == ".":
                white_list.append((r, c))
                white_set.add((r, c))
            elif ch in "01234":
                black_numbered.append((r, c, int(ch)))

    _DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
    numbered: list[NumberedCell] = []
    for r, c, num in black_numbered:
        adj: list[tuple[int, int]] = []
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if (nr, nc) in white_set:
                adj.append((nr, nc))
        numbered.append(NumberedCell(r, c, num, tuple(adj)))

    forbidden: set[tuple[int, int]] = set()
    for nc in numbered:
        if nc.number == 0:
            for cell in nc.adjacent_whites:
                forbidden.add(cell)

    eligible = tuple(cell for cell in white_list if cell not in forbidden)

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

    h_seg_index: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for seg in h_segments:
        for cell in seg:
            h_seg_index[cell] = seg

    v_seg_index: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for seg in v_segments:
        for cell in seg:
            v_seg_index[cell] = seg

    name = header.get("name") or fallback_name
    difficulty = header.get("difficulty") or "unknown"
    expected = header.get("expected") or "unknown"
    if expected not in _VALID_EXPECTED_VALUES:
        raise PuzzleFormatError(
            f"Invalid expected header value '{expected}'; "
            f"expected one of {sorted(_VALID_EXPECTED_VALUES)}."
        )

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


def _validate_placement(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> None:
    """Raise ValueError if any coordinate is out of bounds or not a white cell."""
    for cell in placement:
        r, c = cell
        if r < 0 or r >= puzzle.rows or c < 0 or c >= puzzle.cols:
            raise ValueError(
                f"Bulb at ({r}, {c}) is out of bounds "
                f"(grid is {puzzle.rows}x{puzzle.cols})."
            )
        if cell not in puzzle._white_set:
            raise ValueError(
                f"Bulb at ({r}, {c}) is not a white cell "
                f"(grid value is '{puzzle.raw_grid[r][c]}')."
            )


def parse_puzzle(text: str) -> Puzzle:
    """Parse a puzzle from a text string.

    Returns an immutable Puzzle, or raises PuzzleFormatError.
    """
    header, grid_rows = _parse_header_and_grid(text)
    _validate_grid(grid_rows)
    return _build_puzzle(header, grid_rows)


def load_puzzle(filepath: str | Path) -> Puzzle:
    """Load a puzzle from a file path.

    Missing or empty ``name`` header defaults to the file stem.
    Returns an immutable Puzzle, or raises PuzzleFormatError / FileNotFoundError.
    """
    path = Path(filepath)
    text = path.read_text(encoding="utf-8")
    header, grid_rows = _parse_header_and_grid(text)
    _validate_grid(grid_rows)
    fallback_name = path.stem
    return _build_puzzle(header, grid_rows, fallback_name=fallback_name)


def visible_cells(puzzle: Puzzle, cell: tuple[int, int]) -> set[tuple[int, int]]:
    """Return the set of white cells a bulb at *cell* would illuminate.

    **Includes *cell* itself.** The result equals the union of the cell's
    horizontal and vertical segment entries -- which is precisely the set of
    cells that could illuminate *cell* if a bulb were placed on any of them.

    Raises ValueError if *cell* is out of bounds or not a white cell.
    """
    r, c = cell
    if r < 0 or r >= puzzle.rows or c < 0 or c >= puzzle.cols:
        raise ValueError(
            f"Cell ({r}, {c}) is out of bounds "
            f"(grid is {puzzle.rows}x{puzzle.cols})."
        )
    if cell not in puzzle._white_set:
        raise ValueError(
            f"Cell ({r}, {c}) is not a white cell "
            f"(grid value is '{puzzle.raw_grid[r][c]}')."
        )
    h_seg = puzzle._h_seg_index[cell]
    v_seg = puzzle._v_seg_index[cell]
    return set(h_seg) | set(v_seg)


def illuminated_cells(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Return the set of all white cells illuminated by *placement*.

    Includes the bulb cells themselves (each bulb illuminates its own cell).
    Raises ValueError if any coordinate in *placement* is out of bounds or
    not a white cell.
    """
    _validate_placement(puzzle, placement)

    lit: set[tuple[int, int]] = set()
    for bulb in placement:
        lit.update(puzzle._h_seg_index[bulb])
        lit.update(puzzle._v_seg_index[bulb])
    return lit


def evaluate(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> ErrorBreakdown:
    """Evaluate a placement and return a deterministic ErrorBreakdown.

    Raises ValueError if any coordinate in *placement* is out of bounds or
    not a white cell.

    The evaluation uses precomputed segments for speed.
    """
    _validate_placement(puzzle, placement)

    placement_set = (
        placement
        if isinstance(placement, (set, frozenset))
        else frozenset(placement)
    )
    sorted_bulbs = sorted(placement_set)

    h_index = puzzle._h_seg_index
    v_index = puzzle._v_seg_index

    lit: set[tuple[int, int]] = set()
    h_buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    v_buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for bulb in sorted_bulbs:
        h_seg = h_index[bulb]
        v_seg = v_index[bulb]
        lit.update(h_seg)
        lit.update(v_seg)

        h_key = h_seg[0]
        bucket = h_buckets.get(h_key)
        if bucket is None:
            h_buckets[h_key] = [bulb]
        else:
            bucket.append(bulb)

        v_key = v_seg[0]
        bucket = v_buckets.get(v_key)
        if bucket is None:
            v_buckets[v_key] = [bulb]
        else:
            bucket.append(bulb)

    unlit_list = [c for c in puzzle.white_cells if c not in lit]

    conflict_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    total_conflicts = 0

    for buckets in (h_buckets, v_buckets):
        for bulbs_in_seg in buckets.values():
            k = len(bulbs_in_seg)
            if k >= 2:
                total_conflicts += k * (k - 1) // 2
                for i in range(k):
                    for j in range(i + 1, k):
                        conflict_pairs.append((bulbs_in_seg[i], bulbs_in_seg[j]))

    conflict_pairs.sort()

    violated: list[tuple[int, int, int, int]] = []
    total_deviation = 0
    for nc in puzzle.numbered_cells:
        actual = 0
        for adj in nc.adjacent_whites:
            if adj in placement_set:
                actual += 1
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


def _make_gene_evaluator(
    puzzle: Puzzle,
) -> Callable[[Sequence[int]], tuple[int, int, int]]:
    """Build a lightweight fast-path evaluator for validated 0/1 gene vectors.

    Returns a callable ``eval_genes(genes) -> (unlit, conflicts, deviation)``
    that matches ``evaluate(puzzle, genes_to_placement(puzzle, genes))`` on
    every valid 0/1 gene vector without allocating placement sets, sorting
    bulbs, or constructing diagnostic tuples.
    """
    num_white = len(puzzle.white_cells)
    white_bit = {cell: 1 << idx for idx, cell in enumerate(puzzle.white_cells)}

    h_id_by_seg = {seg: idx for idx, seg in enumerate(puzzle.h_segments)}
    num_h = len(puzzle.h_segments)
    v_id_by_seg = {
        seg: num_h + idx for idx, seg in enumerate(puzzle.v_segments)
    }
    num_segs = num_h + len(puzzle.v_segments)

    h_masks = []
    for seg in puzzle.h_segments:
        m = 0
        for cell in seg:
            m |= white_bit[cell]
        h_masks.append(m)

    v_masks = []
    for seg in puzzle.v_segments:
        m = 0
        for cell in seg:
            m |= white_bit[cell]
        v_masks.append(m)

    gene_entries = tuple(
        (
            h_masks[h_id_by_seg[puzzle._h_seg_index[cell]]]
            | v_masks[v_id_by_seg[puzzle._v_seg_index[cell]] - num_h],
            h_id_by_seg[puzzle._h_seg_index[cell]],
            v_id_by_seg[puzzle._v_seg_index[cell]],
        )
        for cell in puzzle.eligible_cells
    )

    elig_idx = {cell: idx for idx, cell in enumerate(puzzle.eligible_cells)}
    const_deviation = 0
    num_specs_list: list[tuple[int, tuple[int, ...]]] = []
    for nc in puzzle.numbered_cells:
        if nc.number == 0:
            # Eligible cells exclude all white neighbours of '0' cells, so
            # actual adjacent bulbs is always 0 -> deviation is always 0.
            continue
        adj_indices = tuple(
            elig_idx[adj] for adj in nc.adjacent_whites if adj in elig_idx
        )
        if not adj_indices:
            const_deviation += nc.number
        else:
            num_specs_list.append((nc.number, adj_indices))
    num_specs = tuple(num_specs_list)
    zero_segs = [0] * num_segs

    def eval_genes(genes: Sequence[int]) -> tuple[int, int, int]:
        lit_mask = 0
        conflicts = 0
        seg_cnt = zero_segs.copy()
        for vis_mask, hs, vs in compress(gene_entries, genes):
            lit_mask |= vis_mask
            c = seg_cnt[hs]
            if c:
                conflicts += c
            seg_cnt[hs] = c + 1
            c = seg_cnt[vs]
            if c:
                conflicts += c
            seg_cnt[vs] = c + 1

        unlit = num_white - lit_mask.bit_count()

        deviation = const_deviation
        for req, adj in num_specs:
            actual = 0
            for idx in adj:
                actual += genes[idx]
            if actual > req:
                deviation += actual - req
            else:
                deviation += req - actual

        return unlit, conflicts, deviation

    return eval_genes


def genes_to_placement(
    puzzle: Puzzle, genes: list[int] | tuple[int, ...]
) -> set[tuple[int, int]]:
    """Convert a 0/1 gene vector (aligned with ``puzzle.eligible_cells``)
    into a placement (set of bulb coordinates).

    Raises ValueError if the gene vector length does not match or if any gene
    value is not an integer 0 or 1.
    """
    if len(genes) != len(puzzle.eligible_cells):
        raise ValueError(
            f"Gene vector length {len(genes)} does not match "
            f"eligible cell count {len(puzzle.eligible_cells)}."
        )
    placement: set[tuple[int, int]] = set()
    for i, g in enumerate(genes):
        if type(g) is int and g == 1:
            placement.add(puzzle.eligible_cells[i])
        elif type(g) is int and g == 0:
            continue
        else:
            raise ValueError(
                f"Invalid gene value {g!r} at index {i}: expected 0 or 1."
            )
    return placement


def placement_to_genes(
    puzzle: Puzzle, placement: set[tuple[int, int]]
) -> list[int]:
    """Convert a placement (set of bulb coordinates) into a 0/1 gene vector
    aligned with ``puzzle.eligible_cells``.

    Raises ValueError if any coordinate in *placement* is out of bounds or
    not a white cell.

    Bulbs on forbidden white cells are silently mapped to 0 (they are outside
    ``puzzle.eligible_cells``). This keeps the round-trip exact for any
    placement that only uses eligible cells.
    """
    _validate_placement(puzzle, placement)
    return [1 if cell in placement else 0 for cell in puzzle.eligible_cells]