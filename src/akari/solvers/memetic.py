"""
memetic_algorithm.py
====================
Purpose:
    Memetic algorithm = the GA loop plus a Lamarckian repair step. Holds the
    static repair rules (4-block, 0-block, single-illuminator cell, conflict
    resolution, numbered-cell repair) and supplies them as repair_fn.

Owner: Zein

Imports / dependencies:
    puzzle_engine, solver_types, genetic_algorithm (plus standard library).

Used by: benchmark.py (via the ALGORITHMS dictionary).

Contents (see CONTRACTS.md C6 and C7):
    - solve_ma                (public entry point; calls run_ga with repair_fn)
    - Internal helpers (names chosen by owner, not frozen): repair_fn
      builder/function, one function per repair rule above.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence

from akari.solvers.genetic import _deadline_checker, run_ga
from akari.core.engine import (
    Puzzle,
    genes_to_placement,
    placement_to_genes,
    visible_cells,
)
from akari.core.types import SolverConfig, SolverResult

Cell = tuple[int, int]

MAX_REPAIR_PASSES = 4

MAX_CONFLICT_MOVES = 64

_EPS = 1e-9


class _PuzzleData:
    """Static per-puzzle lookup tables precomputed once per MA run."""

    __slots__ = (
        "puzzle",
        "eligible",
        "h_id",
        "v_id",
        "numbers_of",
        "required",
        "initial_deviation",
        "visible_eligible",
        "saturated_bulbs",
        "forced_single_illuminators",
        "numbered_eligible_adj",
    )

    def __init__(self, puzzle: Puzzle) -> None:
        self.puzzle = puzzle
        eligible: frozenset[Cell] = frozenset(puzzle.eligible_cells)
        self.eligible = eligible

        h_id: dict[Cell, int] = {}
        v_id: dict[Cell, int] = {}
        for i, seg in enumerate(puzzle.h_segments):
            for cell in seg:
                h_id[cell] = i
        for i, seg in enumerate(puzzle.v_segments):
            for cell in seg:
                v_id[cell] = i
        self.h_id = h_id
        self.v_id = v_id

        numbers_of_lists: dict[Cell, list[int]] = {}
        required: list[int] = []
        numbered_eligible_adj: list[tuple[Cell, ...]] = []
        saturated_bulbs: list[Cell] = []
        saturated_seen: set[Cell] = set()
        for i, nc in enumerate(puzzle.numbered_cells):
            required.append(nc.number)
            for cell in nc.adjacent_whites:
                numbers_of_lists.setdefault(cell, []).append(i)
            elig_adj = tuple(c for c in nc.adjacent_whites if c in eligible)
            numbered_eligible_adj.append(elig_adj)
            if nc.number != 0 and nc.number == len(elig_adj):
                for cell in elig_adj:
                    if cell not in saturated_seen:
                        saturated_seen.add(cell)
                        saturated_bulbs.append(cell)

        self.numbers_of: dict[Cell, tuple[int, ...]] = {
            cell: tuple(indices) for cell, indices in numbers_of_lists.items()
        }
        self.required: tuple[int, ...] = tuple(required)
        self.initial_deviation: int = sum(required)
        self.numbered_eligible_adj: tuple[tuple[Cell, ...], ...] = tuple(
            numbered_eligible_adj
        )
        self.saturated_bulbs: tuple[Cell, ...] = tuple(saturated_bulbs)

        visible_eligible: dict[Cell, tuple[Cell, ...]] = {}
        forced_single: list[Cell] = []
        forced_seen: set[Cell] = set()
        for cell in puzzle.white_cells:
            cands = tuple(sorted(visible_cells(puzzle, cell) & eligible))
            visible_eligible[cell] = cands
            if len(cands) == 1:
                only = cands[0]
                if only not in forced_seen:
                    forced_seen.add(only)
                    forced_single.append(only)
        self.visible_eligible = visible_eligible
        self.forced_single_illuminators: tuple[Cell, ...] = tuple(forced_single)


class _Board:
    """Mutable bulb placement with incrementally maintained error counts.

    Mirrors ``puzzle_engine.evaluate`` (unlit / conflicts / deviation) but
    updates them in O(segment length) per bulb added or removed, so rules can
    cheaply try a move and undo it. The immutable Puzzle is only read.
    """

    def __init__(
        self,
        puzzle: Puzzle,
        placement: Iterable[Cell],
        weights: Sequence[float] = (1, 1, 1),
        _data: _PuzzleData | None = None,
    ) -> None:
        data = (
            _data
            if (_data is not None and _data.puzzle is puzzle)
            else _PuzzleData(puzzle)
        )
        self._data = data
        self.puzzle = puzzle
        self.weights = tuple(weights)
        self.eligible: frozenset[Cell] = data.eligible
        self.bulbs: set[Cell] = set()
        self.locked: set[Cell] = set()

        self._h_id = data.h_id
        self._v_id = data.v_id
        self._h_cnt = [0] * len(puzzle.h_segments)
        self._v_cnt = [0] * len(puzzle.v_segments)

        self._numbers_of = data.numbers_of
        self._required = data.required
        self._actual = [0] * len(puzzle.numbered_cells)

        self.unlit = len(puzzle.white_cells)
        self.conflicts = 0
        self.deviation = data.initial_deviation

        for cell in sorted(placement):
            self.add(cell)

    @property
    def total(self) -> int:
        """Raw total error: unlit + conflicts + deviation."""
        return self.unlit + self.conflicts + self.deviation

    @property
    def weighted(self) -> float:
        """Weighted error, same formula as ``genetic_algorithm.weighted_error``.

        Recomputed from the integer counters each time (no float drift). This
        is the objective every repair move tries to lower, so repair and the
        GA optimise the same thing.
        """
        w_unlit, w_conflicts, w_deviation = self.weights
        return (
            w_unlit * self.unlit
            + w_conflicts * self.conflicts
            + w_deviation * self.deviation
        )

    def actual(self, index: int) -> int:
        """Number of bulbs around the ``index``-th numbered cell."""
        return self._actual[index]

    def is_lit(self, cell: Cell) -> bool:
        """True if some bulb lights ``cell`` (its own bulb counts)."""
        return self._h_cnt[self._h_id[cell]] > 0 or self._v_cnt[self._v_id[cell]] > 0

    def unlit_cells(self) -> list[Cell]:
        """Currently unlit white cells in row-major order."""
        return [
            w for w in self.puzzle.white_cells
            if self._h_cnt[self._h_id[w]] == 0 and self._v_cnt[self._v_id[w]] == 0
        ]

    def conflict_pairs(self) -> list[tuple[Cell, Cell]]:
        """Pairs of bulbs that see each other, as ``evaluate`` would report them.

        Same content and order as ``ErrorBreakdown.conflict_pairs`` (each pair
        ``(a, b)`` with ``a < b``, the list sorted), but computed from the
        board's own segment counters without any ``evaluate`` call, so repair
        work is not mistaken for GA fitness evaluations (CONTRACTS.md C6).
        """
        pairs: list[tuple[Cell, Cell]] = []
        groups = (
            (self._h_cnt, self.puzzle.h_segments),
            (self._v_cnt, self.puzzle.v_segments),
        )
        for counts, segments in groups:
            for count, segment in zip(counts, segments):
                if count < 2:
                    continue
                in_segment = sorted(c for c in segment if c in self.bulbs)
                for i, a in enumerate(in_segment):
                    for b in in_segment[i + 1:]:
                        pairs.append((a, b))
        pairs.sort()
        return pairs

    def add(self, cell: Cell) -> None:
        """Place a bulb on a white cell (no-op if already present)."""
        if cell in self.bulbs:
            return
        hs, vs = self._h_id[cell], self._v_id[cell]
        self.conflicts += self._h_cnt[hs] + self._v_cnt[vs]
        if self._h_cnt[hs] == 0:
            for w in self.puzzle.h_segments[hs]:
                if self._v_cnt[self._v_id[w]] == 0:
                    self.unlit -= 1
        self._h_cnt[hs] += 1
        if self._v_cnt[vs] == 0:
            for w in self.puzzle.v_segments[vs]:
                if self._h_cnt[self._h_id[w]] == 0:
                    self.unlit -= 1
        self._v_cnt[vs] += 1
        for i in self._numbers_of.get(cell, ()):
            before = abs(self._actual[i] - self._required[i])
            self._actual[i] += 1
            self.deviation += abs(self._actual[i] - self._required[i]) - before
        self.bulbs.add(cell)

    def remove(self, cell: Cell) -> None:
        """Remove an existing bulb (exact inverse of ``add``; no-op if absent)."""
        if cell not in self.bulbs:
            return
        hs, vs = self._h_id[cell], self._v_id[cell]
        self._v_cnt[vs] -= 1
        if self._v_cnt[vs] == 0:
            for w in self.puzzle.v_segments[vs]:
                if self._h_cnt[self._h_id[w]] == 0:
                    self.unlit += 1
        self._h_cnt[hs] -= 1
        if self._h_cnt[hs] == 0:
            for w in self.puzzle.h_segments[hs]:
                if self._v_cnt[self._v_id[w]] == 0:
                    self.unlit += 1
        self.conflicts -= self._h_cnt[hs] + self._v_cnt[vs]
        for i in self._numbers_of.get(cell, ()):
            before = abs(self._actual[i] - self._required[i])
            self._actual[i] -= 1
            self.deviation += abs(self._actual[i] - self._required[i]) - before
        self.bulbs.discard(cell)

    def trial_total(
        self, remove: Cell | None = None, add: Cell | None = None
    ) -> float:
        """Weighted error after removing and/or adding one bulb (board unchanged)."""
        removed = remove is not None and remove in self.bulbs
        if removed:
            self.remove(remove)
        added = add is not None and add not in self.bulbs
        if added:
            self.add(add)
        total = self.weighted
        if added:
            self.remove(add)
        if removed:
            self.add(remove)
        return total


def _pick_best(
    scored: Sequence[tuple[float, Cell | tuple[Cell, Cell | None]]],
    current_total: float,
    rng: random.Random,
):
    """Best strictly improving move (within ``_EPS``), or None. Ties broken with rng."""
    if not scored:
        return None
    best_total = min(total for total, _ in scored)
    if best_total >= current_total - _EPS:
        return None
    ties = [move for total, move in scored if total <= best_total + _EPS]
    return ties[0] if len(ties) == 1 else rng.choice(ties)


def _repair_0_blocks(puzzle: Puzzle, placement: Iterable[Cell]) -> set[Cell]:
    """Rule B: drop bulbs on forbidden cells (next to a 0) and on non-white cells.

    Returns a new set; the Puzzle is never touched. Gene conversion already
    keeps bulbs off forbidden cells, so this is a safety net for placements
    assembled by other code.
    """
    white = set(puzzle.white_cells)
    return {
        cell for cell in placement
        if cell in white and cell not in puzzle.forbidden_cells
    }


def _repair_4_blocks(board: _Board) -> bool:
    """Rule A: fill "saturated" numbered cells (the canonical case is a 4).

    A numbered cell whose number equals its count of eligible white neighbours
    needs a bulb on every one of them in any valid solution. Those bulbs are
    placed (even if they currently add conflicts) and locked so later rules
    keep them. Cells whose number exceeds the eligible neighbours are
    unsatisfiable locally and are skipped. Returns True if anything changed.
    """
    changed = False
    for cell in board._data.saturated_bulbs:
        if cell not in board.bulbs:
            board.add(cell)
            changed = True
        board.locked.add(cell)
    return changed


def _repair_single_illuminators(
    board: _Board, rng: random.Random, forced_only: bool = False
) -> bool:
    """Rule C: repair white cells by their possible illuminators.

    Possible illuminators of a cell are ``visible_cells(puzzle, cell)``
    (which includes the cell itself) restricted to eligible cells.

    * Exactly one candidate: that bulb is forced in every solution, so it is
      placed and locked unconditionally.
    * Several candidates (skipped when ``forced_only``): for each currently
      unlit cell, add the candidate giving the lowest weighted error, only if
      that strictly improves it. Ties are broken with ``rng``.
    * No candidate: the cell can never be lit; nothing to do.

    Returns True if anything changed.
    """
    data = board._data
    changed = False

    for only in data.forced_single_illuminators:
        if only not in board.bulbs:
            board.add(only)
            changed = True
        board.locked.add(only)

    if forced_only:
        return changed

    visible_eligible = data.visible_eligible
    for cell in board.unlit_cells():
        if board.is_lit(cell):
            continue
        candidates = visible_eligible[cell]
        scored = [
            (board.trial_total(add=c), c) for c in candidates
            if c not in board.bulbs
        ]
        choice = _pick_best(scored, board.weighted, rng)
        if choice is not None:
            board.add(choice)
            changed = True
    return changed


def _resolve_conflicts(
    board: _Board,
    rng: random.Random,
    timed_out: Callable[[], bool] | None = None,
) -> bool:
    """Rule D: resolve bulb pairs that see each other.

    Conflict pairs come from ``_Board.conflict_pairs`` (no ``evaluate`` call;
    the board's counters are kept equal to the engine's). For a pair, each
    unlocked bulb may be removed or relocated to another eligible cell it
    can see; the best move is applied only if it strictly lowers weighted error
    (so illumination and numbered cells are weighed, and no new conflict can
    make the result worse). If no pair has an improving move the placement is
    left as is. Bounded by ``MAX_CONFLICT_MOVES`` and optional ``timed_out``.
    Returns True if anything changed.
    """
    visible_eligible = board._data.visible_eligible
    changed = False
    for _ in range(MAX_CONFLICT_MOVES):
        if timed_out is not None and timed_out():
            break
        pairs = board.conflict_pairs()
        if not pairs:
            break
        applied = False
        for pair in pairs:
            scored: list[tuple[float, tuple[Cell, Cell | None]]] = []
            for bulb in pair:
                if bulb in board.locked:
                    continue
                scored.append((board.trial_total(remove=bulb), (bulb, None)))
                for target in visible_eligible[bulb]:
                    if target != bulb and target not in board.bulbs:
                        scored.append(
                            (board.trial_total(remove=bulb, add=target),
                             (bulb, target))
                        )
            move = _pick_best(scored, board.weighted, rng)
            if move is not None:
                source, target = move
                board.remove(source)
                if target is not None:
                    board.add(target)
                applied = changed = True
                break
        if not applied:
            break
    return changed


def _repair_numbered_cells(board: _Board, rng: random.Random) -> bool:
    """Rule E: move each numbered cell's adjacent bulb count toward its number.

    Too few bulbs: try adding a bulb on an eligible empty neighbour.
    Too many: try removing an unlocked neighbouring bulb.
    The best candidate is applied only if weighted error strictly drops, so
    candidates that create conflicts or unlit cells outweighing the gain are
    rejected (neighbouring constraints may make a local fix impossible).
    Returns True if anything changed.
    """
    changed = False
    elig_adjs = board._data.numbered_eligible_adj
    for index, nc in enumerate(board.puzzle.numbered_cells):
        elig_adj = elig_adjs[index]
        for _ in range(len(nc.adjacent_whites)):
            actual = board.actual(index)
            if actual == nc.number:
                break
            if actual < nc.number:
                scored = [
                    (board.trial_total(add=c), c) for c in elig_adj
                    if c not in board.bulbs
                ]
            else:
                scored = [
                    (board.trial_total(remove=c), c) for c in nc.adjacent_whites
                    if c in board.bulbs and c not in board.locked
                ]
            choice = _pick_best(scored, board.weighted, rng)
            if choice is None:
                break
            if actual < nc.number:
                board.add(choice)
            else:
                board.remove(choice)
            changed = True
    return changed


def _repair_genes(
    puzzle: Puzzle,
    genes: list[int],
    rng: random.Random,
    weights: Sequence[float] = (1, 1, 1),
    *,
    _data: _PuzzleData | None = None,
    timed_out: Callable[[], bool] | None = None,
) -> Sequence[int]:
    """Repair one gene vector; matches ``genetic_algorithm.RepairFn``.

    Pipeline: genes -> placement (already restricted to ``puzzle.eligible_cells``,
    so 0-block cells are excluded by encoding); 4-block and forced
    single-illuminator bulbs (locked); then up to ``MAX_REPAIR_PASSES`` passes
    of numbered-cell repair, conflict resolution and single-illuminator /
    unlit-cell repair, stopping once a pass no longer improves the error or
    ``timed_out`` signals that the time limit elapsed. "Error" here is the
    weighted error with ``weights`` (default (1, 1, 1), i.e. the raw total),
    the same objective the GA minimises.
    Note: with a zero weight, moves that only change that term are never
    "strict improvements", so the repair ignores that term (as the GA does).
    Because every applied move is a strict improvement (the forced bulbs are
    the one exception), passes cannot undo each other. If the result is still
    worse than the input, the input genes are returned unchanged.

    The input list is not modified; a new list of int 0/1 genes with the same
    length is returned (an empty vector is returned as an empty list).
    """
    placement = genes_to_placement(puzzle, genes)
    if not puzzle.eligible_cells:
        return list(genes)

    board = _Board(puzzle, placement, weights, _data=_data)
    start_total = board.weighted

    _repair_4_blocks(board)
    _repair_single_illuminators(board, rng, forced_only=True)

    for _ in range(MAX_REPAIR_PASSES):
        if timed_out is not None and timed_out():
            break
        before = board.weighted
        _repair_numbered_cells(board, rng)
        _resolve_conflicts(board, rng, timed_out=timed_out)
        if timed_out is not None and timed_out():
            break
        _repair_single_illuminators(board, rng)
        if board.weighted >= before - _EPS:
            break

    if board.weighted > start_total + _EPS:
        return list(genes)
    return placement_to_genes(puzzle, board.bulbs)


def _make_repair_fn(
    puzzle: Puzzle,
    weights: Sequence[float],
    timed_out: Callable[[], bool] | None = None,
):
    """Bind precomputed puzzle data, ``weights``, and ``timed_out`` into a C7 repair_fn.

    The GA calls ``repair_fn(puzzle, genes, rng)``; the precomputed tables,
    weights, and optional timeout predicate ride along in the closure so the
    frozen C7 contract signature does not change.
    """
    weights_tuple = tuple(weights)
    cached_data = _PuzzleData(puzzle)

    def repair_fn(
        p: Puzzle, genes: list[int], rng: random.Random
    ) -> Sequence[int]:
        data = cached_data if p is puzzle else None
        return _repair_genes(
            p, genes, rng, weights_tuple, _data=data, timed_out=timed_out
        )

    return repair_fn


def solve_ma(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
    """Memetic algorithm: the GA loop with the Akari repair hook (Lamarckian).

    Returns the GA's own ``SolverResult`` with only ``algorithm`` relabelled
    to ``"MA"``; status, counters, history and placement are the GA's.
    """
    timed_out = _deadline_checker(config.time_limit)
    result = run_ga(
        puzzle,
        config,
        repair_fn=_make_repair_fn(puzzle, config.weights, timed_out=timed_out),
    )
    result.algorithm = "MA"
    return result
