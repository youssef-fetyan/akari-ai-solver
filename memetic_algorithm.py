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
from collections.abc import Iterable, Sequence

from genetic_algorithm import run_ga
from puzzle_engine import (
    Puzzle,
    genes_to_placement,
    placement_to_genes,
    visible_cells,
)
from solver_types import SolverConfig, SolverResult

Cell = tuple[int, int]

MAX_REPAIR_PASSES = 4

MAX_CONFLICT_MOVES = 64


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
    ) -> None:
        self.puzzle = puzzle
        self.weights = tuple(weights)
        self.eligible: frozenset[Cell] = frozenset(puzzle.eligible_cells)
        self.bulbs: set[Cell] = set()
        self.locked: set[Cell] = set()

        self._h_id: dict[Cell, int] = {}
        self._v_id: dict[Cell, int] = {}
        for i, seg in enumerate(puzzle.h_segments):
            for cell in seg:
                self._h_id[cell] = i
        for i, seg in enumerate(puzzle.v_segments):
            for cell in seg:
                self._v_id[cell] = i
        self._h_cnt = [0] * len(puzzle.h_segments)
        self._v_cnt = [0] * len(puzzle.v_segments)

        self._numbers_of: dict[Cell, list[int]] = {}
        self._required = [nc.number for nc in puzzle.numbered_cells]
        self._actual = [0] * len(puzzle.numbered_cells)
        for i, nc in enumerate(puzzle.numbered_cells):
            for cell in nc.adjacent_whites:
                self._numbers_of.setdefault(cell, []).append(i)

        self.unlit = len(puzzle.white_cells)
        self.conflicts = 0
        self.deviation = sum(self._required)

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
        """Place a bulb on a (not yet occupied) white cell."""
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
        """Remove an existing bulb (exact inverse of ``add``)."""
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
        if remove is not None:
            self.remove(remove)
        if add is not None:
            self.add(add)
        total = self.weighted
        if add is not None:
            self.remove(add)
        if remove is not None:
            self.add(remove)
        return total


def _pick_best(
    scored: Sequence[tuple[int, Cell | tuple[Cell | None, Cell | None]]],
    current_total: int,
    rng: random.Random,
):
    """Best strictly improving move, or None. Exact ties are broken with rng."""
    if not scored:
        return None
    best_total = min(total for total, _ in scored)
    if best_total >= current_total:
        return None
    ties = [move for total, move in scored if total == best_total]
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
    for nc in board.puzzle.numbered_cells:
        eligible_adj = [c for c in nc.adjacent_whites if c in board.eligible]
        if nc.number == 0 or nc.number != len(eligible_adj):
            continue
        for cell in eligible_adj:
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
      unlit cell, add the candidate giving the lowest total error, only if that
      strictly improves it. Ties are broken with ``rng``.
    * No candidate: the cell can never be lit; nothing to do.

    Returns True if anything changed.
    """
    puzzle = board.puzzle
    changed = False

    for cell in puzzle.white_cells:
        candidates = visible_cells(puzzle, cell) & board.eligible
        if len(candidates) == 1:
            (only,) = candidates
            if only not in board.bulbs:
                board.add(only)
                changed = True
            board.locked.add(only)

    if forced_only:
        return changed

    for cell in board.unlit_cells():
        if board.is_lit(cell):
            continue
        candidates = sorted(visible_cells(puzzle, cell) & board.eligible)
        scored = [
            (board.trial_total(add=c), c) for c in candidates
            if c not in board.bulbs
        ]
        choice = _pick_best(scored, board.weighted, rng)
        if choice is not None:
            board.add(choice)
            changed = True
    return changed


def _resolve_conflicts(board: _Board, rng: random.Random) -> bool:
    """Rule D: resolve bulb pairs that see each other.

    Conflict pairs come from ``_Board.conflict_pairs`` (no ``evaluate`` call;
    the board's counters are kept equal to the engine's). For a pair, each
    unlocked bulb may be removed or relocated to another eligible cell it
    can see; the best move is applied only if it strictly lowers total error
    (so illumination and numbered cells are weighed, and no new conflict can
    make the result worse). If no pair has an improving
    move the placement is left as is. Bounded by ``MAX_CONFLICT_MOVES``.
    Returns True if anything changed.
    """
    puzzle = board.puzzle
    changed = False
    for _ in range(MAX_CONFLICT_MOVES):
        pairs = board.conflict_pairs()
        if not pairs:
            break
        applied = False
        for pair in pairs:
            scored: list[tuple[int, tuple[Cell | None, Cell | None]]] = []
            for bulb in pair:
                if bulb in board.locked:
                    continue
                scored.append((board.trial_total(remove=bulb), (bulb, None)))
                for target in sorted(visible_cells(puzzle, bulb)):
                    if (target != bulb and target in board.eligible
                            and target not in board.bulbs):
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
    The best candidate is applied only if raw total error strictly drops, so
    candidates that create conflicts or unlit cells outweighing the gain are
    rejected (neighbouring constraints may make a local fix impossible).
    Returns True if anything changed.
    """
    changed = False
    for index, nc in enumerate(board.puzzle.numbered_cells):
        for _ in range(len(nc.adjacent_whites)):
            actual = board.actual(index)
            if actual == nc.number:
                break
            if actual < nc.number:
                scored = [
                    (board.trial_total(add=c), c) for c in nc.adjacent_whites
                    if c in board.eligible and c not in board.bulbs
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
) -> Sequence[int]:
    """Repair one gene vector; matches ``genetic_algorithm.RepairFn``.

    Pipeline: genes -> placement; 0-block sanitising; 4-block and forced
    single-illuminator bulbs (locked); then up to ``MAX_REPAIR_PASSES`` passes
    of numbered-cell repair, conflict resolution and single-illuminator /
    unlit-cell repair, stopping once a pass no longer improves the error.
    "Error" here is the weighted error with ``weights`` (default (1, 1, 1),
    i.e. the raw total), the same objective the GA minimises.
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

    board = _Board(puzzle, _repair_0_blocks(puzzle, placement), weights)
    start_total = board.weighted

    _repair_4_blocks(board)
    _repair_single_illuminators(board, rng, forced_only=True)

    for _ in range(MAX_REPAIR_PASSES):
        before = board.weighted
        _repair_numbered_cells(board, rng)
        _resolve_conflicts(board, rng)
        _repair_single_illuminators(board, rng)
        if board.weighted >= before:
            break

    if board.weighted > start_total:
        return list(genes)
    return placement_to_genes(puzzle, board.bulbs)


def _make_repair_fn(weights: Sequence[float]):
    """Bind ``weights`` into a repair_fn with the frozen C7 signature.

    The GA calls ``repair_fn(puzzle, genes, rng)``; the weights ride along in
    the closure, so the contract signature does not change.
    """
    weights = tuple(weights)

    def repair_fn(
        puzzle: Puzzle, genes: list[int], rng: random.Random
    ) -> Sequence[int]:
        return _repair_genes(puzzle, genes, rng, weights)

    return repair_fn


def solve_ma(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
    """Memetic algorithm: the GA loop with the Akari repair hook (Lamarckian).

    Returns the GA's own ``SolverResult`` with only ``algorithm`` relabelled
    to ``"MA"``; status, counters, history and placement are the GA's.
    """
    result = run_ga(
        puzzle, config, repair_fn=_make_repair_fn(config.weights)
    )
    result.algorithm = "MA"
    return result
