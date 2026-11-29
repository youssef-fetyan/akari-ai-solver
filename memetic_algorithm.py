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

Planned contents (names only; see CONTRACTS.md C6 and C7):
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
    evaluate,
    genes_to_placement,
    placement_to_genes,
    visible_cells,
)
from solver_types import SolverConfig, SolverResult

Cell = tuple[int, int]

#: Maximum number of full numbered -> conflicts -> single-illuminator passes.
#: Each applied move strictly lowers total_error, so passes end early once a
#: pass changes nothing; the cap only bounds the per-offspring repair cost.
MAX_REPAIR_PASSES = 4

#: Upper bound on conflict-resolution moves in one pass (loop safety net).
MAX_CONFLICT_MOVES = 64


# ---------------------------------------------------------------------------
# Working board
# ---------------------------------------------------------------------------

class _Board:
    """Mutable bulb placement with incrementally maintained error counts.

    Mirrors ``puzzle_engine.evaluate`` (unlit / conflicts / deviation) but
    updates them in O(segment length) per bulb added or removed, so rules can
    cheaply try a move and undo it. The immutable Puzzle is only read.
    """

    def __init__(self, puzzle: Puzzle, placement: Iterable[Cell]) -> None:
        self.puzzle = puzzle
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
    ) -> int:
        """Total error after removing and/or adding one bulb (board unchanged)."""
        if remove is not None:
            self.remove(remove)
        if add is not None:
            self.add(add)
        total = self.total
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


# ---------------------------------------------------------------------------
# Repair rules
# ---------------------------------------------------------------------------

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
        if board.is_lit(cell):  # lit by an earlier addition in this loop
            continue
        candidates = sorted(visible_cells(puzzle, cell) & board.eligible)
        scored = [
            (board.trial_total(add=c), c) for c in candidates
            if c not in board.bulbs
        ]
        choice = _pick_best(scored, board.total, rng)
        if choice is not None:
            board.add(choice)
            changed = True
    return changed


def _resolve_conflicts(board: _Board, rng: random.Random) -> bool:
    """Rule D: resolve bulb pairs that see each other.

    Conflict pairs come from ``evaluate`` (the engine is the source of truth).
    For a pair, each unlocked bulb may be removed or relocated to another
    eligible cell it can see; the best move is applied only if it strictly
    lowers total error (so illumination and numbered cells are weighed, and
    no new conflict can make the result worse). If no pair has an improving
    move the placement is left as is. Bounded by ``MAX_CONFLICT_MOVES``.
    Returns True if anything changed.
    """
    puzzle = board.puzzle
    changed = False
    for _ in range(MAX_CONFLICT_MOVES):
        pairs = evaluate(puzzle, set(board.bulbs)).conflict_pairs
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
            move = _pick_best(scored, board.total, rng)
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
            choice = _pick_best(scored, board.total, rng)
            if choice is None:
                break
            if actual < nc.number:
                board.add(choice)
            else:
                board.remove(choice)
            changed = True
    return changed


# ---------------------------------------------------------------------------
# Repair pipeline (the repair_fn handed to the GA)
# ---------------------------------------------------------------------------

def _repair_genes(
    puzzle: Puzzle, genes: list[int], rng: random.Random
) -> Sequence[int]:
    """Repair one gene vector; matches ``genetic_algorithm.RepairFn``.

    Pipeline: genes -> placement; 0-block sanitising; 4-block and forced
    single-illuminator bulbs (locked); then up to ``MAX_REPAIR_PASSES`` passes
    of numbered-cell repair, conflict resolution and single-illuminator /
    unlit-cell repair, stopping once a pass no longer improves the error.
    Because every applied move is a strict improvement (the forced bulbs are
    the one exception), passes cannot undo each other. If the result is still
    worse than the input, the input genes are returned unchanged.

    The input list is not modified; a new list of int 0/1 genes with the same
    length is returned (an empty vector is returned as an empty list).
    """
    placement = genes_to_placement(puzzle, genes)  # validates length / values
    if not puzzle.eligible_cells:
        return list(genes)

    board = _Board(puzzle, _repair_0_blocks(puzzle, placement))
    start_total = board.total

    _repair_4_blocks(board)
    _repair_single_illuminators(board, rng, forced_only=True)

    for _ in range(MAX_REPAIR_PASSES):
        before = board.total
        _repair_numbered_cells(board, rng)
        _resolve_conflicts(board, rng)
        _repair_single_illuminators(board, rng)
        if board.total >= before:
            break

    if board.total > start_total:
        return list(genes)
    return placement_to_genes(puzzle, board.bulbs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def solve_ma(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
    """Memetic algorithm: the GA loop with the Akari repair hook (Lamarckian).

    Returns the GA's own ``SolverResult`` with only ``algorithm`` relabelled
    to ``"MA"``; status, counters, history and placement are the GA's.
    """
    result = run_ga(puzzle, config, repair_fn=_repair_genes)
    result.algorithm = "MA"
    return result
