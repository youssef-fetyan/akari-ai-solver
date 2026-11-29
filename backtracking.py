"""
backtracking.py
===============
Purpose:
    Complete (exact) search: constraint-based pruning, heuristic cell/value
    ordering, time limit and optional node limit. The only solver allowed to
    return PROVEN_UNSOLVABLE.

Owner: Khudair

Imports / dependencies:
    puzzle_engine, solver_types (plus standard library).

Used by: benchmark.py (via the ALGORITHMS dictionary).

Planned contents (names only; see CONTRACTS.md C6):
    - solve_backtracking                       (public entry point)
    - Internal helpers (names chosen by owner, not frozen): search routine,
      pruning checks, ordering heuristic, time/node-limit checks.

Algorithm overview
------------------
1. Precompute read-only per-run adjacency and visibility indices directly from
   the immutable ``Puzzle`` fields and ``puzzle_engine.visible_cells``.
   Cells in ``puzzle.forbidden_cells`` (adjacent to ``0``-cells) are ruled out
   permanently before search begins.
2. Perform complete binary-branching DFS with an exact undo trail:
   - **Safe constraint-based pruning** (never discards a valid solution):
     * Segment conflicts: placing a bulb rules out every other eligible cell in
       its horizontal and vertical segments.
     * Numbered-cell bounds: prune if ``placed > required`` or
       ``placed + available < required``.
     * Illumination feasibility: prune if any unlit white cell has zero
       remaining available candidate illuminators.
   - **Reversible forced-move propagation** (logical necessities only):
     * Satisfied numbered cell (``placed == required``): rule out all remaining
       undecided adjacent cells.
     * Tight numbered cell (``placed + available == required``): place bulbs on
       all remaining undecided adjacent cells.
     * Single-illuminator unlit cell (``avail_illum == 1``): place a bulb on
       the unique remaining candidate illuminator.
3. **Deterministic heuristic ordering**:
   - Prioritize unsatisfied numbered cells with the smallest slack
     ``(available - needed)``, choosing the undecided neighbor that illuminates
     the most currently unlit cells (breaking ties by unsatisfied adjacent
     numbered cells, then row-major coordinate).
   - Once all numbered cells are satisfied, select the unlit white cell with
     the fewest remaining candidate illuminators (MRV), and branch on the
     candidate illuminating the most currently unlit cells (ties by row-major
     coordinate).
   - Always try placing a bulb before ruling the cell out.
4. Enforce ``config.time_limit`` (``TIMEOUT``) and optional ``config.max_nodes``
   (``NOT_FOUND``) without ever misreporting an interrupted search as
   ``PROVEN_UNSOLVABLE``. Evaluate the returned placement through
   ``puzzle_engine.evaluate`` so reported error counts are always exact.
"""
from __future__ import annotations

import time
from typing import Optional

from puzzle_engine import ErrorBreakdown, Puzzle, evaluate, visible_cells
from solver_types import (
    NOT_FOUND,
    PROVEN_UNSOLVABLE,
    SOLVED,
    TIMEOUT,
    SolverConfig,
    SolverResult,
)

# Cell states over puzzle.white_cells indices.
_UNDECIDED = 0
_BULB = 1
_RULED_OUT = 2

# Undo-trail action tags.
_TRAIL_BULB = 1
_TRAIL_RULE_OUT = 2


class _StopSearch(Exception):
    """Internal control flow for clean termination on time or node limits."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


class _BacktrackingSolver:
    """Self-contained exact search state for a single solve_backtracking run."""

    def __init__(self, puzzle: Puzzle, config: SolverConfig) -> None:
        self._puzzle = puzzle
        self._config = config
        self._deadline = time.perf_counter() + config.time_limit
        self._max_nodes = config.max_nodes

        # Read-only indexed structures derived from the immutable Puzzle.
        self._white_cells = puzzle.white_cells
        num_whites = len(self._white_cells)
        cell_to_wi = {cell: idx for idx, cell in enumerate(self._white_cells)}
        forbidden = puzzle.forbidden_cells
        is_eligible = [cell not in forbidden for cell in self._white_cells]

        vis_whites: list[tuple[int, ...]] = []
        vis_eligible: list[tuple[int, ...]] = []
        for cell in self._white_cells:
            vis_indices = sorted(
                cell_to_wi[v] for v in visible_cells(puzzle, cell)
            )
            vis_whites.append(tuple(vis_indices))
            vis_eligible.append(
                tuple(v for v in vis_indices if is_eligible[v])
            )
        self._vis_whites = tuple(vis_whites)
        self._vis_eligible = tuple(vis_eligible)

        num_required: list[int] = []
        num_adj: list[tuple[int, ...]] = []
        adj_numbered_lists: list[list[int]] = [[] for _ in range(num_whites)]
        for ni, nc in enumerate(puzzle.numbered_cells):
            num_required.append(nc.number)
            elig_adj = tuple(
                sorted(
                    cell_to_wi[adj]
                    for adj in nc.adjacent_whites
                    if is_eligible[cell_to_wi[adj]]
                )
            )
            num_adj.append(elig_adj)
            for wi in elig_adj:
                adj_numbered_lists[wi].append(ni)

        self._num_required = tuple(num_required)
        self._num_adj = tuple(num_adj)
        self._adj_numbered = tuple(tuple(lst) for lst in adj_numbered_lists)

        # Mutable search state (reverted cleanly via _trail).
        self._cell_state = [
            _UNDECIDED if elig else _RULED_OUT for elig in is_eligible
        ]
        self._lit_count = [0] * num_whites
        self._unlit_count = num_whites
        self._avail_illum = [len(cands) for cands in self._vis_eligible]

        num_numbered = len(self._num_required)
        self._num_placed = [0] * num_numbered
        self._num_avail = [len(adj) for adj in self._num_adj]
        self._shortfall = sum(self._num_required)

        self._placement: set[tuple[int, int]] = set()
        self._trail: list[tuple[int, int]] = []

        # Best conflict-free legal partial placement found so far.
        self._best_placement: set[tuple[int, int]] = set()
        self._best_score = (self._unlit_count + self._shortfall, self._unlit_count)

        # Search telemetry.
        self.nodes = 0
        self.backtracks = 0
        self.evaluations = 0

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise _StopSearch(TIMEOUT)

    def _consume_node(self) -> None:
        self._check_time()
        if self._max_nodes is not None and self.nodes >= self._max_nodes:
            raise _StopSearch(NOT_FOUND)
        self.nodes += 1

    def _evaluate_counted(
        self, placement: set[tuple[int, int]]
    ) -> ErrorBreakdown:
        self.evaluations += 1
        return evaluate(self._puzzle, placement)

    def _record_best(self) -> None:
        """Snapshot the current conflict-free placement if it improves error."""
        score = (self._unlit_count + self._shortfall, self._unlit_count)
        if score < self._best_score:
            self._best_score = score
            self._best_placement = set(self._placement)

    def _rule_out(
        self,
        cell_idx: int,
        num_queue: list[int],
        illum_queue: list[int],
    ) -> bool:
        """Mark an eligible cell unavailable for bulbs; return False on conflict.

        Always completes all counter updates before returning so ``_undo`` is
        an exact inverse.
        """
        state = self._cell_state[cell_idx]
        if state == _RULED_OUT:
            return True
        if state == _BULB:
            return False

        self._cell_state[cell_idx] = _RULED_OUT
        self._trail.append((_TRAIL_RULE_OUT, cell_idx))

        ok = True
        for vis_idx in self._vis_whites[cell_idx]:
            remaining = self._avail_illum[vis_idx] - 1
            self._avail_illum[vis_idx] = remaining
            if self._lit_count[vis_idx] == 0:
                if remaining == 0:
                    ok = False
                elif remaining == 1:
                    illum_queue.append(vis_idx)

        for ni in self._adj_numbered[cell_idx]:
            avail = self._num_avail[ni] - 1
            self._num_avail[ni] = avail
            needed = self._num_required[ni] - self._num_placed[ni]
            if avail < needed:
                ok = False
            elif avail == needed and avail > 0:
                num_queue.append(ni)

        return ok

    def _place_bulb(
        self,
        cell_idx: int,
        num_queue: list[int],
        illum_queue: list[int],
    ) -> bool:
        """Place a bulb on an undecided cell and eliminate segment peers."""
        state = self._cell_state[cell_idx]
        if state == _BULB:
            return True
        if state == _RULED_OUT:
            return False

        self._cell_state[cell_idx] = _BULB
        self._placement.add(self._white_cells[cell_idx])
        self._trail.append((_TRAIL_BULB, cell_idx))

        ok = True
        for vis_idx in self._vis_whites[cell_idx]:
            self._avail_illum[vis_idx] -= 1
            if self._lit_count[vis_idx] == 0:
                self._unlit_count -= 1
            self._lit_count[vis_idx] += 1

        for ni in self._adj_numbered[cell_idx]:
            self._num_avail[ni] -= 1
            self._num_placed[ni] += 1
            self._shortfall -= 1
            placed = self._num_placed[ni]
            required = self._num_required[ni]
            if placed > required:
                ok = False
            elif placed == required and self._num_avail[ni] > 0:
                num_queue.append(ni)

        if not ok:
            return False

        # Rule out every other eligible cell sharing a row/column segment.
        for peer_idx in self._vis_eligible[cell_idx]:
            if peer_idx == cell_idx:
                continue
            if not self._rule_out(peer_idx, num_queue, illum_queue):
                return False

        return True

    def _undo(self, trail_mark: int) -> None:
        """Revert all state transitions recorded since ``trail_mark``."""
        while len(self._trail) > trail_mark:
            action, cell_idx = self._trail.pop()
            self._cell_state[cell_idx] = _UNDECIDED
            if action == _TRAIL_RULE_OUT:
                for vis_idx in self._vis_whites[cell_idx]:
                    self._avail_illum[vis_idx] += 1
                for ni in self._adj_numbered[cell_idx]:
                    self._num_avail[ni] += 1
            else:
                self._placement.remove(self._white_cells[cell_idx])
                for vis_idx in self._vis_whites[cell_idx]:
                    self._avail_illum[vis_idx] += 1
                    self._lit_count[vis_idx] -= 1
                    if self._lit_count[vis_idx] == 0:
                        self._unlit_count += 1
                for ni in self._adj_numbered[cell_idx]:
                    self._num_avail[ni] += 1
                    self._num_placed[ni] -= 1
                    self._shortfall += 1

    def _propagate(
        self, num_queue: list[int], illum_queue: list[int]
    ) -> bool:
        """Apply logically forced deductions until fixpoint or contradiction."""
        while num_queue or illum_queue:
            self._check_time()
            if num_queue:
                ni = num_queue.pop()
                placed = self._num_placed[ni]
                avail = self._num_avail[ni]
                required = self._num_required[ni]
                if placed > required or placed + avail < required:
                    return False
                if placed == required and avail > 0:
                    for wi in self._num_adj[ni]:
                        if self._cell_state[wi] == _UNDECIDED:
                            if not self._rule_out(wi, num_queue, illum_queue):
                                return False
                elif placed + avail == required and avail > 0:
                    for wi in self._num_adj[ni]:
                        if self._cell_state[wi] == _UNDECIDED:
                            if not self._place_bulb(wi, num_queue, illum_queue):
                                return False
            else:
                vis_idx = illum_queue.pop()
                if self._lit_count[vis_idx] > 0:
                    continue
                if self._avail_illum[vis_idx] == 0:
                    return False
                if self._avail_illum[vis_idx] == 1:
                    sole_candidate: Optional[int] = None
                    for cand in self._vis_eligible[vis_idx]:
                        if self._cell_state[cand] == _UNDECIDED:
                            sole_candidate = cand
                            break
                    if sole_candidate is None:
                        return False
                    if not self._place_bulb(
                        sole_candidate, num_queue, illum_queue
                    ):
                        return False
        return True

    def _newly_lit_count(self, cell_idx: int) -> int:
        """Count how many currently unlit white cells a bulb here would light."""
        lit_count = self._lit_count
        return sum(1 for vis in self._vis_whites[cell_idx] if lit_count[vis] == 0)

    def _select_branch_cell(self) -> int:
        """Choose the next undecided eligible cell to branch on.

        Heuristic (deterministic, row-major tie-breaking):
        1. If any numbered cell is still unsatisfied, pick the tightest one
           (smallest slack ``avail - needed``, then smallest ``avail``, then
           largest ``needed``, then lowest index). Among its undecided
           neighbors, pick the cell lighting the most currently unlit cells
           (tie-break by unsatisfied adjacent numbered cells, then index).
        2. Otherwise, pick the unlit white cell with the fewest remaining
           candidate illuminators (MRV, tie-break by index), and choose its
           candidate lighting the most currently unlit cells (tie-break by
           index).
        """
        if self._shortfall > 0:
            best_ni = -1
            best_num_key: Optional[tuple[int, int, int, int]] = None
            for ni, required in enumerate(self._num_required):
                needed = required - self._num_placed[ni]
                if needed <= 0:
                    continue
                avail = self._num_avail[ni]
                key = (avail - needed, avail, -needed, ni)
                if best_num_key is None or key < best_num_key:
                    best_num_key = key
                    best_ni = ni

            best_cell = -1
            best_cand_key: Optional[tuple[int, int, int]] = None
            for wi in self._num_adj[best_ni]:
                if self._cell_state[wi] != _UNDECIDED:
                    continue
                unsat_adj = sum(
                    1
                    for adj_ni in self._adj_numbered[wi]
                    if self._num_placed[adj_ni] < self._num_required[adj_ni]
                )
                cand_key = (self._newly_lit_count(wi), unsat_adj, -wi)
                if best_cand_key is None or cand_key > best_cand_key:
                    best_cand_key = cand_key
                    best_cell = wi
            return best_cell

        best_unlit = -1
        best_unlit_key: Optional[tuple[int, int]] = None
        for wi, lit in enumerate(self._lit_count):
            if lit > 0:
                continue
            unlit_key = (self._avail_illum[wi], wi)
            if best_unlit_key is None or unlit_key < best_unlit_key:
                best_unlit_key = unlit_key
                best_unlit = wi

        best_cell = -1
        best_illum_key: Optional[tuple[int, int]] = None
        for cand in self._vis_eligible[best_unlit]:
            if self._cell_state[cand] != _UNDECIDED:
                continue
            illum_key = (self._newly_lit_count(cand), -cand)
            if best_illum_key is None or illum_key > best_illum_key:
                best_illum_key = illum_key
                best_cell = cand
        return best_cell

    def _search(self) -> Optional[ErrorBreakdown]:
        """Recursive complete DFS over the remaining undecided cells."""
        if self._unlit_count == 0 and self._shortfall == 0:
            breakdown = self._evaluate_counted(self._placement)
            if breakdown.total_error == 0:
                return breakdown
            return None

        branch_cell = self._select_branch_cell()

        # Value ordering: try placing a bulb first to make illumination
        # progress quickly, then explore excluding the cell.
        for place_bulb in (True, False):
            self._consume_node()
            mark = len(self._trail)
            num_queue: list[int] = []
            illum_queue: list[int] = []
            if place_bulb:
                ok = self._place_bulb(branch_cell, num_queue, illum_queue)
            else:
                ok = self._rule_out(branch_cell, num_queue, illum_queue)

            if ok and self._propagate(num_queue, illum_queue):
                self._record_best()
                solved = self._search()
                if solved is not None:
                    return solved

            self._undo(mark)
            self.backtracks += 1

        return None

    def run(self) -> SolverResult:
        """Execute complete backtracking search and return a SolverResult."""
        # Fast path: puzzle already satisfied by the empty placement (e.g., no
        # white cells and no positive numbered constraints). Checked before the
        # clock so trivially solved boards beat tight time limits.
        if self._unlit_count == 0 and self._shortfall == 0:
            breakdown = self._evaluate_counted(set())
            if breakdown.total_error == 0:
                return self._build_result(
                    status=SOLVED,
                    placement=set(),
                    breakdown=breakdown,
                    message="Solved immediately by empty placement.",
                )

        try:
            self._consume_node()

            # Static feasibility check and initial forced-move seeding.
            num_queue: list[int] = []
            illum_queue: list[int] = []
            feasible = True

            for ni, required in enumerate(self._num_required):
                avail = self._num_avail[ni]
                if avail < required:
                    feasible = False
                    break
                if avail == required and avail > 0:
                    num_queue.append(ni)

            if feasible:
                for wi, avail in enumerate(self._avail_illum):
                    if avail == 0:
                        feasible = False
                        break
                    if avail == 1:
                        illum_queue.append(wi)

            if feasible and self._propagate(num_queue, illum_queue):
                self._record_best()
                solved = self._search()
                if solved is not None:
                    return self._build_result(
                        status=SOLVED,
                        placement=set(self._placement),
                        breakdown=solved,
                        message=(
                            f"Solved in {self.nodes} nodes and "
                            f"{self.backtracks} backtracks "
                            f"({self.evaluations} evaluations)."
                        ),
                    )

            status = PROVEN_UNSOLVABLE
        except _StopSearch as stop:
            status = stop.status

        breakdown = self._evaluate_counted(self._best_placement)
        if status == PROVEN_UNSOLVABLE:
            message = (
                f"Proven unsolvable after {self.nodes} nodes and "
                f"{self.backtracks} backtracks "
                f"(best error: unlit={breakdown.unlit}, "
                f"conflicts={breakdown.conflicts}, "
                f"deviation={breakdown.deviation})."
            )
        elif status == TIMEOUT:
            message = (
                f"Time limit ({self._config.time_limit}s) reached after "
                f"{self.nodes} nodes and {self.backtracks} backtracks "
                f"(best error: unlit={breakdown.unlit}, "
                f"conflicts={breakdown.conflicts}, "
                f"deviation={breakdown.deviation})."
            )
        else:
            message = (
                f"Node limit ({self._max_nodes}) reached after "
                f"{self.nodes} nodes and {self.backtracks} backtracks "
                f"(best error: unlit={breakdown.unlit}, "
                f"conflicts={breakdown.conflicts}, "
                f"deviation={breakdown.deviation})."
            )

        return self._build_result(
            status=status,
            placement=set(self._best_placement),
            breakdown=breakdown,
            message=message,
        )

    def _build_result(
        self,
        status: str,
        placement: set[tuple[int, int]],
        breakdown: ErrorBreakdown,
        message: str,
    ) -> SolverResult:
        return SolverResult(
            algorithm="Backtracking",
            puzzle=self._puzzle.name,
            seed=self._config.seed,
            status=status,
            placement=placement,
            unlit=breakdown.unlit,
            conflicts=breakdown.conflicts,
            deviation=breakdown.deviation,
            weighted_error=None,
            nodes=self.nodes,
            backtracks=self.backtracks,
            generations=0,
            evaluations=self.evaluations,
            history=[],
            message=message,
        )


def solve_backtracking(puzzle: Puzzle, config: SolverConfig) -> SolverResult:
    """Solve an Akari puzzle using complete, deterministic backtracking search.

    Uses safe constraint-based pruning, reversible forced-move propagation,
    and deterministic MRV/coverage heuristic ordering. Respects
    ``config.time_limit`` (returning ``TIMEOUT``) and optional
    ``config.max_nodes`` (returning ``NOT_FOUND``), and is the only solver
    allowed to return ``PROVEN_UNSOLVABLE`` when exhaustive search finishes
    without hitting any limit.

    Leaves ``elapsed_seconds`` (``0.0``), ``validated`` (``None``), and
    ``weighted_error`` (``None``) for ``benchmark.run_one`` per CONTRACTS.md.
    """
    return _BacktrackingSolver(puzzle, config).run()
