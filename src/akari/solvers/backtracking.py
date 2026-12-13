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

Contents (see CONTRACTS.md C6):
    - solve_backtracking                       (public entry point)
    - Internal helpers (names chosen by owner, not frozen): search routine,
      pruning checks, ordering heuristic, time/node-limit checks.

Algorithm overview
------------------
1. Precompute read-only per-run adjacency and visibility indices directly from
   the immutable ``Puzzle`` fields (``white_cells``, ``numbered_cells``,
   ``eligible_cells``) and ``puzzle_engine.visible_cells``. Any white cell
   outside ``puzzle.eligible_cells`` (i.e., in ``puzzle.forbidden_cells``) is
   ruled out permanently before search begins.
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

from enum import IntEnum
import time
from typing import Optional

from akari.core.engine import ErrorBreakdown, Puzzle, evaluate, visible_cells
from akari.core.types import (
    NOT_FOUND,
    PROVEN_UNSOLVABLE,
    SOLVED,
    TIMEOUT,
    SolverConfig,
    SolverResult,
)


class _CellState(IntEnum):
    """Per-cell assignment state over puzzle.white_cells indices."""

    UNDECIDED = 0
    BULB = 1
    RULED_OUT = 2


class _TrailAction(IntEnum):
    """Reversible state transition recorded on the undo trail."""

    BULB = 1
    RULED_OUT = 2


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

        self._white_cells = puzzle.white_cells
        white_count = len(self._white_cells)
        cell_to_wi = {cell: idx for idx, cell in enumerate(self._white_cells)}
        eligible_set = set(puzzle.eligible_cells)
        is_eligible = [cell in eligible_set for cell in self._white_cells]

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

        numbered_required: list[int] = []
        numbered_adj: list[tuple[int, ...]] = []
        adj_numbered_lists: list[list[int]] = [[] for _ in range(white_count)]
        for ni, nc in enumerate(puzzle.numbered_cells):
            numbered_required.append(nc.number)
            elig_adj = tuple(
                sorted(
                    cell_to_wi[adj]
                    for adj in nc.adjacent_whites
                    if is_eligible[cell_to_wi[adj]]
                )
            )
            numbered_adj.append(elig_adj)
            for wi in elig_adj:
                adj_numbered_lists[wi].append(ni)

        self._numbered_required = tuple(numbered_required)
        self._numbered_adj = tuple(numbered_adj)
        self._adj_numbered = tuple(tuple(lst) for lst in adj_numbered_lists)

        self._cell_state = [
            _CellState.UNDECIDED if elig else _CellState.RULED_OUT
            for elig in is_eligible
        ]
        self._lit_count = [0] * white_count
        self._unlit_count = white_count
        self._avail_illum = [len(cands) for cands in self._vis_eligible]

        numbered_count = len(self._numbered_required)
        self._numbered_placed = [0] * numbered_count
        self._numbered_avail = [len(adj) for adj in self._numbered_adj]
        self._shortfall = sum(self._numbered_required)

        self._placement: set[tuple[int, int]] = set()
        self._trail: list[tuple[_TrailAction, int]] = []
        self._numbered_queue: list[int] = []
        self._illum_queue: list[int] = []

        self._best_placement: set[tuple[int, int]] = set()
        self._best_score = (self._unlit_count + self._shortfall, self._unlit_count)

        self.nodes = 0
        self.backtracks = 0
        self.evaluations = 0

    def _is_solved_state(self) -> bool:
        return self._unlit_count == 0 and self._shortfall == 0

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

    def _rule_out(self, cell_idx: int) -> bool:
        """Mark an eligible cell unavailable for bulbs; return False on conflict.

        Always completes all counter updates before returning so ``_undo`` is
        an exact inverse.
        """
        state = self._cell_state[cell_idx]
        if state == _CellState.RULED_OUT:
            return True
        if state == _CellState.BULB:
            return False

        self._cell_state[cell_idx] = _CellState.RULED_OUT
        self._trail.append((_TrailAction.RULED_OUT, cell_idx))

        ok = True
        for vis_idx in self._vis_whites[cell_idx]:
            remaining = self._avail_illum[vis_idx] - 1
            self._avail_illum[vis_idx] = remaining
            if self._lit_count[vis_idx] == 0:
                if remaining == 0:
                    ok = False
                elif remaining == 1:
                    self._illum_queue.append(vis_idx)

        for ni in self._adj_numbered[cell_idx]:
            avail = self._numbered_avail[ni] - 1
            self._numbered_avail[ni] = avail
            needed = self._numbered_required[ni] - self._numbered_placed[ni]
            if avail < needed:
                ok = False
            elif avail == needed and avail > 0:
                self._numbered_queue.append(ni)

        return ok

    def _place_bulb(self, cell_idx: int) -> bool:
        """Place a bulb on an undecided cell and eliminate segment peers."""
        state = self._cell_state[cell_idx]
        if state == _CellState.BULB:
            return True
        if state == _CellState.RULED_OUT:
            return False

        self._cell_state[cell_idx] = _CellState.BULB
        self._placement.add(self._white_cells[cell_idx])
        self._trail.append((_TrailAction.BULB, cell_idx))

        ok = True
        for vis_idx in self._vis_whites[cell_idx]:
            self._avail_illum[vis_idx] -= 1
            if self._lit_count[vis_idx] == 0:
                self._unlit_count -= 1
            self._lit_count[vis_idx] += 1

        for ni in self._adj_numbered[cell_idx]:
            self._numbered_avail[ni] -= 1
            self._numbered_placed[ni] += 1
            placed = self._numbered_placed[ni]
            required = self._numbered_required[ni]
            if placed <= required:
                self._shortfall -= 1
            if placed > required:
                ok = False
            elif placed == required and self._numbered_avail[ni] > 0:
                self._numbered_queue.append(ni)

        if not ok:
            return False

        for peer_idx in self._vis_eligible[cell_idx]:
            if peer_idx == cell_idx:
                continue
            if not self._rule_out(peer_idx):
                return False

        return True

    def _undo(self, trail_mark: int) -> None:
        """Revert all state transitions recorded since ``trail_mark``."""
        while len(self._trail) > trail_mark:
            action, cell_idx = self._trail.pop()
            self._cell_state[cell_idx] = _CellState.UNDECIDED
            if action == _TrailAction.RULED_OUT:
                for vis_idx in self._vis_whites[cell_idx]:
                    self._avail_illum[vis_idx] += 1
                for ni in self._adj_numbered[cell_idx]:
                    self._numbered_avail[ni] += 1
            else:
                self._placement.remove(self._white_cells[cell_idx])
                for vis_idx in self._vis_whites[cell_idx]:
                    self._avail_illum[vis_idx] += 1
                    self._lit_count[vis_idx] -= 1
                    if self._lit_count[vis_idx] == 0:
                        self._unlit_count += 1
                for ni in self._adj_numbered[cell_idx]:
                    self._numbered_avail[ni] += 1
                    self._numbered_placed[ni] -= 1
                    if self._numbered_placed[ni] < self._numbered_required[ni]:
                        self._shortfall += 1

    def _propagate(self) -> bool:
        """Apply logically forced deductions until fixpoint or contradiction.

        Short-circuits immediately once ``_is_solved_state()`` holds so stale
        queue entries cannot trigger a spurious timeout after a valid solution
        has already been discovered.
        """
        while self._numbered_queue or self._illum_queue:
            if self._is_solved_state():
                return True
            self._check_time()
            if self._numbered_queue:
                ni = self._numbered_queue.pop()
                placed = self._numbered_placed[ni]
                avail = self._numbered_avail[ni]
                required = self._numbered_required[ni]
                if placed > required or placed + avail < required:
                    return False
                if placed == required and avail > 0:
                    for wi in self._numbered_adj[ni]:
                        if self._cell_state[wi] == _CellState.UNDECIDED:
                            if not self._rule_out(wi):
                                return False
                elif placed + avail == required and avail > 0:
                    for wi in self._numbered_adj[ni]:
                        if self._cell_state[wi] == _CellState.UNDECIDED:
                            if not self._place_bulb(wi):
                                return False
            else:
                vis_idx = self._illum_queue.pop()
                if self._lit_count[vis_idx] > 0:
                    continue
                if self._avail_illum[vis_idx] == 0:
                    return False
                if self._avail_illum[vis_idx] == 1:
                    sole_candidate: Optional[int] = None
                    for cand in self._vis_eligible[vis_idx]:
                        if self._cell_state[cand] == _CellState.UNDECIDED:
                            sole_candidate = cand
                            break
                    if sole_candidate is None:
                        return False
                    if not self._place_bulb(sole_candidate):
                        return False
        return True

    def _apply_and_propagate(self, cell_idx: int, place_bulb: bool) -> bool:
        """Apply one branching decision and propagate forced consequences."""
        self._numbered_queue.clear()
        self._illum_queue.clear()
        ok = self._place_bulb(cell_idx) if place_bulb else self._rule_out(cell_idx)
        return ok and self._propagate()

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
            for ni, required in enumerate(self._numbered_required):
                needed = required - self._numbered_placed[ni]
                if needed <= 0:
                    continue
                avail = self._numbered_avail[ni]
                key = (avail - needed, avail, -needed, ni)
                if best_num_key is None or key < best_num_key:
                    best_num_key = key
                    best_ni = ni

            if best_ni < 0:
                raise RuntimeError(
                    "Backtracking invariant violation: shortfall > 0 "
                    "with no unsatisfied numbered cell."
                )

            best_cell = -1
            best_cand_key: Optional[tuple[int, int, int]] = None
            for wi in self._numbered_adj[best_ni]:
                if self._cell_state[wi] != _CellState.UNDECIDED:
                    continue
                unsat_adj = sum(
                    1
                    for adj_ni in self._adj_numbered[wi]
                    if self._numbered_placed[adj_ni]
                    < self._numbered_required[adj_ni]
                )
                cand_key = (self._newly_lit_count(wi), unsat_adj, -wi)
                if best_cand_key is None or cand_key > best_cand_key:
                    best_cand_key = cand_key
                    best_cell = wi
            if best_cell < 0:
                raise RuntimeError(
                    "Backtracking invariant violation: unsatisfied numbered "
                    "cell has no undecided adjacent candidate."
                )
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

        if best_unlit < 0:
            raise RuntimeError(
                "Backtracking invariant violation: no unlit white cell found "
                "while selecting a branch cell."
            )

        best_cell = -1
        best_illum_key: Optional[tuple[int, int]] = None
        for cand in self._vis_eligible[best_unlit]:
            if self._cell_state[cand] != _CellState.UNDECIDED:
                continue
            illum_key = (self._newly_lit_count(cand), -cand)
            if best_illum_key is None or illum_key > best_illum_key:
                best_illum_key = illum_key
                best_cell = cand
        if best_cell < 0:
            raise RuntimeError(
                "Backtracking invariant violation: unlit cell has no "
                "undecided candidate illuminator."
            )
        return best_cell

    def _search(self) -> Optional[ErrorBreakdown]:
        """Iterative complete DFS over the remaining undecided cells.

        Uses an explicit stack instead of Python recursion so large boards
        cannot trigger ``RecursionError``, while preserving the exact node
        order, backtrack counts, and undo semantics of recursive DFS.
        """
        if self._is_solved_state():
            breakdown = self._evaluate_counted(self._placement)
            if breakdown.total_error == 0:
                return breakdown
            return None

        # Stack frames: [branch_cell, stage, trail_mark]
        #   stage 0 -> try place_bulb=True
        #   stage 1 -> undo True branch (+1 backtrack), then try place_bulb=False
        #   stage 2 -> undo False branch (+1 backtrack), then pop frame
        stack: list[list[int]] = [[self._select_branch_cell(), 0, -1]]

        while stack:
            frame = stack[-1]
            branch_cell = frame[0]
            stage = frame[1]

            if stage > 0:
                self._undo(frame[2])
                self.backtracks += 1
                if stage == 2:
                    stack.pop()
                    continue

            place_bulb = stage == 0
            frame[1] = stage + 1

            self._consume_node()
            mark = len(self._trail)
            frame[2] = mark
            if self._apply_and_propagate(branch_cell, place_bulb):
                self._record_best()
                if self._is_solved_state():
                    breakdown = self._evaluate_counted(self._placement)
                    if breakdown.total_error == 0:
                        return breakdown
                else:
                    stack.append([self._select_branch_cell(), 0, -1])

        return None

    def run(self) -> SolverResult:
        """Execute complete backtracking search and return a SolverResult."""
        if self._is_solved_state():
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

            self._numbered_queue.clear()
            self._illum_queue.clear()
            feasible = True

            for ni, required in enumerate(self._numbered_required):
                avail = self._numbered_avail[ni]
                if avail < required:
                    feasible = False
                    break
                if avail == required and avail > 0:
                    self._numbered_queue.append(ni)

            if feasible:
                for wi, avail in enumerate(self._avail_illum):
                    if avail == 0:
                        feasible = False
                        break
                    if avail == 1:
                        self._illum_queue.append(wi)

            if feasible and self._propagate():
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
        status_prefixes = {
            PROVEN_UNSOLVABLE: "Proven unsolvable",
            TIMEOUT: f"Time limit ({self._config.time_limit}s) reached",
            NOT_FOUND: f"Node limit ({self._max_nodes}) reached",
        }
        message = (
            f"{status_prefixes[status]} after {self.nodes} nodes and "
            f"{self.backtracks} backtracks "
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
