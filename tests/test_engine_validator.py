"""
test_engine_validator.py
========================
Purpose: Tests for puzzle_engine.py and validator.py.
Owner: Fetyan
Imports / dependencies: pytest, puzzle_engine, validator.

Test areas:
    - Parser: valid files, malformed files (PuzzleFormatError)
    - Known solutions (e.g. puzzles/7x7/sample_easy.txt) evaluate to zero error
    - visible_cells includes the queried cell itself
    - illuminated_cells matches evaluate's unlit list
    - genes_to_placement / placement_to_genes round-trip
    - Engine says zero error  <=>  validator says valid, on hand-made and random placements
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pytest

# Ensure project root is importable regardless of how pytest is invoked.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from puzzle_engine import (
    ErrorBreakdown,
    Puzzle,
    PuzzleFormatError,
    evaluate,
    genes_to_placement,
    illuminated_cells,
    load_puzzle,
    parse_puzzle,
    placement_to_genes,
    visible_cells,
)
from validator import ValidationReport, validate_solution


# ===================================================================
# Fixtures & helpers
# ===================================================================

SAMPLE_EASY_PATH = _PROJECT_ROOT / "puzzles" / "7x7" / "sample_easy.txt"

SAMPLE_EASY_TEXT = """\
name: sample_easy
difficulty: easy
expected: solvable

...1...
.#...0.
.......
1..#..1
.......
.0...#.
...1...
"""

SAMPLE_EASY_SOLUTION: set[tuple[int, int]] = {
    (0, 0), (0, 6), (1, 3), (2, 2), (3, 1), (3, 5),
    (4, 4), (5, 3), (6, 0), (6, 6),
}


@pytest.fixture
def sample_puzzle() -> Puzzle:
    return parse_puzzle(SAMPLE_EASY_TEXT)


@pytest.fixture
def tiny_3x3() -> Puzzle:
    """A minimal 3x3 grid:
        . . .
        . # .
        . . .
    """
    return parse_puzzle("...\n.#.\n...")


@pytest.fixture
def all_white_3x3() -> Puzzle:
    """3x3 grid with no black cells at all."""
    return parse_puzzle("...\n...\n...")


# ===================================================================
# SECTION 1: Parser tests
# ===================================================================

class TestParseValid:
    """Test parsing valid puzzle strings."""

    def test_sample_easy_from_text(self, sample_puzzle: Puzzle) -> None:
        assert sample_puzzle.rows == 7
        assert sample_puzzle.cols == 7
        assert sample_puzzle.name == "sample_easy"
        assert sample_puzzle.difficulty == "easy"
        assert sample_puzzle.expected == "solvable"
        assert len(sample_puzzle.raw_grid) == 7

    def test_sample_easy_from_file(self) -> None:
        p = load_puzzle(SAMPLE_EASY_PATH)
        assert p.rows == 7
        assert p.cols == 7
        assert p.name == "sample_easy"

    def test_no_header(self) -> None:
        p = parse_puzzle("...\n.#.\n...")
        assert p.rows == 3
        assert p.cols == 3
        assert p.name == "unknown"
        assert p.difficulty == "unknown"
        assert p.expected == "unknown"

    def test_partial_header(self) -> None:
        p = parse_puzzle("name: foo\n\n...\n...")
        assert p.name == "foo"
        assert p.difficulty == "unknown"

    def test_rectangular_grid(self) -> None:
        p = parse_puzzle("....\n....\n....")  # 3 rows x 4 cols
        assert p.rows == 3
        assert p.cols == 4

    def test_spaces_in_grid_rows(self) -> None:
        """Accidental spaces in grid rows are stripped."""
        p = parse_puzzle(". . .\n. # .\n. . .")
        assert p.rows == 3
        assert p.cols == 3
        assert p.raw_grid[1] == ".#."

    def test_trailing_blank_lines(self) -> None:
        p = parse_puzzle("...\n.#.\n...\n\n\n")
        assert p.rows == 3

    def test_all_cell_types(self) -> None:
        p = parse_puzzle(".#0\n123\n4..")
        assert p.rows == 3
        assert p.cols == 3

    def test_load_puzzle_fallback_name(self, tmp_path: Path) -> None:
        """When no name header, load_puzzle uses the file stem."""
        f = tmp_path / "my_puzzle.txt"
        f.write_text("...\n.#.\n...\n")
        p = load_puzzle(f)
        assert p.name == "my_puzzle"

    def test_1x1_white(self) -> None:
        p = parse_puzzle(".")
        assert p.rows == 1
        assert p.cols == 1
        assert len(p.white_cells) == 1

    def test_1x1_black(self) -> None:
        p = parse_puzzle("#")
        assert p.rows == 1
        assert p.cols == 1
        assert len(p.white_cells) == 0


class TestParseInvalid:
    """Test that malformed inputs raise PuzzleFormatError."""

    def test_empty_string(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("")

    def test_only_header(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("name: test\ndifficulty: easy\n")

    def test_ragged_rows(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("...\n..\n...")

    def test_invalid_character(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("..X\n...\n...")

    def test_digit_out_of_range(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("..5\n...\n...")

    def test_blank_lines_only(self) -> None:
        with pytest.raises(PuzzleFormatError):
            parse_puzzle("\n\n\n")


# ===================================================================
# SECTION 2: Puzzle precomputation tests
# ===================================================================

class TestPuzzlePrecomputation:

    def test_white_cells_count(self, sample_puzzle: Puzzle) -> None:
        """7x7 grid with 9 non-white cells → 40 white cells."""
        assert len(sample_puzzle.white_cells) == 40

    def test_numbered_cells(self, sample_puzzle: Puzzle) -> None:
        nums = {(nc.row, nc.col): nc.number for nc in sample_puzzle.numbered_cells}
        assert nums == {
            (0, 3): 1, (1, 5): 0, (3, 0): 1, (3, 6): 1,
            (5, 1): 0, (6, 3): 1,
        }

    def test_forbidden_cells(self, sample_puzzle: Puzzle) -> None:
        """White neighbours of 0-cells are forbidden."""
        # 0-cell at (1,5): white neighbours (0,5),(2,5),(1,4),(1,6)
        # 0-cell at (5,1): white neighbours (4,1),(6,1),(5,0),(5,2)
        expected_forbidden = {
            (0, 5), (2, 5), (1, 4), (1, 6),
            (4, 1), (6, 1), (5, 0), (5, 2),
        }
        assert sample_puzzle.forbidden_cells == expected_forbidden

    def test_eligible_excludes_forbidden(self, sample_puzzle: Puzzle) -> None:
        eligible_set = set(sample_puzzle.eligible_cells)
        assert eligible_set & sample_puzzle.forbidden_cells == set()
        assert len(sample_puzzle.eligible_cells) == len(sample_puzzle.white_cells) - len(sample_puzzle.forbidden_cells)

    def test_eligible_cells_ordered(self, sample_puzzle: Puzzle) -> None:
        """eligible_cells must be in row-major order."""
        for i in range(len(sample_puzzle.eligible_cells) - 1):
            assert sample_puzzle.eligible_cells[i] < sample_puzzle.eligible_cells[i + 1]

    def test_segments_cover_all_white_cells(self, sample_puzzle: Puzzle) -> None:
        h_cells = set()
        for seg in sample_puzzle.h_segments:
            h_cells.update(seg)
        v_cells = set()
        for seg in sample_puzzle.v_segments:
            v_cells.update(seg)
        white_set = set(sample_puzzle.white_cells)
        assert h_cells == white_set
        assert v_cells == white_set

    def test_segment_lookup_exists(self, sample_puzzle: Puzzle) -> None:
        """Every white cell has an h-segment and v-segment entry."""
        for cell in sample_puzzle.white_cells:
            assert cell in sample_puzzle._h_seg_index
            assert cell in sample_puzzle._v_seg_index

    def test_immutability(self, sample_puzzle: Puzzle) -> None:
        """Puzzle is frozen — cannot assign attributes."""
        with pytest.raises(AttributeError):
            sample_puzzle.rows = 99  # type: ignore[misc]


# ===================================================================
# SECTION 3: visible_cells tests
# ===================================================================

class TestVisibleCells:

    def test_includes_self(self, sample_puzzle: Puzzle) -> None:
        cell = (0, 0)
        vis = visible_cells(sample_puzzle, cell)
        assert cell in vis

    def test_stops_at_black_cell(self, sample_puzzle: Puzzle) -> None:
        """(0,0) cannot see past #(1,1) — but they're in different rows/cols,
        so check a cell blocked by a wall in its row or column."""
        # Cell (1,0) has # at (1,1) blocking rightward in row 1.
        vis = visible_cells(sample_puzzle, (1, 0))
        assert (1, 2) not in vis  # blocked by #(1,1)
        assert (1, 0) in vis

    def test_stops_at_numbered_cell(self, sample_puzzle: Puzzle) -> None:
        """Numbered black cells also block light."""
        # Cell (0,0): right goes to (0,1), (0,2), blocked by numbered 1 at (0,3).
        vis = visible_cells(sample_puzzle, (0, 0))
        assert (0, 1) in vis
        assert (0, 2) in vis
        assert (0, 4) not in vis  # (0,3) is numbered, blocks

    def test_corner_cell(self, tiny_3x3: Puzzle) -> None:
        vis = visible_cells(tiny_3x3, (0, 0))
        assert (0, 0) in vis
        assert (0, 1) in vis
        assert (1, 0) in vis
        # (0,2) blocked by nothing in row but # at (1,1) is in a different row.
        assert (0, 2) in vis  # row 0 is all white in 3x3 with center black

    def test_center_blocked_all_dirs(self) -> None:
        """In a + shape of blacks around center, center sees only itself."""
        grid = "#.#\n...\n#.#"
        p = parse_puzzle(grid)
        # (1,1) is the center white cell
        vis = visible_cells(p, (1, 1))
        assert (1, 1) in vis
        # It can see (1,0) and (1,2) horizontally, (0,1) and (2,1) vertically
        assert (0, 1) in vis
        assert (2, 1) in vis
        assert (1, 0) in vis
        assert (1, 2) in vis

    def test_non_white_cell_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError):
            visible_cells(sample_puzzle, (1, 1))  # #

    def test_out_of_bounds_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError):
            visible_cells(sample_puzzle, (99, 99))


# ===================================================================
# SECTION 4: illuminated_cells tests
# ===================================================================

class TestIlluminatedCells:

    def test_empty_placement(self, sample_puzzle: Puzzle) -> None:
        lit = illuminated_cells(sample_puzzle, set())
        assert lit == set()

    def test_single_bulb(self, sample_puzzle: Puzzle) -> None:
        bulb = (0, 0)
        lit = illuminated_cells(sample_puzzle, {bulb})
        expected = visible_cells(sample_puzzle, bulb)
        assert lit == expected

    def test_full_solution_lights_all(self, sample_puzzle: Puzzle) -> None:
        lit = illuminated_cells(sample_puzzle, SAMPLE_EASY_SOLUTION)
        white_set = set(sample_puzzle.white_cells)
        assert lit == white_set

    def test_consistency_with_evaluate(self, sample_puzzle: Puzzle) -> None:
        """white_cells - illuminated_cells == evaluate's unlit_cells."""
        placement = {(0, 0), (2, 2)}
        lit = illuminated_cells(sample_puzzle, placement)
        e = evaluate(sample_puzzle, placement)
        white_set = set(sample_puzzle.white_cells)
        assert white_set - lit == set(e.unlit_cells)


# ===================================================================
# SECTION 5: evaluate tests
# ===================================================================

class TestEvaluate:

    def test_known_solution_zero_error(self, sample_puzzle: Puzzle) -> None:
        e = evaluate(sample_puzzle, SAMPLE_EASY_SOLUTION)
        assert e.unlit == 0
        assert e.conflicts == 0
        assert e.deviation == 0
        assert e.total_error == 0

    def test_empty_placement(self, sample_puzzle: Puzzle) -> None:
        e = evaluate(sample_puzzle, set())
        assert e.unlit == len(sample_puzzle.white_cells)
        # No conflicts with zero bulbs.
        assert e.conflicts == 0
        # Deviation: numbered cells with number > 0 contribute their number.
        expected_dev = sum(nc.number for nc in sample_puzzle.numbered_cells)
        assert e.deviation == expected_dev

    def test_out_of_bounds_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="out of bounds"):
            evaluate(sample_puzzle, {(99, 99)})

    def test_bulb_on_black_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="not a white cell"):
            evaluate(sample_puzzle, {(1, 1)})  # #

    def test_bulb_on_numbered_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="not a white cell"):
            evaluate(sample_puzzle, {(0, 3)})  # numbered 1

    def test_two_bulbs_one_segment_one_conflict(self) -> None:
        """Two bulbs in the same segment = exactly 1 conflict."""
        p = parse_puzzle("...")
        e = evaluate(p, {(0, 0), (0, 2)})
        assert e.conflicts == 1

    def test_three_bulbs_one_segment_three_conflicts(self) -> None:
        """Three bulbs in the same segment = C(3,2) = 3 conflicts."""
        p = parse_puzzle("...")
        e = evaluate(p, {(0, 0), (0, 1), (0, 2)})
        assert e.conflicts == 3

    def test_bulbs_separated_by_black_no_conflict(self) -> None:
        """Bulbs on opposite sides of a black cell = 0 conflicts."""
        p = parse_puzzle(".#.")
        e = evaluate(p, {(0, 0), (0, 2)})
        assert e.conflicts == 0

    def test_zero_cell_violation(self) -> None:
        """A 0-cell with adjacent bulbs violates."""
        p = parse_puzzle(".0.")
        e = evaluate(p, {(0, 0)})
        # 0-cell at (0,1) has 1 adjacent bulb, requires 0 → deviation=1.
        assert e.deviation == 1

    def test_four_cell_satisfied(self) -> None:
        """A 4-cell surrounded by 4 bulbs."""
        grid = ".#.\n.4.\n.#."
        p = parse_puzzle(grid)
        # 4-cell at (1,1). Adjacent whites: (0,1) blocked by #... wait
        # Let me construct properly:
        grid = "...\n.4.\n..."
        p = parse_puzzle(grid)
        # 4-cell at (1,1). Adjacent whites: (0,1),(2,1),(1,0),(1,2)
        placement = {(0, 1), (2, 1), (1, 0), (1, 2)}
        e = evaluate(p, placement)
        assert e.deviation == 0

    def test_four_cell_undersupplied(self) -> None:
        grid = "...\n.4.\n..."
        p = parse_puzzle(grid)
        # Only 2 bulbs adjacent to the 4-cell
        placement = {(0, 1), (2, 1)}
        e = evaluate(p, placement)
        assert e.deviation == 2  # |2 - 4| = 2

    def test_four_cell_oversupplied_impossible(self) -> None:
        """A 4-cell can have at most 4 adj whites, so oversupply isn't
        possible with valid input. Test a 2-cell oversupplied instead."""
        grid = "...\n.2.\n..."
        p = parse_puzzle(grid)
        placement = {(0, 1), (2, 1), (1, 0), (1, 2)}  # 4 adj bulbs, requires 2
        e = evaluate(p, placement)
        assert e.deviation == 2  # |4 - 2| = 2

    def test_unlit_cells_detail(self) -> None:
        p = parse_puzzle("...\n...\n...")
        # Place a single bulb at (1,1) — center — lights the + shape.
        e = evaluate(p, {(1, 1)})
        # Unlit are the four corners: (0,0),(0,2),(2,0),(2,2)
        assert set(e.unlit_cells) == {(0, 0), (0, 2), (2, 0), (2, 2)}
        assert e.unlit == 4


# ===================================================================
# SECTION 6: genes_to_placement / placement_to_genes
# ===================================================================

class TestGeneConversion:

    def test_round_trip(self, sample_puzzle: Puzzle) -> None:
        genes = placement_to_genes(sample_puzzle, SAMPLE_EASY_SOLUTION)
        reconstructed = genes_to_placement(sample_puzzle, genes)
        # Solution only uses eligible cells, so round-trip should be exact.
        assert reconstructed == SAMPLE_EASY_SOLUTION

    def test_all_zeros(self, sample_puzzle: Puzzle) -> None:
        genes = [0] * len(sample_puzzle.eligible_cells)
        assert genes_to_placement(sample_puzzle, genes) == set()

    def test_all_ones(self, sample_puzzle: Puzzle) -> None:
        genes = [1] * len(sample_puzzle.eligible_cells)
        result = genes_to_placement(sample_puzzle, genes)
        assert result == set(sample_puzzle.eligible_cells)

    def test_wrong_length_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="length"):
            genes_to_placement(sample_puzzle, [0, 1])

    def test_forbidden_cells_excluded(self, sample_puzzle: Puzzle) -> None:
        """Forbidden cells are not in eligible_cells, so they can't appear
        in a gene-based placement."""
        all_genes = [1] * len(sample_puzzle.eligible_cells)
        placement = genes_to_placement(sample_puzzle, all_genes)
        assert not (placement & sample_puzzle.forbidden_cells)

    def test_placement_on_forbidden_maps_to_zero(self, sample_puzzle: Puzzle) -> None:
        """Bulbs on forbidden cells map to 0 in genes (they're not eligible)."""
        # Pick a forbidden cell
        forbidden = next(iter(sample_puzzle.forbidden_cells))
        genes = placement_to_genes(sample_puzzle, {forbidden})
        assert all(g == 0 for g in genes)

    def test_gene_tuple_accepted(self, sample_puzzle: Puzzle) -> None:
        """genes_to_placement should accept tuple as well as list."""
        genes = tuple([0] * len(sample_puzzle.eligible_cells))
        result = genes_to_placement(sample_puzzle, genes)
        assert result == set()


# ===================================================================
# SECTION 7: validator tests
# ===================================================================

class TestValidator:

    def test_known_solution_valid(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, SAMPLE_EASY_SOLUTION)
        assert report.valid is True
        assert len(report.violations) == 0

    def test_empty_placement_invalid(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, set())
        assert report.valid is False
        # Should have unlit violations (and numbered-cell violations).
        types = {v.type for v in report.violations}
        assert "unlit_cell" in types

    def test_bulb_out_of_bounds(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(99, 99)})
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "bulb_out_of_bounds" in types

    def test_bulb_on_black_cell(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(1, 1)})
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "bulb_on_non_white" in types

    def test_bulb_on_numbered_cell(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(0, 3)})
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "bulb_on_non_white" in types

    def test_conflict_detected(self) -> None:
        """Two bulbs seeing each other."""
        p = parse_puzzle("...")
        report = validate_solution(p, {(0, 0), (0, 2)})
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "bulb_conflict" in types

    def test_numbered_cell_wrong(self) -> None:
        p = parse_puzzle(".0.")
        # Bulb next to 0-cell
        report = validate_solution(p, {(0, 0)})
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "numbered_cell_wrong" in types

    def test_negative_coordinates(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(-1, -1)})
        assert report.valid is False


# ===================================================================
# SECTION 8: Engine vs Validator Agreement
# ===================================================================

class TestEngineValidatorAgreement:
    """For every placement, (evaluate.total_error == 0) == validator.valid."""

    def _assert_agreement(self, puzzle: Puzzle, placement: set[tuple[int, int]]) -> None:
        e = evaluate(puzzle, placement)
        v = validate_solution(puzzle, placement)
        assert (e.total_error == 0) == v.valid, (
            f"Disagreement: evaluate.total_error={e.total_error}, "
            f"validator.valid={v.valid}, placement={placement}"
        )

    def test_known_solution(self, sample_puzzle: Puzzle) -> None:
        self._assert_agreement(sample_puzzle, SAMPLE_EASY_SOLUTION)

    def test_empty(self, sample_puzzle: Puzzle) -> None:
        self._assert_agreement(sample_puzzle, set())

    def test_single_bulb(self, sample_puzzle: Puzzle) -> None:
        self._assert_agreement(sample_puzzle, {(0, 0)})

    def test_two_conflicting_bulbs(self) -> None:
        p = parse_puzzle("...")
        self._assert_agreement(p, {(0, 0), (0, 2)})

    def test_valid_tiny(self) -> None:
        """A simple 1x1 puzzle: one white cell, one bulb."""
        p = parse_puzzle(".")
        self._assert_agreement(p, {(0, 0)})

    def test_valid_1x3(self) -> None:
        p = parse_puzzle("...")
        # Place one bulb — lights the whole row, no conflicts.
        self._assert_agreement(p, {(0, 1)})

    def test_random_placements_3x3(self) -> None:
        """Generate multiple random placements on a 3x3 grid."""
        p = parse_puzzle("...\n.#.\n...")
        whites = list(p.white_cells)
        rng = random.Random(42)
        for _ in range(50):
            k = rng.randint(0, len(whites))
            placement = set(rng.sample(whites, k))
            self._assert_agreement(p, placement)

    def test_random_placements_5x5(self) -> None:
        grid = ".....\n.1.0.\n.....\n.0.2.\n....."
        p = parse_puzzle(grid)
        whites = list(p.white_cells)
        rng = random.Random(123)
        for _ in range(50):
            k = rng.randint(0, len(whites))
            placement = set(rng.sample(whites, k))
            self._assert_agreement(p, placement)

    def test_random_placements_sample_easy(self, sample_puzzle: Puzzle) -> None:
        whites = list(sample_puzzle.white_cells)
        rng = random.Random(999)
        for _ in range(50):
            k = rng.randint(0, min(15, len(whites)))
            placement = set(rng.sample(whites, k))
            self._assert_agreement(sample_puzzle, placement)

    def test_gene_based_placements(self, sample_puzzle: Puzzle) -> None:
        """Generate random gene vectors and test agreement."""
        rng = random.Random(777)
        n = len(sample_puzzle.eligible_cells)
        for _ in range(30):
            genes = [rng.randint(0, 1) for _ in range(n)]
            placement = genes_to_placement(sample_puzzle, genes)
            self._assert_agreement(sample_puzzle, placement)

    def test_all_eligible_placement(self, sample_puzzle: Puzzle) -> None:
        """Place bulbs on all eligible cells — many conflicts."""
        placement = set(sample_puzzle.eligible_cells)
        self._assert_agreement(sample_puzzle, placement)

    def test_various_grid_shapes(self) -> None:
        """Test rectangular grids of various sizes."""
        grids = [
            "....\n....",              # 2x4
            "..\n..\n..\n..",          # 4x2
            "..1.\n....\n.0..",        # 3x4 with numbers
            "#.#\n...\n#.#",           # 3x3 checkerboard-ish
        ]
        rng = random.Random(555)
        for grid_text in grids:
            p = parse_puzzle(grid_text)
            whites = list(p.white_cells)
            for _ in range(20):
                k = rng.randint(0, len(whites))
                placement = set(rng.sample(whites, k))
                self._assert_agreement(p, placement)


# ===================================================================
# SECTION 9: illuminated_cells + evaluate consistency
# ===================================================================

class TestIlluminatedEvaluateConsistency:
    """white_cells - illuminated_cells(puzzle, placement) == set(evaluate(...).unlit_cells)"""

    def _check(self, puzzle: Puzzle, placement: set[tuple[int, int]]) -> None:
        lit = illuminated_cells(puzzle, placement)
        e = evaluate(puzzle, placement)
        white_set = set(puzzle.white_cells)
        assert white_set - lit == set(e.unlit_cells)

    def test_full_solution(self, sample_puzzle: Puzzle) -> None:
        self._check(sample_puzzle, SAMPLE_EASY_SOLUTION)

    def test_empty(self, sample_puzzle: Puzzle) -> None:
        self._check(sample_puzzle, set())

    def test_partial(self, sample_puzzle: Puzzle) -> None:
        self._check(sample_puzzle, {(0, 0), (3, 5)})

    def test_random(self, sample_puzzle: Puzzle) -> None:
        rng = random.Random(321)
        whites = list(sample_puzzle.white_cells)
        for _ in range(30):
            k = rng.randint(0, len(whites))
            placement = set(rng.sample(whites, k))
            self._check(sample_puzzle, placement)


# ===================================================================
# SECTION 10: Validator regression tests (review fixes)
# ===================================================================

class TestValidatorRegressions:
    """Tests added after code review fixes."""

    def test_three_bulbs_one_segment_three_conflict_violations(self) -> None:
        """3 bulbs in one segment must report all C(3,2) = 3 unique
        bulb_conflict violations, matching evaluate's conflict count."""
        p = parse_puzzle(".....")
        placement = {(0, 0), (0, 2), (0, 4)}
        report = validate_solution(p, placement)
        conflict_violations = [v for v in report.violations
                               if v.type == "bulb_conflict"]
        assert len(conflict_violations) == 3

        # Verify the pairs are the expected ones (order-independent).
        pairs = {frozenset(v.cells) for v in conflict_violations}
        expected_pairs = {
            frozenset({(0, 0), (0, 2)}),
            frozenset({(0, 0), (0, 4)}),
            frozenset({(0, 2), (0, 4)}),
        }
        assert pairs == expected_pairs

        # Cross-check: evaluate reports the same conflict count.
        e = evaluate(p, placement)
        assert e.conflicts == 3

    def test_bulb_on_black_does_not_count_for_numbered_cell(self) -> None:
        """A bulb placed on a black cell (invalid) must NOT be counted
        toward an adjacent numbered cell's constraint."""
        # Grid: .1#
        # Numbered 1-cell at (0,1). Black cell at (0,2).
        # Place a bulb on the black cell (0,2) — it's invalid.
        # The numbered cell should still report wrong (0 adj bulbs, needs 1).
        p = parse_puzzle(".1#")
        placement = {(0, 2)}  # bulb on black cell
        report = validate_solution(p, placement)
        assert report.valid is False

        types = [v.type for v in report.violations]
        assert "bulb_on_non_white" in types
        assert "numbered_cell_wrong" in types

        # The numbered cell violation must be present because the invalid
        # bulb on (0,2) should NOT satisfy the 1-cell's requirement.
        numbered_violations = [v for v in report.violations
                               if v.type == "numbered_cell_wrong"]
        assert any((0, 1) in v.cells for v in numbered_violations)
