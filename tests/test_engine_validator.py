"""
test_engine_validator.py
========================
Purpose: Tests for puzzle_engine.py and validator.py.
Owner: Fetyan
Imports / dependencies: pytest, puzzle_engine, validator.

Test areas:
    - Parser: valid files, edge cases (tabs, CRLF, empty headers), malformed files (PuzzleFormatError)
    - Known solutions (e.g. puzzles/7x7/sample_easy.txt) evaluate to zero error
    - visible_cells includes the queried cell itself
    - illuminated_cells matches evaluate's unlit list
    - genes_to_placement / placement_to_genes round-trip and validation
    - Deterministic outputs in evaluate() and validate_solution()
    - Validator independence (reads only raw_grid, rows, cols)
    - Engine says zero error  <=>  validator says valid, on hand-made and random placements
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Ensure project root is importable regardless of how pytest is invoked.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import validator as validator_module
from puzzle_engine import (
    ErrorBreakdown,
    NumberedCell,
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
from validator import ValidationReport, Violation, validate_solution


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

    def test_missing_blank_line_after_header(self) -> None:
        p = parse_puzzle("name: compact\ndifficulty: easy\n...\n.#.\n...")
        assert p.name == "compact"
        assert p.difficulty == "easy"
        assert p.rows == 3
        assert p.cols == 3

    def test_empty_header_values_fallback(self) -> None:
        p = parse_puzzle("name:\ndifficulty:   \nexpected:\n\n...\n.#.\n...")
        assert p.name == "unknown"
        assert p.difficulty == "unknown"
        assert p.expected == "unknown"

    def test_load_puzzle_empty_name_falls_back_to_stem(self, tmp_path: Path) -> None:
        f = tmp_path / "stem_puzzle.txt"
        f.write_text("name:\n\n...\n.#.\n...\n", encoding="utf-8")
        p = load_puzzle(f)
        assert p.name == "stem_puzzle"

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

    def test_tabs_in_grid_rows(self) -> None:
        """Accidental tabs in grid rows are stripped consistently with spaces."""
        p = parse_puzzle(".\t.\t.\n.\t#\t.\n.\t.\t.")
        assert p.rows == 3
        assert p.cols == 3
        assert p.raw_grid[1] == ".#."

    def test_windows_crlf_line_endings(self) -> None:
        text = "name: win\r\ndifficulty: easy\r\nexpected: solvable\r\n\r\n...\r\n.#.\r\n...\r\n"
        p = parse_puzzle(text)
        assert p.name == "win"
        assert p.rows == 3
        assert p.cols == 3
        assert p.raw_grid == ("...", ".#.", "...")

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
        f.write_text("...\n.#.\n...\n", encoding="utf-8")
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

    def test_unknown_header_key(self) -> None:
        with pytest.raises(PuzzleFormatError, match="Unknown header key"):
            parse_puzzle("name: test\nauthor: Alice\n\n...\n.#.\n...")

    def test_blank_line_inside_grid(self) -> None:
        with pytest.raises(PuzzleFormatError, match="Blank line"):
            parse_puzzle("...\n\n.#.\n...")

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
        """7x7 grid with 9 non-white cells -> 40 white cells."""
        assert len(sample_puzzle.white_cells) == 40

    def test_numbered_cells(self, sample_puzzle: Puzzle) -> None:
        assert all(isinstance(nc, NumberedCell) for nc in sample_puzzle.numbered_cells)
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

    def test_immutability(self, sample_puzzle: Puzzle) -> None:
        """Puzzle is frozen -- cannot assign attributes."""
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
        assert vis == {(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)}

    def test_center_blocked_all_dirs(self) -> None:
        """In a + shape of blacks around center, center sees only itself."""
        grid = ".#.\n#.#\n.#."
        p = parse_puzzle(grid)
        vis = visible_cells(p, (1, 1))
        assert vis == {(1, 1)}

    def test_center_open_cross(self) -> None:
        """In an X shape of blacks, center sees all four orthogonal neighbours."""
        grid = "#.#\n...\n#.#"
        p = parse_puzzle(grid)
        vis = visible_cells(p, (1, 1))
        assert vis == {(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)}

    def test_non_white_cell_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="not a white cell"):
            visible_cells(sample_puzzle, (1, 1))  # #

    def test_out_of_bounds_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="out of bounds"):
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

    def test_out_of_bounds_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="out of bounds"):
            illuminated_cells(sample_puzzle, {(99, 99)})

    def test_non_white_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="not a white cell"):
            illuminated_cells(sample_puzzle, {(1, 1)})


# ===================================================================
# SECTION 5: evaluate tests
# ===================================================================

class TestEvaluate:

    def test_known_solution_zero_error(self, sample_puzzle: Puzzle) -> None:
        e = evaluate(sample_puzzle, SAMPLE_EASY_SOLUTION)
        assert isinstance(e, ErrorBreakdown)
        assert e.unlit == 0
        assert e.conflicts == 0
        assert e.deviation == 0
        assert e.total_error == 0

    def test_empty_placement(self, sample_puzzle: Puzzle) -> None:
        e = evaluate(sample_puzzle, set())
        assert e.unlit == len(sample_puzzle.white_cells)
        assert e.conflicts == 0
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
        assert e.conflict_pairs == (((0, 0), (0, 2)),)

    def test_three_bulbs_one_segment_three_conflicts(self) -> None:
        """Three bulbs in the same segment = C(3,2) = 3 conflicts."""
        p = parse_puzzle("...")
        e = evaluate(p, {(0, 2), (0, 0), (0, 1)})
        assert e.conflicts == 3
        assert e.conflict_pairs == (
            ((0, 0), (0, 1)),
            ((0, 0), (0, 2)),
            ((0, 1), (0, 2)),
        )

    def test_conflict_pairs_deterministic_across_h_and_v(self) -> None:
        """conflict_pairs must be sorted with a < b for every pair."""
        p = parse_puzzle("...\n...\n...")
        placement = {(2, 0), (0, 2), (0, 0), (1, 0)}
        e = evaluate(p, placement)
        assert e.conflict_pairs == (
            ((0, 0), (0, 2)),
            ((0, 0), (1, 0)),
            ((0, 0), (2, 0)),
            ((1, 0), (2, 0)),
        )
        assert e.conflicts == 4

    def test_bulbs_separated_by_black_no_conflict(self) -> None:
        """Bulbs on opposite sides of a black cell = 0 conflicts."""
        p = parse_puzzle(".#.")
        e = evaluate(p, {(0, 0), (0, 2)})
        assert e.conflicts == 0

    def test_zero_cell_violation(self) -> None:
        """A 0-cell with adjacent bulbs violates."""
        p = parse_puzzle(".0.")
        e = evaluate(p, {(0, 0)})
        assert e.deviation == 1
        assert e.violated_numbered == ((0, 1, 0, 1),)

    def test_four_cell_satisfied(self) -> None:
        """A 4-cell surrounded by 4 bulbs has zero deviation."""
        p = parse_puzzle("...\n.4.\n...")
        placement = {(0, 1), (2, 1), (1, 0), (1, 2)}
        e = evaluate(p, placement)
        assert e.deviation == 0

    def test_four_cell_undersupplied(self) -> None:
        p = parse_puzzle("...\n.4.\n...")
        placement = {(0, 1), (2, 1)}
        e = evaluate(p, placement)
        assert e.deviation == 2  # |2 - 4| = 2

    def test_two_cell_oversupplied(self) -> None:
        p = parse_puzzle("...\n.2.\n...")
        placement = {(0, 1), (2, 1), (1, 0), (1, 2)}  # 4 adj bulbs, requires 2
        e = evaluate(p, placement)
        assert e.deviation == 2  # |4 - 2| = 2

    def test_unlit_cells_detail(self) -> None:
        p = parse_puzzle("...\n...\n...")
        e = evaluate(p, {(1, 1)})
        assert e.unlit_cells == ((0, 0), (0, 2), (2, 0), (2, 2))
        assert e.unlit == 4


# ===================================================================
# SECTION 6: genes_to_placement / placement_to_genes
# ===================================================================

class TestGeneConversion:

    def test_round_trip(self, sample_puzzle: Puzzle) -> None:
        genes = placement_to_genes(sample_puzzle, SAMPLE_EASY_SOLUTION)
        reconstructed = genes_to_placement(sample_puzzle, genes)
        assert reconstructed == SAMPLE_EASY_SOLUTION

    def test_all_zeros(self, sample_puzzle: Puzzle) -> None:
        genes = [0] * len(sample_puzzle.eligible_cells)
        assert genes_to_placement(sample_puzzle, genes) == set()

    def test_all_ones(self, sample_puzzle: Puzzle) -> None:
        genes = [1] * len(sample_puzzle.eligible_cells)
        result = genes_to_placement(sample_puzzle, genes)
        assert result == set(sample_puzzle.eligible_cells)

    def test_empty_eligible_cells(self) -> None:
        p = parse_puzzle("#")
        assert genes_to_placement(p, []) == set()
        assert placement_to_genes(p, set()) == []

    def test_wrong_length_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="length"):
            genes_to_placement(sample_puzzle, [0, 1])

    @pytest.mark.parametrize("bad_value", [2, -1, True, False, 0.5, "1", None])
    def test_non_binary_gene_raises(self, bad_value: object) -> None:
        p = parse_puzzle("...")
        with pytest.raises(ValueError, match="Invalid gene value"):
            genes_to_placement(p, [0, bad_value, 0])  # type: ignore[list-item]

    def test_forbidden_cells_excluded(self, sample_puzzle: Puzzle) -> None:
        """Forbidden cells are not in eligible_cells, so they can't appear
        in a gene-based placement."""
        all_genes = [1] * len(sample_puzzle.eligible_cells)
        placement = genes_to_placement(sample_puzzle, all_genes)
        assert not (placement & sample_puzzle.forbidden_cells)

    def test_placement_on_forbidden_maps_to_zero(self, sample_puzzle: Puzzle) -> None:
        """Bulbs on forbidden white cells map to 0 in genes."""
        forbidden = next(iter(sample_puzzle.forbidden_cells))
        genes = placement_to_genes(sample_puzzle, {forbidden})
        assert all(g == 0 for g in genes)

    def test_placement_to_genes_out_of_bounds_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="out of bounds"):
            placement_to_genes(sample_puzzle, {(99, 99)})

    def test_placement_to_genes_non_white_raises(self, sample_puzzle: Puzzle) -> None:
        with pytest.raises(ValueError, match="not a white cell"):
            placement_to_genes(sample_puzzle, {(1, 1)})

    def test_gene_tuple_accepted(self, sample_puzzle: Puzzle) -> None:
        """genes_to_placement accepts tuple as well as list."""
        genes = tuple([0] * len(sample_puzzle.eligible_cells))
        result = genes_to_placement(sample_puzzle, genes)
        assert result == set()


# ===================================================================
# SECTION 7: validator tests
# ===================================================================

class TestValidator:

    def test_known_solution_valid(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, SAMPLE_EASY_SOLUTION)
        assert isinstance(report, ValidationReport)
        assert report.valid is True
        assert len(report.violations) == 0

    def test_empty_placement_invalid(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, set())
        assert report.valid is False
        types = {v.type for v in report.violations}
        assert "unlit_cell" in types

    def test_bulb_out_of_bounds(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(99, 99)})
        assert report.valid is False
        assert Violation("bulb_out_of_bounds", ((99, 99),)) in report.violations

    def test_bulb_on_black_cell(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(1, 1)})
        assert report.valid is False
        assert Violation("bulb_on_non_white", ((1, 1),)) in report.violations

    def test_bulb_on_numbered_cell(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(0, 3)})
        assert report.valid is False
        assert Violation("bulb_on_non_white", ((0, 3),)) in report.violations

    def test_conflict_detected(self) -> None:
        p = parse_puzzle("...")
        report = validate_solution(p, {(0, 0), (0, 2)})
        assert report.valid is False
        assert Violation("bulb_conflict", ((0, 0), (0, 2))) in report.violations

    def test_numbered_cell_wrong(self) -> None:
        p = parse_puzzle(".0.")
        report = validate_solution(p, {(0, 0)})
        assert report.valid is False
        assert Violation("numbered_cell_wrong", ((0, 1),)) in report.violations

    def test_negative_coordinates(self, sample_puzzle: Puzzle) -> None:
        report = validate_solution(sample_puzzle, {(-1, -1)})
        assert report.valid is False
        assert Violation("bulb_out_of_bounds", ((-1, -1),)) in report.violations

    def test_validator_reads_only_raw_grid_and_dimensions(self, sample_puzzle: Puzzle) -> None:
        """Duck-typed minimal object proves validator never touches precomputed fields."""
        minimal_puzzle = SimpleNamespace(
            raw_grid=sample_puzzle.raw_grid,
            rows=sample_puzzle.rows,
            cols=sample_puzzle.cols,
        )
        report = validate_solution(minimal_puzzle, SAMPLE_EASY_SOLUTION)
        assert report.valid is True
        assert "puzzle_engine" not in validator_module.__dict__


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
        self._assert_agreement(p, {(0, 1)})

    def test_random_placements_3x3(self) -> None:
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
        rng = random.Random(777)
        n = len(sample_puzzle.eligible_cells)
        for _ in range(30):
            genes = [rng.randint(0, 1) for _ in range(n)]
            placement = genes_to_placement(sample_puzzle, genes)
            self._assert_agreement(sample_puzzle, placement)

    def test_all_eligible_placement(self, sample_puzzle: Puzzle) -> None:
        placement = set(sample_puzzle.eligible_cells)
        self._assert_agreement(sample_puzzle, placement)

    def test_various_grid_shapes(self) -> None:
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
# SECTION 10: Validator regression & determinism tests
# ===================================================================

class TestValidatorRegressions:
    """Tests for edge-case regressions and exact engine/validator parity."""

    def test_three_bulbs_one_segment_three_conflict_violations(self) -> None:
        """3 bulbs in one segment must report all C(3,2) = 3 unique
        bulb_conflict violations, matching evaluate's conflict pairs."""
        p = parse_puzzle(".....")
        placement = {(0, 0), (0, 2), (0, 4)}
        report = validate_solution(p, placement)
        conflict_pairs = tuple(
            v.cells for v in report.violations if v.type == "bulb_conflict"
        )
        expected = (
            ((0, 0), (0, 2)),
            ((0, 0), (0, 4)),
            ((0, 2), (0, 4)),
        )
        assert conflict_pairs == expected

        e = evaluate(p, placement)
        assert e.conflicts == 3
        assert e.conflict_pairs == expected

    def test_bulb_on_black_does_not_count_for_numbered_cell_or_illuminate(self) -> None:
        """An invalid bulb on a black cell must NOT count toward an adjacent
        numbered cell, illuminate adjacent white cells, or trigger conflicts."""
        p = parse_puzzle(".1#")
        report = validate_solution(p, {(0, 2)})
        assert report.valid is False

        assert Violation("bulb_on_non_white", ((0, 2),)) in report.violations
        assert Violation("numbered_cell_wrong", ((0, 1),)) in report.violations
        assert Violation("unlit_cell", ((0, 0),)) in report.violations
        assert all(v.type != "bulb_conflict" for v in report.violations)

    def test_validator_violations_deterministic(self) -> None:
        """Violation ordering is deterministic regardless of input set order."""
        p = parse_puzzle("...\n...\n...")
        r1 = validate_solution(p, {(9, 9), (-1, 0), (2, 0), (0, 2), (0, 0)})
        r2 = validate_solution(p, {(0, 0), (0, 2), (2, 0), (-1, 0), (9, 9)})
        assert r1.violations == r2.violations