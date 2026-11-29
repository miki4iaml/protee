# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The assignment problem: the three methods against enumeration and
NetworkX, the dual values and the Hall sets recomputed from the matrix,
the bound of ``greedy``, every refusal, and the guards around SciPy."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from assignment_cases import (
    Matrix,
    check_assignment,
    check_duals,
    check_hall_set,
    close,
    enumeration,
    matrices,
    networkx_value,
)
from hypothesis import example, given, settings
from oracles import scipy_engine

from protee import _csgraph
from protee.flow import (
    Assignment,
    HallSet,
    PreparedAssignment,
    Status,
    assignment,
    methods,
    prepare_assignment,
)
from protee.flow import _assignment_lsa as lsa
from protee.flow._assignment import AssignmentMethod

type Number = int | float

inf = math.inf
METHODS: list[AssignmentMethod] = ["jonker_volgenant", "network_simplex", "greedy"]
EXACT: list[AssignmentMethod] = ["jonker_volgenant", "network_simplex"]

# The example of docs/results.md: seven subjects, four targets of two places
# each; the optimum is unique.
SEVEN: Matrix = [
    [7, 1, 6, 7],
    [2, inf, 8, 8],
    [7, 7, 1, 1],
    [8, 1, 6, 8],
    [5, 6, 8, 7],
    [inf, 8, inf, 3],
    [2, 5, inf, 6],
]


def solve_all(rows: Any, capacity: Sequence[int] | None = None) -> list[Assignment]:
    return [assignment(rows, capacity=capacity, method=m) for m in METHODS]


# --- against independent oracles ----------------------------------------------


def check_against_enumeration(rows: Matrix, capacity: list[int] | None) -> None:
    optimum = enumeration(rows, capacity)
    found = solve_all(rows, capacity)
    for method, result in zip(METHODS, found, strict=True):
        if optimum is None:
            assert result.status is Status.INFEASIBLE, method
            assert (result.target, result.cost) == (None, None)
            assert (result.row_duals, result.column_duals) == (None, None)
            assert (result.bound, result.gap) == (None, None)
            check_hall_set(rows, capacity, result.certificate)
            continue
        assert result.certificate is None
        check_assignment(rows, capacity, result)
        assert result.cost is not None
        if method == "greedy":
            assert result.status is Status.FEASIBLE
            assert (result.row_duals, result.column_duals) == (None, None)
            assert result.bound is not None
            assert result.gap is not None
            assert result.bound <= optimum <= result.cost
            assert result.gap == result.cost - result.bound >= 0
        else:
            assert result.status is Status.OPTIMAL
            assert (result.bound, result.gap) == (None, None)
            assert result.cost == optimum or close(result.cost, optimum)
            check_duals(rows, capacity, result)
    if optimum is None:
        # The exact methods find the same Hall set, from the matrix alone.
        assert found[0].certificate == found[1].certificate
        assert isinstance(found[0].certificate, HallSet)
        assert found[0].certificate.excess == 1


@given(case=matrices())
@example(case=(SEVEN, [2, 2, 2, 2]))
@example(case=([[1, inf], [1, inf], [1, 2]], None))
@example(case=([[1, 1], [1, 1], [1, 1]], [1, 0]))
@settings(max_examples=250)
def test_int_costs_against_enumeration(case: tuple[Matrix, list[int] | None]) -> None:
    check_against_enumeration(*case)


@given(case=matrices(float_costs=True))
@settings(max_examples=150)
def test_float_costs_against_enumeration(case: tuple[Matrix, list[int] | None]) -> None:
    check_against_enumeration(*case)


@given(case=matrices(max_rows=8, max_columns=6))
@settings(max_examples=150)
def test_exact_methods_against_networkx(case: tuple[Matrix, list[int] | None]) -> None:
    rows, capacity = case
    expected = networkx_value(rows, capacity)
    for method in EXACT:
        found = assignment(rows, capacity=capacity, method=method)
        assert found.cost == expected, method
        if expected is None:
            check_hall_set(rows, capacity, found.certificate)
        else:
            check_duals(rows, capacity, found)
    greedy = assignment(rows, capacity=capacity, method="greedy")
    assert (greedy.cost is None) == (expected is None)
    if greedy.cost is not None:
        assert greedy.bound is not None
        assert expected is not None
        assert greedy.bound <= expected <= greedy.cost


# --- the example and the bound of greedy ---------------------------------------


def test_seven_rows_four_columns_of_two_places() -> None:
    # docs/results.md: the rows, in order, each take their cheapest column
    # with a place; row 4 takes column 0 (cost 5), which row 6 needed: row
    # 6 then pays 6 in column 3 instead of 2.
    jv, ns, greedy = solve_all(SEVEN, [2, 2, 2, 2])
    for exact in (jv, ns):
        assert exact.status is Status.OPTIMAL
        assert (exact.target, exact.cost) == ((1, 0, 2, 1, 3, 3, 0), 17)
        check_duals(SEVEN, [2, 2, 2, 2], exact)
    assert greedy.status is Status.FEASIBLE
    assert (greedy.target, greedy.cost) == ((1, 0, 2, 1, 0, 3, 3), 19)
    # Seven rows, eight places: the bound is the sum of the row minima.
    assert (greedy.bound, greedy.gap) == (15, 4)
    assert dict(greedy.counters) == {
        "greedy_choices": 7,
        "repairs": 0,
        "hall_searches": 0,
    }
    assert (jv.counters["lsa_calls"], jv.counters["matrix_columns"]) == (1, 8)
    assert jv.counters["hall_searches"] == 0
    assert 0 < jv.counters["dual_passes"] <= 7 + 4 + 2
    assert jv.engine == scipy_engine()
    assert ns.engine is None
    assert greedy.engine is None
    # Targets 1 and 3 closed: seven places, but row 5 admits these two only.
    for found in solve_all(SEVEN, [2, 0, 5, 0]):
        assert found.certificate == HallSet(rows=(5,), columns=(1, 3), capacity=0)


def test_a_blocked_row_is_repaired_by_an_augmenting_path() -> None:
    # Row 0 takes column 0, the only column row 1 admits: the repair moves
    # row 0 to column 1, whatever it costs.
    rows: Matrix = [[1, 2], [1, inf]]
    greedy = assignment(rows, method="greedy")
    assert (greedy.target, greedy.cost) == ((1, 0), 3)
    assert dict(greedy.counters) == {
        "greedy_choices": 1,
        "repairs": 1,
        "hall_searches": 1,
    }
    # The rows fill every place: the column minima (1 and 2) give a bound
    # of 3, above the row minima (2), and a zero gap proves the optimum.
    assert (greedy.bound, greedy.gap) == (3, 0)


def test_a_repair_that_moves_several_rows() -> None:
    # Row 2 admits column 0 only; rows 0 and 1 shift along the path 0 -> 1
    # -> 2 of columns, each to its next admitted column.
    rows: Matrix = [[1, 5, inf], [inf, 1, 5], [1, inf, inf]]
    greedy = assignment(rows, method="greedy")
    assert greedy.target == (1, 2, 0)
    assert dict(greedy.counters) == {
        "greedy_choices": 2,
        "repairs": 1,
        "hall_searches": 1,
    }
    assert greedy.cost == 11 == enumeration(rows, None)


def test_a_positive_gap() -> None:
    rows: Matrix = [[1, 2], [1, 10]]
    greedy = assignment(rows, method="greedy")
    exact = assignment(rows, method="network_simplex")
    assert (greedy.target, greedy.cost) == ((0, 1), 11)
    assert (exact.target, exact.cost) == ((1, 0), 3)
    # Row minima 1 + 1; column minima 1 + 2, all places taken.
    assert (greedy.bound, greedy.gap) == (3, 8)


def test_no_column_bound_while_places_are_left() -> None:
    # Two rows, three places: the column minima (1, then 5 + 5 for the two
    # places of column 1) would sum to 11, above the optimum 6, since
    # column 1 keeps an empty place. The bound is the row minima only.
    rows: Matrix = [[1, 5], [1, 5]]
    greedy = assignment(rows, capacity=[1, 2], method="greedy")
    assert greedy.cost == 6 == enumeration(rows, [1, 2])
    assert (greedy.bound, greedy.gap) == (2, 4)


def test_float_costs_sum_exactly() -> None:
    rows: Matrix = [[0.1, 0.7], [0.2, 0.3], [0.3, 0.1]]
    for found in solve_all(rows, [2, 1]):
        assert found.cost == math.fsum(
            rows[i][j] for i, j in enumerate(found.target or ())
        )
    greedy = assignment(rows, capacity=[2, 1], method="greedy")
    assert greedy.bound == math.fsum([0.1, 0.2, 0.1])
    assert isinstance(greedy.gap, float)
    assert greedy.gap >= 0


# --- limits ----------------------------------------------------------------------


def test_no_row() -> None:
    for rows, capacity, width in (
        ([], None, 0),
        ([], [2, 0, 1], 3),
        (np.zeros((0, 3)), None, 3),
    ):
        for found in solve_all(rows, capacity):
            assert (found.target, found.cost) == ((), 0)
            exact = found.method != "greedy"
            assert found.status is (Status.OPTIMAL if exact else Status.FEASIBLE)
            if exact:
                assert (found.row_duals, found.column_duals) == ((), (0,) * width)
            else:
                assert (found.bound, found.gap) == (0, 0)
            assert set(found.counters.values()) <= {0}


def test_no_column() -> None:
    # The first row that no path places: row 0, which admits no column.
    empty: list[Any] = [[[], []], np.zeros((2, 0))]
    for rows in empty:
        for found in solve_all(rows):
            assert found.status is Status.INFEASIBLE
            assert found.certificate == HallSet(rows=(0,), columns=(), capacity=0)


def test_a_row_that_admits_no_column() -> None:
    rows: Matrix = [[1, 2], [inf, inf], [3, 1]]
    for found in solve_all(rows):
        assert found.certificate == HallSet(rows=(1,), columns=(), capacity=0)
        assert found.certificate.excess == 1


def test_more_rows_than_places_never_reach_scipy() -> None:
    # SciPy would assign two of the three rows, without a word.
    rows: Matrix = [[1, 2], [3, 4], [5, 6]]
    jv = assignment(rows, method="jonker_volgenant")
    assert jv.status is Status.INFEASIBLE
    assert dict(jv.counters) == {
        "lsa_calls": 0,
        "matrix_columns": 2,
        "dual_passes": 0,
        "hall_searches": 3,
    }
    assert jv.certificate == HallSet(rows=(0, 1, 2), columns=(0, 1), capacity=2)
    # With a second place in column 0, SciPy gets a 3 x 3 matrix (every
    # complete assignment costs 10).
    jv = assignment(rows, capacity=[2, 1], method="jonker_volgenant")
    assert (jv.status, jv.cost) == (Status.OPTIMAL, 10)
    assert jv.counters["matrix_columns"] == 3


def test_infeasible_with_enough_places_reaches_scipy() -> None:
    # Three places, but rows 0 and 1 both admit column 0 only.
    rows: Matrix = [[1, inf, inf], [2, inf, inf], [1, 1, 1]]
    jv = assignment(rows, method="jonker_volgenant")
    assert jv.counters["lsa_calls"] == 1
    assert jv.certificate == HallSet(rows=(0, 1), columns=(0,), capacity=1)


def test_capacities_beyond_the_rows_and_closed_columns() -> None:
    rows: Matrix = [[5, 1, 2], [5, 1, 2], [5, 0, 9]]
    capacity = [10, 0, 2]
    jv, ns, greedy = solve_all(rows, capacity)
    # Column 0 repeated three times (beyond, a place never serves), column
    # 1 closed: the duals hold on its pairs all the same.
    assert jv.counters["matrix_columns"] == 5
    for found in (jv, ns, greedy):
        assert 1 not in (found.target or ())
    for exact in (jv, ns):
        assert exact.cost == 9 == enumeration(rows, capacity)
        check_duals(rows, capacity, exact)


def test_ints_beyond_the_domain_of_jonker_volgenant() -> None:
    # 2 (r + c') max|c| = 2 * 4 * 2**50 = 2**53: refused, with a pointer to
    # network_simplex, exact on ints of any size.
    rows: Matrix = [[2**50, 0], [0, 2**50]]
    with pytest.raises(_csgraph.CsgraphDomainError, match="use network_simplex"):
        assignment(rows, method="jonker_volgenant")
    with pytest.raises(ValueError, match=r"2 \(r \+ c'\) times the largest"):
        assignment(rows, method="jonker_volgenant")
    below: Matrix = [[2**50 - 1, 0], [0, 2**49]]
    assert assignment(below, method="jonker_volgenant").cost == 0
    huge: Matrix = [[10**30, 10**30 + 1], [10**30 + 3, 10**30 + 1]]
    for method in METHODS[1:]:
        found = assignment(huge, method=method)
        assert found.cost == 2 * 10**30 + 1
    exact = assignment(huge, method="network_simplex")
    assert exact.target == (0, 1)
    check_duals(huge, None, exact)


def test_ints_among_float_costs_are_read_as_floats_up_to_2_53() -> None:
    # Up to 2**53 in absolute value, every int is a float exactly.
    within: Matrix = [[2**53, 0.5], [1.0, -(2**53)]]
    found = assignment(within, method="jonker_volgenant")
    assert (found.target, found.cost) == ((0, 1), 0.0)
    assert found.cost == assignment(within, method="network_simplex").cost
    # Beyond 2**53, whatever the sign or the place, refused: a float may
    # not hold the int. network_simplex reads it as given.
    for rows, at, big in (
        ([[1.0, 2**53 + 1], [0.5, inf]], "[0][1]", 2**53 + 1),
        ([[1.0, 0.5], [-(2**60), inf]], "[1][0]", -(2**60)),
        ([[2**70, 0.5], [0.5, 1]], "[0][0]", 2**70),
    ):
        message = (
            "jonker_volgenant reads costs that hold a float as floats, and the "
            f"int cost{at}, {big}, is beyond 2**53 in absolute value, where floats "
            "do not hold every int; use network_simplex, which reads the costs as "
            "given"
        )
        with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)):
            assignment(rows, method="jonker_volgenant")
        assert assignment(rows, method="network_simplex").status is Status.OPTIMAL


def test_a_refusal_never_points_to_a_method_that_refuses_the_costs() -> None:
    # 10**306 among floats: beyond 2**53, but too large as well for the
    # flow network of network_simplex. jonker_volgenant then raises the
    # ValueError of network_simplex, not a refusal that points to it.
    rows: Matrix = [[10**306, 0.5]]
    message = "the float costs are too large for the flow computations"
    with pytest.raises(ValueError, match=message) as info:
        assignment(rows, method="jonker_volgenant")
    assert not isinstance(info.value, _csgraph.CsgraphDomainError)
    with pytest.raises(ValueError, match=re.escape(str(info.value))):
        assignment(rows, method="network_simplex")
    # 10**300: network_simplex computes it, and the refusal points to it.
    smaller: Matrix = [[10**300, 0.5]]
    with pytest.raises(_csgraph.CsgraphDomainError, match="use network_simplex"):
        assignment(smaller, method="jonker_volgenant")
    assert assignment(smaller, method="network_simplex").cost == 0.5


def test_floats_too_large_for_a_method() -> None:
    # The float sums of jonker_volgenant overflow beyond the float range.
    with pytest.raises(ValueError, match="beyond the float range") as info:
        assignment([[1.5e308, 0.5]], method="jonker_volgenant")
    assert not isinstance(info.value, _csgraph.CsgraphDomainError)
    assert assignment([[1.5e308, 0.5]], method="greedy").cost == 0.5
    # Those of the network simplex, with its big-M, overflow sooner.
    rows: Matrix = [[1e306, 1.0], [1.0, 1e306]]
    assert assignment(rows, method="jonker_volgenant").cost == 2.0
    with pytest.raises(ValueError, match="too large for the flow computations"):
        assignment(rows, method="network_simplex")


# --- refusals --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cost", "capacity", "error", "message"),
    [
        ([[1, 2], [3]], None, ValueError, r"row 1 has 1 costs, row 0 has 2"),
        ([[1, math.nan]], None, ValueError, r"cost\[0\]\[1\] is nan: a cost is finite"),
        ([[-inf]], None, ValueError, r"cost\[0\]\[0\] is -inf"),
        ([[1, True]], None, TypeError, r"cost\[0\]\[1\] must be a number or math.inf"),
        ([["1"]], None, TypeError, r"cost\[0\]\[0\] must be a number"),
        ([[np.longdouble(1)]], None, TypeError, r"cost\[0\]\[0\] must be a number"),
        ([1, 2], None, TypeError, r"cost\[0\] must be a row of costs, got 1"),
        (3, None, TypeError, "cost must be a matrix"),
        (np.ones(3), None, ValueError, r"two dimensions, got an array of shape \(3,\)"),
        ([[1, 2]], [1], ValueError, "capacity: expected 2 values, got 1"),
        ([[1, 2]], [1, 1.0], TypeError, r"capacity\[1\] must be an integer, got 1.0"),
        ([[1, 2]], [1, True], TypeError, r"capacity\[1\] must be an integer"),
        ([[1, 2]], [1, -1], ValueError, r"capacity\[1\] is negative: -1"),
        ([[10**400, 0.5]], None, ValueError, "an int beyond the float range"),
        ([[1e308, 1e308]], None, ValueError, "sum beyond the float range"),
    ],
)
def test_refusals(
    cost: Any, capacity: Any, error: type[Exception], message: str
) -> None:
    for method in METHODS:
        with pytest.raises(error, match=message):
            assignment(cost, capacity=capacity, method=method)


def test_the_method_is_named() -> None:
    # Objective 2 of AGENTS.md: no default method.
    with pytest.raises(TypeError, match="method"):
        assignment([[1]])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="unknown assignment method 'hungarian'"):
        assignment([[1]], method="hungarian")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown assignment method"):
        prepare_assignment([[1]], method="simplex")  # type: ignore[arg-type]
    assert [info.name for info in methods("assignment")] == METHODS


# --- NumPy and the fingerprint ---------------------------------------------------


def test_numpy_inputs_are_read_as_python_numbers() -> None:
    rows: Matrix = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    floats: Matrix = [[0.5, 1.0, inf], [0.25, 2.0, 0.75]]
    for method in METHODS:
        base = assignment(rows, capacity=[1, 1, 1], method=method)
        ints: list[Any] = [
            np.array(rows),
            np.array(rows, dtype=np.int8),
            np.array(rows, dtype=object),
            [np.array(row) for row in rows],
            [[np.int64(x) for x in row] for row in rows],
            tuple(tuple(row) for row in rows),
        ]
        places: Any = np.array([1, 1, 1])
        for same in ints:
            found = assignment(same, capacity=places, method=method)
            assert found == base
            assert found.inputs == base.inputs
            assert type(found.cost) is int
        base = assignment(floats, method=method)
        arrays: list[Any] = [np.array(floats), np.array(floats, dtype=np.float32)]
        for same in arrays:
            found = assignment(same, method=method)
            assert found == base
            assert found.inputs == base.inputs


def test_the_fingerprint_follows_the_inputs() -> None:
    rows: Matrix = [[4, 1, 3], [2, 0, 5]]
    base = assignment(rows, method="network_simplex")
    assert assignment(rows, capacity=[1, 1, 1], method="network_simplex").inputs == (
        base.inputs
    )
    assert assignment(rows, capacity=[1, 2, 1], method="network_simplex").inputs != (
        base.inputs
    )
    assert assignment([[4, 1, 3], [2, 0, 6]], method="network_simplex").inputs != (
        base.inputs
    )
    assert assignment(rows, method="greedy").inputs != base.inputs
    # An int and a float of the same value are different costs.
    assert assignment([[4.0, 1, 3], [2, 0, 5]], method="network_simplex").inputs != (
        base.inputs
    )
    # The empty matrices of three columns and of none differ.
    assert assignment([], capacity=[1, 1, 1], method="greedy").inputs != (
        assignment([], method="greedy").inputs
    )


# --- prepared problems -----------------------------------------------------------


def test_a_prepared_problem_solves_new_costs() -> None:
    first: Matrix = [[4, 1, inf], [2, 0, 5], [3, 2, 2]]
    others: list[Matrix] = [
        [[1, 4, inf], [2, 0, 5], [3, 2, 2]],
        [[9, 9, inf], [9, 9, 1], [1, 9, 9]],
        [[0.5, 1.5, inf], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]],
    ]
    for method in METHODS:
        prepared = prepare_assignment(first, capacity=[2, 1, 1], method=method)
        assert isinstance(prepared, PreparedAssignment)
        assert prepared.method.name == method
        assert (prepared.shape, prepared.capacity) == ((3, 3), (2, 1, 1))
        assert prepared.solve() == assignment(first, capacity=[2, 1, 1], method=method)
        for rows in others:
            warm = prepared.solve(rows)
            cold = assignment(rows, capacity=[2, 1, 1], method=method)
            assert warm.inputs == cold.inputs
            assert (warm.status, warm.cost) == (cold.status, cold.cost)
            if method != "greedy":
                check_duals(rows, [2, 1, 1], warm)
            else:
                assert warm == cold
        # The prepared costs are kept.
        again = prepared.solve()
        assert again.cost == assignment(first, capacity=[2, 1, 1], method=method).cost


def test_a_warm_start_counts_its_own_work() -> None:
    rows: Matrix = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    prepared = prepare_assignment(rows, method="network_simplex")
    prepared.solve()
    again = prepared.solve(rows)
    assert again.counters["pivots"] == 0
    assert again.cost == assignment(rows, method="network_simplex").cost


def test_a_prepared_problem_keeps_its_shape_and_forbidden_pairs() -> None:
    prepared = prepare_assignment([[1, inf], [2, 3]], method="network_simplex")
    with pytest.raises(ValueError, match=r"cost\[0\]\[1\]: the forbidden pairs differ"):
        prepared.solve([[1, 2], [2, 3]])
    with pytest.raises(ValueError, match=r"cost\[1\]\[0\]: the forbidden pairs differ"):
        prepared.solve([[1, inf], [inf, 3]])
    with pytest.raises(
        ValueError, match="2 rows and 2 columns was prepared, got 1 rows"
    ):
        prepared.solve([[1, inf]])
    with pytest.raises(ValueError, match="got 2 rows and 3 columns"):
        prepared.solve([[1, inf, 1], [2, 3, 1]])
    with pytest.raises(ValueError, match="row 1 has 1 costs, row 0 has 2"):
        prepared.solve([[1, inf], [2]])
    with pytest.raises(ValueError, match="got 0 rows and 2 columns"):
        prepared.solve([])
    empty = prepare_assignment([], capacity=[1, 1], method="greedy")
    assert empty.solve(np.zeros((0, 2))).cost == 0  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="got 0 rows and 3 columns"):
        empty.solve(np.zeros((0, 3)))  # type: ignore[arg-type]


def test_infeasible_prepared_problems() -> None:
    prepared = prepare_assignment([[1, 2], [3, 4], [5, 6]], method="network_simplex")
    found = prepared.solve([[2, 1], [4, 3], [6, 5]])
    assert found.certificate == HallSet(rows=(0, 1, 2), columns=(0, 1), capacity=2)
    assert set(found.counters) == {
        "pivots",
        "degenerate_pivots",
        "bound_flips",
        "hall_searches",
    }
    assert found.counters["hall_searches"] == 3


# --- guards around SciPy ---------------------------------------------------------


def test_scipy_finding_infeasible_what_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    def infeasible(cost: Any) -> Any:
        raise ValueError("cost matrix is infeasible")

    monkeypatch.setattr(lsa, "linear_sum_assignment", infeasible)
    with pytest.raises(RuntimeError, match="but every row can be placed"):
        assignment([[1, 2], [2, 1]], method="jonker_volgenant")


def test_other_errors_of_scipy_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(cost: Any) -> Any:
        raise ValueError("something else")

    monkeypatch.setattr(lsa, "linear_sum_assignment", broken)
    with pytest.raises(ValueError, match="something else"):
        assignment([[1, 2], [2, 1]], method="jonker_volgenant")


@pytest.mark.parametrize(
    ("rows", "columns", "found"),
    [([0], [0], "[0]"), ([0, 0], [0, 1], "[0, 0]"), ([1, 0], [1, 0], "[1, 0]")],
    ids=["left-out", "twice", "out-of-order"],
)
def test_scipy_not_assigning_each_row_once(
    monkeypatch: pytest.MonkeyPatch, rows: list[int], columns: list[int], found: str
) -> None:
    def wrong(cost: Any) -> Any:
        return np.array(rows), np.array(columns)

    monkeypatch.setattr(lsa, "linear_sum_assignment", wrong)
    message = f"does not assign each row once: it returns the rows {found}, for 2 rows"
    with pytest.raises(RuntimeError, match=re.escape(message)):
        assignment([[1, 2], [2, 1]], method="jonker_volgenant")


def test_scipy_filling_a_column_beyond_its_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both rows in column 0, of capacity 1: infeasible, yet no residual
    # cycle of negative cost would show it (the column has no arc to the
    # sink). The load is checked before the dual values.
    def crowded(cost: Any) -> Any:
        return np.arange(len(cost)), np.zeros(len(cost), dtype=np.intp)

    monkeypatch.setattr(lsa, "linear_sum_assignment", crowded)
    with pytest.raises(
        RuntimeError, match=re.escape("puts 2 rows in column 0, of capacity 1")
    ):
        assignment([[1, 9], [1, 9]], method="jonker_volgenant")
    # Repeated by its capacity, a column of capacity 2 takes both.
    found = assignment([[1, 9], [1, 9]], capacity=[2, 1], method="jonker_volgenant")
    assert (found.target, found.cost) == ((0, 0), 2)


def test_scipy_taking_a_forbidden_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(cost: Any) -> Any:
        return np.array([0, 1]), np.array([1, 0])

    monkeypatch.setattr(lsa, "linear_sum_assignment", forbidden)
    with pytest.raises(RuntimeError, match="takes a forbidden pair"):
        assignment([[1, inf], [2, 1]], method="jonker_volgenant")


def test_scipy_returning_an_assignment_that_is_not_optimal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def worse(cost: Any) -> Any:
        return np.array([0, 1]), np.array([1, 0])

    monkeypatch.setattr(lsa, "linear_sum_assignment", worse)
    with pytest.raises(RuntimeError, match="cycle of negative cost"):
        assignment([[1, 2], [2, 1]], method="jonker_volgenant")


def test_float_duals_stop_within_the_tolerance() -> None:
    rows: Matrix = [
        [0.1, 0.2, 0.3],
        [0.3, 0.1, 0.2],
        [0.2, 0.3, 0.1],
        [1 / 3, 1 / 7, 1 / 9],
    ]
    found = assignment(rows, capacity=[2, 1, 1], method="jonker_volgenant")
    check_duals(rows, [2, 1, 1], found)
    assert 0 < found.counters["dual_passes"] <= 4 + 3 + 2


def test_hall_set_excess() -> None:
    hall = HallSet(rows=(0, 2, 3), columns=(1,), capacity=1)
    assert hall.excess == 2
