# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Validation and helpers of FlowProblem."""

from __future__ import annotations

import math

import numpy as np
import pytest

from protee.flow import FlowProblem, FlowResult, Status, solve
from protee.flow import _problem as problem_module
from protee.flow._disjoint import _walks
from protee.flow.diagnostics import optimum_uniqueness
from protee.graph import Digraph
from protee.results import Guarantee, GuaranteeKind

BY_HAND = Guarantee(GuaranteeKind.NONE, "built by hand for a test")

G = Digraph.from_arcs(2, [(0, 1), (1, 0)])


def test_defaults_and_helpers() -> None:
    p = FlowProblem(G, upper=(3, math.inf))  # type: ignore[arg-type]  # accepted at run time
    assert (p.lower, p.upper, p.cost, p.supply, p.sense) == (
        (0, 0),
        (3, None),
        (0, 0),
        (0, 0),
        "min",
    )
    assert p.is_circulation
    assert p.integral_costs
    q = p.with_cost((1.5, 2), "max")
    assert (q.cost, q.sense, q.integral_costs) == ((1.5, 2), "max", False)
    assert q.objective((2, 2)) == 7
    assert p.violations((1,)) == ["expected 2 arc flows, got 1"]
    assert p.violations((4, 1)) == [
        "arc 0: flow 4 outside [0, 3]",
        "node 0: net outflow 3 instead of 0",
        "node 1: net outflow -3 instead of 0",
    ]
    assert not FlowProblem(G, supply=(1, -1)).is_circulation


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"lower": (0,)}, ValueError, "lower: expected 2"),
        ({"upper": (1,)}, ValueError, "upper: expected 2"),
        ({"cost": (1,)}, ValueError, "cost: expected 2"),
        ({"lower": (0.5, 0)}, TypeError, "integer"),
        ({"lower": (True, 0)}, TypeError, "integer"),
        ({"upper": (1.5, None)}, TypeError, "integer, None or math.inf"),
        ({"cost": (math.nan, 0)}, TypeError, "finite number"),
        ({"cost": ("1", 0)}, TypeError, "finite number"),
        # Among float costs, an int beyond the float range is refused, not
        # an OverflowError, and so are costs whose float sum overflows.
        ({"cost": (10**400, 0.0)}, ValueError, r"cost\[0\] is an int beyond"),
        ({"cost": (1e308, -1e308)}, ValueError, "costs sum beyond the float"),
        ({"cost": (10**308, 1e308)}, ValueError, "costs sum beyond the float"),
        ({"lower": (2, 0), "upper": (1, None)}, ValueError, "exceeds"),
        ({"supply": (1, 0)}, ValueError, "sum to zero"),
        ({"sense": "maximize"}, ValueError, "sense"),
    ],
)
def test_invalid_problems_are_refused(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        FlowProblem(G, **kwargs)  # type: ignore[arg-type]


def test_walks_drop_cycles_of_the_flow() -> None:
    # 0 -> 1 -> 2 -> 1 -> 3: the flow goes around 1 -> 2 -> 1 on its way.
    g = Digraph.from_arcs(4, [(0, 1), (1, 2), (2, 1), (1, 3)])
    assert _walks(g, (1, 1, 1, 1), 0, 3, 1) == [(0, 3)]


def test_uniqueness_on_an_interior_optimum() -> None:
    # A flow strictly inside its bounds on a triangle: not a vertex of the
    # polytope (a method returns vertices), but optimal all the same.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    p = FlowProblem(g, upper=(2, 2, 2), supply=(2, 0, -2))
    result = FlowResult(
        status=Status.OPTIMAL,
        method="by hand",
        guarantee=BY_HAND,
        objective=0,
        flow=(1, 1, 1),
        potentials=(0, 0, 0),
    )
    found = optimum_uniqueness(p, result)
    assert (found.status, found.method) == (Status.OPTIMAL, "optimum_uniqueness")
    assert not found.unique
    assert found.direction is not None
    assert sorted(a for a, _ in found.direction) == [0, 1, 2]
    tree = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), upper=(2,), supply=(1, -1))
    single = FlowResult(
        status=Status.OPTIMAL,
        method="by hand",
        guarantee=BY_HAND,
        objective=0,
        flow=(1,),
        potentials=(0, 0),
    )
    assert optimum_uniqueness(tree, single).unique


def test_numpy_inputs_are_read_as_python_numbers() -> None:
    # NumPy inputs: arrays, and NumPy numbers in a sequence, are read as
    # the Python numbers of the same values; the problem keeps tuples of
    # them.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    lists = FlowProblem(
        g, lower=[0, 1, 0], upper=[2, None, 4], cost=[1.0, 2.5, 3.0], supply=[3, 0, -3]
    )
    arrays = FlowProblem(
        g,
        lower=np.array([0, 1, 0], dtype=np.int32),  # type: ignore[arg-type]
        upper=[np.int64(2), np.inf, np.uint8(4)],  # type: ignore[list-item]
        cost=np.array([1, 2.5, 3]),  # type: ignore[arg-type]
        supply=np.array([3, 0, -3]),  # type: ignore[arg-type]
    )
    assert arrays == lists
    assert arrays.upper == (2, None, 4)
    numbers = (*arrays.lower, *arrays.upper[::2], *arrays.supply)
    assert all(type(x) is int for x in numbers)
    assert all(type(c) is float for c in arrays.cost)
    method = "network_simplex"
    assert solve(arrays, method=method).inputs == solve(lists, method=method).inputs
    # Int costs stay exact: 2**62 + 2**62 does not wrap around below the
    # direct arc, at 2**63 - 1.
    big = FlowProblem(
        g,
        upper=np.array([1, 1, 1]),  # type: ignore[arg-type]
        cost=np.array([2**62, 2**62, 2**63 - 1], dtype=np.int64),  # type: ignore[arg-type]
        supply=[np.int64(1), 0, np.int8(-1)],  # type: ignore[list-item]
    )
    assert big.integral_costs
    found = solve(big, method=method)
    assert (found.flow, found.objective) == ((0, 0, 1), 2**63 - 1)
    # Booleans and floats are no bounds, NumPy's no more than Python's.
    with pytest.raises(TypeError, match=r"lower\[0\] must be an integer"):
        FlowProblem(g, lower=np.array([True, False, False]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"upper\[0\] must be an integer"):
        FlowProblem(g, upper=np.array([2.0, np.inf, 4.0]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"cost\[0\] must be a finite number"):
        FlowProblem(g, cost=np.array([np.nan, 1.0, 1.0]))  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["lower", "upper", "cost", "supply"])
def test_an_explicit_empty_sequence_is_not_the_default(name: str) -> None:
    # An omitted argument takes its default; an empty sequence given is
    # checked like any other (it used to mean the default, silently).
    empties: tuple[object, ...] = ((), [], np.array([], dtype=np.int64))
    for empty in empties:
        with pytest.raises(ValueError, match=f"{name}: expected 2 values, got 0"):
            FlowProblem(G, **{name: empty})  # type: ignore[arg-type]
    assert FlowProblem(G, **{name: None}) == FlowProblem(G)  # type: ignore[arg-type]
    # Without arcs, an empty sequence of arc values has the right size.
    if name != "supply":
        bare = Digraph.from_arcs(2, [])
        assert FlowProblem(bare, **{name: ()}) == FlowProblem(bare)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cost", "sense", "error", "message"),
    [
        ((), None, ValueError, "cost: expected 2 values, got 0"),
        ((1,), None, ValueError, "cost: expected 2 values, got 1"),
        ((1, 2, 3), None, ValueError, "cost: expected 2 values, got 3"),
        ((math.nan, 0), None, TypeError, "finite number"),
        ((math.inf, 0), None, TypeError, "finite number"),
        ((True, 0), None, TypeError, "finite number"),
        (("1", 0), None, TypeError, "finite number"),
        ((10**400, 0.0), None, ValueError, r"cost\[0\] is an int beyond"),
        ((1e308, -1e308), None, ValueError, "costs sum beyond the float"),
        ((1, 2), "maximize", ValueError, "sense must be"),
    ],
)
def test_with_cost_refuses_what_the_constructor_refuses(
    cost: tuple[object, ...], sense: str | None, error: type[Exception], message: str
) -> None:
    p = FlowProblem(G, upper=(3, None), supply=(1, -1))
    with pytest.raises(error, match=message):
        p.with_cost(cost, sense)  # type: ignore[arg-type]


def test_with_cost_checks_only_the_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each new cost vector is checked alone: the bounds and the supplies
    # are checked once, at construction.
    p = FlowProblem(G, lower=(1, 0), upper=(3, None), cost=(1, 1), supply=(1, -1))

    def checked_again(*args: object) -> None:
        raise AssertionError("the bounds or the supplies were checked again")

    monkeypatch.setattr(problem_module, "_integers", checked_again)
    monkeypatch.setattr(problem_module, "_uppers", checked_again)
    q = p.with_cost(np.array([2, 3]), "max")  # type: ignore[arg-type]
    same = p.with_cost(p.cost)
    monkeypatch.undo()
    assert (q.cost, q.sense) == ((2, 3), "max")
    assert all(type(c) is int for c in q.cost)
    expected = FlowProblem(
        G, lower=(1, 0), upper=(3, None), cost=(2, 3), supply=(1, -1), sense="max"
    )
    assert q == expected
    assert same == p
    assert p.cost == (1, 1)


def test_objective_refuses_a_float_overflow() -> None:
    # A float cost times a large integer flow overflowed to inf.
    line = Digraph.from_arcs(2, [(0, 1)])
    p = FlowProblem(line, cost=(1e300,), supply=(10**9, -(10**9)))
    with pytest.raises(ValueError, match="objective of the flow is beyond the float"):
        p.objective((10**9,))
    for method in ("network_simplex", "cycle_canceling", "successive_shortest_paths"):
        with pytest.raises(ValueError, match="objective of the flow is beyond"):
            solve(p, method=method)
    # Int costs give the exact value; a NumPy flow is read as Python ints.
    exact = p.with_cost((10**300,))
    assert exact.objective((10**9,)) == 10**309
    assert exact.objective(np.array([10**9], dtype=np.int64)) == 10**309  # type: ignore[arg-type]
    assert p.objective(np.array([10**8], dtype=np.int64)) == 1e308  # type: ignore[arg-type]
    assert p.violations(np.array([10**9], dtype=np.int64)) == []  # type: ignore[arg-type]
