# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The minimum cost flow method ``highs`` (HiGHS by SciPy's linprog),
against NetworkX and the network simplex of protee; never against highspy,
which is HiGHS too.

The conformity suite and the tests of every minimum cost flow method run
it as well (``tests/test_conformity_flow.py``,
``tests/test_flow_methods.py``, ``tests/test_disjoint_and_diagnostics.py``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from oracles import (
    check_certificate,
    networkx_oracle,
    problems,
    same_value,
    scipy_engine,
)
from scipy.optimize import linprog
from test_flow_methods import check_optimal

from protee._csgraph import CsgraphDomainError
from protee.flow import (
    FlowProblem,
    InfeasibleCut,
    NegativeCycle,
    Status,
    disjoint_paths,
    prepare,
    solve,
)
from protee.flow import _highs as highs_module
from protee.flow.diagnostics import flow_ranges, unattainable_bounds
from protee.graph import Digraph

ENGINE = scipy_engine()
TRIANGLE = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
EXAMPLE = FlowProblem(TRIANGLE, upper=(2, 2, 1), cost=(1, 1, 3), supply=(3, 0, -3))
ZERO = {"lp_solves": 0, "lp_rows": 0, "lp_columns": 0, "lp_nonzeros": 0}


def solved(problem: FlowProblem) -> tuple[Status, object, object]:
    found = solve(problem, method="highs")
    if found.optimal:
        check_optimal(problem, found)
    return found.status, found.objective, found.flow


@given(problem=problems(float_costs=True))
@settings(max_examples=100)
def test_highs_agrees_with_networkx_and_the_simplex_on_float_costs(
    problem: FlowProblem,
) -> None:
    result = solve(problem, method="highs")
    status, value = networkx_oracle(problem)
    simplex = solve(problem, method="network_simplex")
    assert result.status == status == simplex.status
    if result.optimal:
        assert same_value(result.objective, value)
        assert same_value(result.objective, simplex.objective)
        check_optimal(problem, result)
    else:
        check_certificate(problem, result)


def test_a_documented_example_and_its_counters() -> None:
    found = solve(EXAMPLE, method="highs")
    assert (found.status, found.objective, found.flow) == (Status.OPTIMAL, 7, (2, 2, 1))
    assert all(type(p) is int for p in found.potentials or ())
    check_optimal(EXAMPLE, found)
    assert dict(found.counters) == {
        "lp_solves": 1,
        "lp_rows": 3,
        "lp_columns": 3,
        "lp_nonzeros": 6,
    }
    assert found.engine == ENGINE
    assert found.parameters == {}


def test_loops_bounds_and_the_sense() -> None:
    # A loop of negative cost, bounded: an empty column of the program,
    # filled to its bound.
    loop = FlowProblem(
        Digraph.from_arcs(2, [(0, 0), (0, 1)]),
        lower=(0, 1),
        upper=(2, 3),
        cost=(-3, 2),
        supply=(1, -1),
    )
    found = solve(loop, method="highs")
    assert (found.flow, found.objective) == ((2, 1), -4)
    assert found.counters["lp_nonzeros"] == 2
    check_optimal(loop, found)
    # Arcs without upper bound, a lower bound, and the maximum.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2), (2, 0)])
    free = FlowProblem(
        g,
        lower=(0, 0, 1, 0),
        upper=(None, None, 3, 2),
        cost=(1, 2, 4, 1),
        supply=(4, 0, -4),
    )
    assert solved(free) == (Status.OPTIMAL, 13, (3, 3, 1, 0))
    # No cycle of arcs without upper bound: the maximum is bounded.
    most = free.with_cost(free.cost, "max")
    status, value, _ = solved(most)
    assert (status, value) == (Status.OPTIMAL, 23)  # flow (3, 3, 3, 2)
    assert solve(most, method="network_simplex").objective == value


def test_a_graph_without_arcs() -> None:
    # SciPy refuses a program without variable: no program is solved.
    empty = FlowProblem(Digraph.from_arcs(2, []))
    found = solve(empty, method="highs")
    assert (found.status, found.flow, found.potentials) == (Status.OPTIMAL, (), (0, 0))
    assert dict(found.counters) == ZERO
    apart = FlowProblem(Digraph.from_arcs(2, []), supply=(1, -1))
    lost = solve(apart, method="highs")
    assert lost.status is Status.INFEASIBLE
    check_certificate(apart, lost)
    assert dict(lost.counters) == ZERO


def test_infeasible_and_unbounded_keep_their_certificates() -> None:
    narrow = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), upper=(1,), supply=(2, -2))
    found = solve(narrow, method="highs")
    assert found.status is Status.INFEASIBLE
    assert isinstance(found.certificate, InfeasibleCut)
    check_certificate(narrow, found)
    assert found.counters["lp_solves"] == 1  # HiGHS ran, and found it
    # The improving cycle is found before HiGHS runs.
    ring = FlowProblem(Digraph.from_arcs(2, [(0, 1), (1, 0)]), cost=(-1, 0))
    found = solve(ring, method="highs")
    assert found.status is Status.UNBOUNDED
    assert isinstance(found.certificate, NegativeCycle)
    check_certificate(ring, found)
    assert dict(found.counters) == ZERO
    assert found.engine == ENGINE


def test_int_costs_are_exact_below_2_53_and_refused_from_it() -> None:
    # The direct arc saves 1 over the path through node 1.
    k = 2**51
    within = FlowProblem(
        TRIANGLE, upper=(1, 1, 1), cost=(k, k, 2 * k - 1), supply=(1, 0, -1)
    )
    assert sum(within.cost) == 2**53 - 1
    found = solve(within, method="highs")
    assert (found.flow, found.objective) == ((0, 0, 1), 2**52 - 1)
    check_optimal(within, found)
    beyond = within.with_cost((k, k, 2 * k))
    message = "absolute int costs sum to 9007199254740992, at least 2[*][*]53"
    with pytest.raises(CsgraphDomainError, match=message):
        prepare(beyond, method="highs")
    with pytest.raises(ValueError, match="use network_simplex"):
        solve(beyond, method="highs")
    prepared = prepare(within, method="highs")
    with pytest.raises(CsgraphDomainError, match=message):
        prepared.solve((k, k, 2 * k))
    # Refused whatever the outcome: before the improving cycle is sought.
    ring = FlowProblem(Digraph.from_arcs(2, [(0, 1), (1, 0)]), cost=(-(2**53), 0))
    with pytest.raises(CsgraphDomainError, match=r"2\*\*53"):
        solve(ring, method="highs")
    assert solve(ring, method="network_simplex").status is Status.UNBOUNDED
    # The prepared problem still solves the costs it accepts.
    assert prepared.solve((1, 1, 3)).objective == 2


def test_ints_among_float_costs_are_read_as_floats_up_to_2_53() -> None:
    two = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    mixed = FlowProblem(two, upper=(1, 1), cost=(2**53, 0.5), supply=(1, -1))
    found = solve(mixed, method="highs")
    assert (found.flow, found.objective) == ((0, 1), 0.5)
    for cost in ((2**60, 0.5), (0.5, -(2**53) - 1), (2**70, 0.5)):
        beyond = mixed.with_cost(cost)
        big = next(c for c in cost if isinstance(c, int))
        message = (
            "highs reads costs that hold a float as floats, and the int cost of "
            f"arc {cost.index(big)}, {big}, is beyond 2**53 in absolute value, "
            "where floats do not hold every int; use network_simplex, which "
            "reads the costs as given"
        )
        with pytest.raises(CsgraphDomainError, match=re.escape(message)):
            solve(beyond, method="highs")
        with pytest.raises(CsgraphDomainError, match=re.escape(message)):
            solve(beyond.with_cost(cost, "max"), method="highs")
        assert solve(beyond, method="network_simplex").optimal


def test_bounds_and_supplies_are_exact_below_2_53_and_refused_from_it() -> None:
    two = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    q = 2**52 - 1
    within = FlowProblem(two, upper=(None, 1), cost=(1, 0), supply=(q, -q))
    found = solve(within, method="highs")
    assert (found.flow, found.objective) == ((q - 1, 1), q - 1)
    check_optimal(within, found)
    beyond = FlowProblem(two, upper=(None, 0), cost=(1, 0), supply=(q + 1, -q - 1))
    with pytest.raises(
        CsgraphDomainError,
        match="the absolute bounds and supplies sum to 9007199254740992",
    ):
        prepare(beyond, method="highs")
    assert solve(beyond, method="network_simplex").objective == q + 1


def test_float_costs_of_any_size_are_scaled_exactly() -> None:
    # HiGHS reads a cost of 1e20 as infinite: the float costs are divided
    # by a power of two, and the potentials multiplied by it.
    for big in (1e19, 1e21, 1e300):
        p = FlowProblem(
            TRIANGLE, upper=(1, 1, 1), cost=(big, -big / 3, 0.5), supply=(1, 0, -1)
        )
        found = solve(p, method="highs")
        assert (found.flow, found.objective) == ((0, 0, 1), 0.5)
        check_optimal(p, found)
    # Float costs at most 1 are given as they are.
    small = FlowProblem(
        TRIANGLE, upper=(1, 1, 1), cost=(0.5, 0.25, 1.0), supply=(1, 0, -1)
    )
    found = solve(small, method="highs")
    assert (found.flow, found.objective) == ((1, 1, 0), 0.75)
    check_optimal(small, found)


@pytest.mark.parametrize(
    ("arcs", "upper", "cost", "supply", "flow"),
    [
        # HiGHS's default dual tolerance, 1e-7, kept the potentials of the
        # arc of cost 1.00000001: arc 1 was left at a reduced cost of -1e-8.
        (
            [(1, 0), (1, 0), (1, 0)],
            (2, 1, 1),
            (2.0, 1.0, 1.00000001),
            (-1, 1),
            (0, 1, 0),
        ),
        # It sent a unit around the cycle of arcs 0 and 1, of cost 1e-8.
        (
            [(3, 0), (0, 3), (0, 3), (2, 1)],
            (1, 2, 1, 1),
            (1.00000001, -1.0, 0.5, -1.0),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
        ),
    ],
)
def test_costs_that_differ_by_1e_8_are_told_apart(
    arcs: list[tuple[int, int]],
    upper: tuple[int, ...],
    cost: tuple[float, ...],
    supply: tuple[int, ...],
    flow: tuple[int, ...],
) -> None:
    p = FlowProblem(
        Digraph.from_arcs(len(supply), arcs), upper=upper, cost=cost, supply=supply
    )
    found = solve(p, method="highs")
    assert found.flow == flow == solve(p, method="network_simplex").flow
    check_optimal(p, found)


def test_a_cycle_that_improves_within_the_tolerance_is_an_error() -> None:
    # The cycle costs -5e-7: within the tolerance of protee's float methods
    # (1e-9 times the largest cost, 1e3), beyond that of HiGHS (1e-10
    # times 1024, after scaling), which finds the problem unbounded.
    ring = Digraph.from_arcs(2, [(0, 1), (1, 0)])
    p = FlowProblem(ring, cost=(1e3, -1e3 - 5e-7))
    assert solve(p, method="network_simplex").status is Status.OPTIMAL
    with pytest.raises(RuntimeError, match="HiGHS reports an unbounded problem"):
        solve(p, method="highs")
    # Within the tolerance of HiGHS too: an optimum.
    assert solve(p.with_cost((1e3, -1e3 - 5e-8)), method="highs").optimal


def test_a_prepared_problem_solves_many_costs() -> None:
    prepared = prepare(EXAMPLE, method="highs")
    for cost, sense in (((1, 1, 3), "min"), ((1, 1, 1), "min"), ((2, 1, 3), "max")):
        found = prepared.solve(cost, sense)  # type: ignore[arg-type]
        fresh = EXAMPLE.with_cost(cost, sense)  # type: ignore[arg-type]
        assert found.objective == solve(fresh, method="network_simplex").objective
        assert found.inputs == solve(fresh, method="highs").inputs
        check_optimal(fresh, found)
        assert found.counters["lp_solves"] == 1
    # SciPy's Dinic supports highs: the cut of an infeasible problem.
    assert prepared.feasibility().method == "dinic_csgraph"


def test_the_cut_falls_back_on_dinic_beyond_the_domain_of_dinic_csgraph() -> None:
    # Within the domain of highs (2**53), beyond that of dinic_csgraph
    # (2**31 - 1): the cut comes from dinic, which says so.
    q = 2**40
    narrow = FlowProblem(
        Digraph.from_arcs(2, [(0, 1)]), upper=(q,), supply=(q + 1, -q - 1)
    )
    found = solve(narrow, method="highs")
    assert found.status is Status.INFEASIBLE
    check_certificate(narrow, found)
    assert prepare(narrow, method="highs").feasibility().method == "dinic"
    wide = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), upper=(q,), supply=(q, -q))
    assert solve(wide, method="highs").flow == (q,)


def test_disjoint_paths_and_diagnostics_record_the_engine() -> None:
    found = disjoint_paths(
        TRIANGLE, [1, 1, 3], 0, 2, 2, disjoint="arcs", method="highs"
    )
    assert (found.status, found.cost, found.engine) == (Status.OPTIMAL, 5, ENGINE)
    # SciPy's Dinic counts the paths.
    assert found.max_paths == 2
    assert dict(found.counters) == {
        "lp_solves": 1,
        "lp_rows": 3,
        "lp_columns": 3,
        "lp_nonzeros": 6,
        "max_flow_csgraph_calls": 2,
        "max_flow_node_pairs": 3,
        "max_flow_reached_nodes": 1,
    }
    by_simplex = disjoint_paths(
        TRIANGLE, [1, 1, 3], 0, 2, 2, disjoint="arcs", method="network_simplex"
    )
    assert by_simplex.engine is None
    ranges = flow_ranges(EXAMPLE, method="highs", at_optimum=True)
    assert ranges.engine == ENGINE
    assert (ranges.minimum, ranges.maximum) == ((2, 2, 1), (2, 2, 1))
    assert ranges.counters["lp_solves"] == 7  # one optimum, two per arc
    assert unattainable_bounds(EXAMPLE, method="highs").engine == ENGINE


def test_float_costs_of_disjoint_paths() -> None:
    g = Digraph.from_arcs(4, [(0, 1), (1, 3), (0, 2), (2, 3), (1, 2), (0, 3)])
    cost = [0.5, 1.25, 1.0, 0.75, 0.125, 2.5]
    for mode in ("arcs", "nodes"):
        found = disjoint_paths(g, cost, 0, 3, 3, disjoint=mode, method="highs")
        expected = disjoint_paths(
            g, cost, 0, 3, 3, disjoint=mode, method="successive_shortest_paths"
        )
        assert found.status is expected.status is Status.OPTIMAL
        assert same_value(found.cost, expected.cost)


# --- the checks of the answer of HiGHS ----------------------------------------


#: Alters an answer of HiGHS (``scipy.optimize.OptimizeResult``).
Change = Callable[[Any], None]


def patched(monkeypatch: pytest.MonkeyPatch, change: Change) -> None:
    """Make the linprog of protee return the real answer of HiGHS, as
    ``change`` alters it."""

    def fake(*args: Any, **kwargs: Any) -> object:
        found = linprog(*args, **kwargs)
        change(found)
        return found

    monkeypatch.setattr(highs_module, "linprog", fake)


def shift_flow(arc: int, by: float) -> Change:
    def change(found: Any) -> None:
        found.x = np.array(found.x)
        found.x[arc] += by

    return change


def set_flow(arc: int, value: float) -> Change:
    def change(found: Any) -> None:
        found.x = np.array(found.x)
        found.x[arc] = value

    return change


def set_dual(node: int, value: float) -> Change:
    def change(found: Any) -> None:
        found.eqlin.marginals = np.array(found.eqlin.marginals)
        found.eqlin.marginals[node] = value

    return change


def set_status(status: int, message: str) -> Change:
    def change(found: Any) -> None:
        found.status, found.message = status, message

    return change


FLOATS = EXAMPLE.with_cost((1.0, 1.0, 3.0))


@pytest.mark.parametrize(
    ("problem", "change", "message"),
    [
        (EXAMPLE, shift_flow(0, 0.5), "a flow of 2.5 on arc 0, not an int"),
        (EXAMPLE, set_flow(1, float("nan")), "a flow of nan on arc 1"),
        (EXAMPLE, set_flow(1, 2.0**60), "below 2[*][*]53"),
        (EXAMPLE, shift_flow(2, -1.0), "violates the problem: node 0: net outflow 2"),
        (
            EXAMPLE,
            set_dual(1, -5.0),
            "duals do not certify the optimum: arc 1, of flow 2",
        ),
        (EXAMPLE, set_dual(1, 2.0**53), "node 1 has the dual 9007199254740992.0"),
        (FLOATS, set_dual(0, float("inf")), "node 0 has the dual inf"),
        (FLOATS, set_dual(1, -5.5), "arc 1, of flow 2, has the reduced cost"),
        (EXAMPLE, set_status(3, "unbounded"), "HiGHS reports an unbounded problem"),
        (EXAMPLE, set_status(4, "odd"), "HiGHS did not solve the problem: odd"),
        (
            EXAMPLE,
            set_status(2, "infeasible"),
            "HiGHS reports an infeasible problem, but a feasible flow exists",
        ),
    ],
)
def test_an_answer_of_highs_that_fails_a_check_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
    problem: FlowProblem,
    change: Change,
    message: str,
) -> None:
    patched(monkeypatch, change)
    with pytest.raises(RuntimeError, match=message):
        solve(problem, method="highs")
