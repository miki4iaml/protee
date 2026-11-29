# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Minimum and maximum cost flow methods, against independent oracles."""

from __future__ import annotations

import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from oracles import (
    brute_force,
    check_certificate,
    highs_oracle,
    networkx_oracle,
    problems,
    same_value,
)

from protee._csgraph import CsgraphDomainError
from protee.flow import (
    FlowProblem,
    FlowResult,
    InfeasibleCut,
    NegativeCycle,
    Status,
    methods,
    prepare,
    solve,
)
from protee.flow._problem import Sense
from protee.flow.diagnostics import reduced_costs
from protee.graph import Digraph

METHODS = [info.name for info in methods("min_cost_flow")]
OPTIMAL = Status.OPTIMAL
SIMPLEX_RULES = [
    ("network_simplex", {"pivot_rule": rule}) for rule in ("block_search", "dantzig")
]
PURE_VARIANTS = [
    *SIMPLEX_RULES,
    ("cycle_canceling", {}),
    ("successive_shortest_paths", {}),
]
# The methods in pure Python are exact on ints of any size; the methods
# backed by SciPy, on their domain (tests/test_flow_ssp_csgraph.py,
# tests/test_flow_highs.py).
VARIANTS = [
    *PURE_VARIANTS,
    ("successive_shortest_paths_csgraph", {}),
    ("highs", {}),
]


def check_optimal(problem: FlowProblem, result: FlowResult) -> None:
    """Feasible integer flow, value, and complementary slackness."""
    assert result.flow is not None
    assert result.potentials is not None
    assert not problem.violations(result.flow)
    assert all(isinstance(x, int) for x in result.flow)
    assert same_value(result.objective, problem.objective(result.flow))
    tol = (
        1e-6
        * (1 + max((abs(c) for c in problem.cost), default=0))
        * (problem.graph.n + 2)
    )
    for a, rc in enumerate(reduced_costs(problem, result.potentials)):
        hi = problem.upper[a]
        if hi is None or result.flow[a] < hi:
            assert rc >= -tol, f"arc {a} below its upper bound with reduced cost {rc}"
        if result.flow[a] > problem.lower[a]:
            assert rc <= tol, f"arc {a} above its lower bound with reduced cost {rc}"


@pytest.mark.parametrize(("method", "options"), VARIANTS)
@given(problem=problems())
@settings(max_examples=150)
def test_methods_agree_with_networkx(
    method: str, options: dict[str, str], problem: FlowProblem
) -> None:
    result = solve(problem, method=method, **options)
    status, value = networkx_oracle(problem)
    assert result.status == status
    if result.optimal:
        assert same_value(result.objective, value)
        check_optimal(problem, result)
    else:
        check_certificate(problem, result)


# Never highs against itself: highspy is HiGHS, the engine of highs.
@pytest.mark.parametrize("method", [m for m in METHODS if m != "highs"])
@given(problem=problems(float_costs=True))
@settings(max_examples=80)
def test_methods_agree_with_highs_on_float_costs(
    method: str, problem: FlowProblem
) -> None:
    result = solve(problem, method=method)
    status, value = highs_oracle(problem)
    if status == "unbounded":
        assert result.status in (Status.UNBOUNDED, Status.INFEASIBLE)
    else:
        assert result.status == status
    if result.optimal:
        assert same_value(result.objective, value)
        check_optimal(problem, result)


@pytest.mark.parametrize("method", METHODS)
@given(problem=problems(max_nodes=4, max_arcs=6, finite=True, span=2))
@settings(max_examples=60)
def test_methods_agree_with_enumeration(method: str, problem: FlowProblem) -> None:
    result = solve(problem, method=method)
    status, value = brute_force(problem)
    assert result.status == status
    assert same_value(result.objective, value)


@given(
    problem=problems(),
    costs=st.lists(
        st.lists(st.integers(-5, 5), min_size=9, max_size=9), min_size=1, max_size=4
    ),
)
@settings(max_examples=60)
def test_prepared_problem_solves_new_costs_like_fresh_solves(
    problem: FlowProblem, costs: list[list[int]]
) -> None:
    m = problem.graph.m
    for method in METHODS:
        prepared = prepare(problem, method=method)
        for cost in costs:
            again = prepared.solve(cost[:m], "max")
            fresh = solve(problem.with_cost(cost[:m], "max"), method=method)
            assert again.status == fresh.status
            assert same_value(again.objective, fresh.objective)


@pytest.mark.parametrize("method", METHODS)
@given(problem=problems())
@settings(max_examples=30)
def test_counters_are_deterministic(method: str, problem: FlowProblem) -> None:
    first = solve(problem, method=method)
    second = solve(problem, method=method)
    assert dict(first.counters) == dict(second.counters)
    assert first.flow == second.flow


def test_warm_start_saves_pivots() -> None:
    g = Digraph.from_arcs(4, [(0, 1), (1, 3), (0, 2), (2, 3), (1, 2), (3, 0)])
    p = FlowProblem(
        g, upper=(5, 5, 5, 5, 5, 8), cost=(1, 2, 2, 1, 1, 0), lower=(0, 0, 0, 0, 0, 6)
    )
    prepared = prepare(p, method="network_simplex")
    assert prepared.feasibility() is prepared.feasibility()
    assert prepared.feasibility().feasible
    first = prepared.solve()
    same = prepared.solve()
    assert same.counters["pivots"] == 0
    assert same.flow == first.flow


def test_float_tolerance_does_not_grow_with_the_graph() -> None:
    # Two parallel arcs whose costs differ by 1e-6, in a graph of 2000
    # nodes: the artificial big-M cost must not widen the tolerance.
    n = 2000
    g = Digraph.from_arcs(n, [(0, 1), (0, 1)])
    p = FlowProblem(
        g, upper=(1, 1), cost=(1.0, 0.999999), supply=(1, -1) + (0,) * (n - 2)
    )
    for method in METHODS:
        r = solve(p, method=method)
        assert r.flow == (0, 1), method


def test_documented_example() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    p = FlowProblem(g, upper=(2, 2, 1), cost=(1, 1, 3), supply=(3, 0, -3))
    for method in METHODS:
        r = solve(p, method=method)
        assert (r.status, r.objective, r.flow, r.method) == (
            Status.OPTIMAL,
            7,
            (2, 2, 1),
            method,
        )


@pytest.mark.parametrize(("method", "options"), PURE_VARIANTS)
def test_int_costs_are_exact_whatever_their_size(
    method: str, options: dict[str, str]
) -> None:
    # Python ints sum exactly: costs whose float sum would overflow, or
    # beyond the float range, give the exact optimum, with or without
    # upper bounds (the improving cycles are then sought first).
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    for big in (10**308, 10**400):
        for upper in ((1, 1, 1), (None, None, None)):
            p = FlowProblem(g, upper=upper, cost=(big, big, 1), supply=(1, 0, -1))
            low = solve(p, method=method, **options)
            assert (low.status, low.flow, low.objective) == (OPTIMAL, (0, 0, 1), 1)
            high = solve(p.with_cost(p.cost, "max"), method=method, **options)
            assert (high.flow, high.objective) == ((1, 1, 0), 2 * big)
    # Beyond 2**53, where floats round: a cycle that improves by 1, whose
    # cost would round to 0 in floats.
    ring = Digraph.from_arcs(3, [(0, 1), (1, 2), (2, 0)])
    k = 2**53
    p = FlowProblem(ring, upper=(1, 1, 1), cost=(k, k, -1 - 2 * k))
    best = solve(p, method=method, **options)
    assert (best.flow, best.objective) == ((1, 1, 1), -1)


def test_infeasible_cut_names_the_bottleneck() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    p = FlowProblem(g, upper=(5, 2), supply=(4, 0, -4))
    r = solve(p, method="successive_shortest_paths")
    assert r.status is Status.INFEASIBLE
    assert isinstance(r.certificate, InfeasibleCut)
    assert r.certificate.excess == 2
    assert r.certificate.out_arcs == (1,)


def test_unbounded_cycle_without_upper_bounds() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (2, 0)])
    p = FlowProblem(g, cost=(1, 1, 1), sense="max")
    r = solve(p, method="network_simplex")
    assert r.status is Status.UNBOUNDED
    assert isinstance(r.certificate, NegativeCycle)
    assert sorted(r.certificate.arcs) == [0, 1, 2]


def test_infeasibility_wins_over_unboundedness() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 0), (1, 2)])
    p = FlowProblem(g, upper=(None, None, 0), cost=(-1, 0, 0), supply=(1, 0, -1))
    assert solve(p, method="cycle_canceling").status is Status.INFEASIBLE


def test_method_choice_is_explicit() -> None:
    g = Digraph.from_arcs(1, [])
    p = FlowProblem(g)
    with pytest.raises(ValueError, match="unknown flow method"):
        solve(p, method="simplex")
    with pytest.raises(TypeError, match="no option"):
        solve(p, method="cycle_canceling", pivot_rule="dantzig")
    with pytest.raises(ValueError, match="pivot rule"):
        solve(p, method="network_simplex", pivot_rule="bland")
    assert solve(p, method="network_simplex").objective == 0
    with pytest.raises(ValueError, match="unknown flow method"):
        solve(p, method="dinic")  # a maximum flow method
    assert [m.name for m in methods("min_cost_flow")] == [
        "network_simplex",
        "cycle_canceling",
        "successive_shortest_paths",
        "successive_shortest_paths_csgraph",
        "highs",
    ]
    assert methods()[:5] == methods("min_cost_flow")
    assert methods("min_cost_flow")[0].warm_start


LIMIT = r"16 \(n \+ 1\) \(m \+ n\) times the largest absolute cost"


@pytest.mark.parametrize(("method", "options"), VARIANTS)
def test_float_costs_too_large_for_float_sums_are_refused(
    method: str, options: dict[str, str]
) -> None:
    # Float costs whose sums could overflow are refused. A ring of 100
    # arcs at -1e306, without upper bounds, is unbounded. Bellman-Ford's
    # distances reached -inf after two passes, where -inf + w < -inf no
    # longer holds: the improving cycle was hidden, and the problem came
    # out optimal. Such costs are now refused before any solve, as the
    # public bellman_ford refuses such weights.
    ring = Digraph.from_arcs(100, [(v, (v + 1) % 100) for v in range(100)])
    p = FlowProblem(ring, cost=(-1e306,) * 100)
    with pytest.raises(ValueError, match=LIMIT):
        solve(p, method=method, **options)
    with pytest.raises(ValueError, match=LIMIT):
        prepare(p, method=method, **options)
    prepared = prepare(p.with_cost((-1.0,) * 100), method=method, **options)
    assert prepared.solve().status is Status.UNBOUNDED
    with pytest.raises(ValueError, match=LIMIT):
        prepared.solve((-1e306,) * 100)
    # Int costs of the same size are exact: unbounded, with its cycle. highs
    # computes in floats, and refuses them before seeking the cycle.
    exact = p.with_cost((-(10**306),) * 100)
    if method == "highs":
        with pytest.raises(CsgraphDomainError, match="use network_simplex"):
            solve(exact, method=method, **options)
    else:
        found = solve(exact, method=method, **options)
        assert found.status is Status.UNBOUNDED
        check_certificate(exact, found)
        assert isinstance(found.certificate, NegativeCycle)
        assert found.certificate.weight == -(10**308)
    # Just within the limit, the float sums are safe: unbounded, with a
    # valid cycle; just beyond it, refused.
    square = Digraph.from_arcs(4, [(v, (v + 1) % 4) for v in range(4)])
    largest = sys.float_info.max / (16 * 5 * 8)
    within = FlowProblem(square, cost=(-0.99 * largest,) * 4)
    found = solve(within, method=method, **options)
    assert found.status is Status.UNBOUNDED
    check_certificate(within, found)
    with pytest.raises(ValueError, match=LIMIT):
        solve(within.with_cost((-1.01 * largest,) * 4), method=method, **options)


@pytest.mark.parametrize(("method", "options"), VARIANTS)
def test_big_m_of_the_network_simplex_stays_finite(
    method: str, options: dict[str, str]
) -> None:
    # The network simplex gives its artificial arcs the cost (C + 1)(n + 1):
    # with C = 8.5e307, it overflowed to inf, the reduced costs turned NaN,
    # and the flow (1, 0) came out optimal, at 8.5e307 instead of -0.5.
    g = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    p = FlowProblem(g, upper=(1, 1), cost=(8.5e307, -0.5), supply=(1, -1))
    with pytest.raises(ValueError, match=LIMIT):
        solve(p, method=method, **options)
    within = p.with_cost((0.99 * sys.float_info.max / (16 * 3 * 4), -0.5))
    found = solve(within, method=method, **options)
    assert (found.status, found.flow, found.objective) == (OPTIMAL, (0, 1), -0.5)
    assert brute_force(within) == ("optimal", -0.5)
    check_optimal(within, found)


@pytest.mark.parametrize(("method", "options"), VARIANTS)
@given(
    problem=problems(),
    costs=st.lists(
        st.lists(st.integers(-5, 5), min_size=9, max_size=9), min_size=1, max_size=3
    ),
)
@settings(max_examples=40)
def test_the_kernel_of_prepared_solve_finds_what_solve_finds(
    method: str, options: dict[str, str], problem: FlowProblem, costs: list[list[int]]
) -> None:
    # Each new cost vector costs a solve, no result built: Prepared._solve
    # does the work of Prepared.solve without the objective nor the result,
    # with the same statuses, flows, potentials, certificates and counters,
    # warm starts included.
    m = problem.graph.m
    public = prepare(problem, method=method, **options)
    kernel = prepare(problem, method=method, **options)
    calls: list[tuple[list[int] | None, Sense | None]] = [(None, None)]
    calls += [(c[:m], "max" if i % 2 else "min") for i, c in enumerate(costs)]
    calls.append((None, "max"))
    for cost, sense in calls:
        result = public.solve(cost, sense)
        found = kernel._solve(cost, sense)
        assert found.problem.cost == (problem.cost if cost is None else tuple(cost))
        assert found.problem.sense == (sense or problem.sense)
        potentials = None if found.potentials is None else tuple(found.potentials)
        assert (found.status, found.flow, potentials, found.certificate) == (
            result.status,
            result.flow,
            result.potentials,
            result.certificate,
        )
        assert found.counters == dict(result.counters)
