# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""``successive_shortest_paths_csgraph``: the successive shortest paths
whose Dijkstra runs are SciPy's, against the pure-Python
``successive_shortest_paths`` and ``network_simplex``, NetworkX, and an
oracle of its documented rules written here; its domain, the maximum flow
that supports it (``dinic_csgraph``, then ``dinic``), and the checks that
turn an inconsistent answer of SciPy into an error."""

from __future__ import annotations

import heapq
import math
import re
from collections import deque
from typing import Any

import networkx as nx
import numpy as np
import pytest
import scipy
import scipy.sparse.csgraph
from hypothesis import example, given, settings
from hypothesis import strategies as st
from oracles import (
    check_certificate,
    disjoint_cases,
    networkx_oracle,
    problems,
    same_value,
    scipy_engine,
)

from protee import _csgraph
from protee._arrays import array_view
from protee.flow import (
    FlowProblem,
    FlowResult,
    Status,
    disjoint_paths,
    methods,
    prepare,
    solve,
)
from protee.flow._methods import SUPPORT, engine
from protee.flow._normal import normalize, signed_costs
from protee.flow._problem import Sense
from protee.flow.diagnostics import reduced_costs
from protee.graph import Digraph

METHOD = "successive_shortest_paths_csgraph"
TRIANGLE = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
EXAMPLE = FlowProblem(TRIANGLE, upper=(2, 2, 1), cost=(1, 1, 3), supply=(3, 0, -3))
ENGINE = scipy_engine()
# The largest absolute sum S of int costs with 3 S below 2**53.
LARGEST = (2**53 - 1) // 3


def check_exact_optimum(problem: FlowProblem, result: FlowResult) -> None:
    """Feasible int flow, and potentials that prove it optimal, exactly
    (complementary slackness on int costs)."""
    assert result.flow is not None
    assert result.potentials is not None
    assert not problem.violations(result.flow)
    assert all(type(x) is int for x in result.flow)
    assert all(type(p) is int for p in result.potentials)
    assert result.objective == problem.objective(result.flow)
    for a, rc in enumerate(reduced_costs(problem, result.potentials)):
        hi = problem.upper[a]
        if hi is None or result.flow[a] < hi:
            assert rc >= 0, (a, rc)
        if result.flow[a] > problem.lower[a]:
            assert rc <= 0, (a, rc)


def rules(problem: FlowProblem) -> tuple[tuple[int, ...], list[int]] | None:
    """The documented rules of the method, in pure Python, on int costs:
    arcs of negative cost saturated; while supply is left, a full Dijkstra
    from every node with supply left on the reduced costs raised to 0;
    the target of least distance, then of least index; the path of the
    canonical tree (tight edges, fewest edges from a source, then the
    smallest edge index, edge 2a along arc a and 2a + 1 against it); each
    potential lowered by its distance, at most the target's."""
    normal = normalize(problem)
    n, m = normal.n, normal.m
    cap, cost = normal.cap, normal.cost
    y = [cap[a] if cost[a] < 0 else 0 for a in range(m)]
    rest = list(normal.supply)
    for a in range(m):
        rest[normal.tails[a]] -= y[a]
        rest[normal.heads[a]] += y[a]
    pot = [0] * n

    def ends(e: int) -> tuple[int, int]:
        t, h = normal.tails[e >> 1], normal.heads[e >> 1]
        return (h, t) if e & 1 else (t, h)

    while roots := [v for v in range(n) if rest[v] > 0]:
        weight: dict[int, Any] = {}
        for e in range(2 * m):
            a = e >> 1
            if (y[a] > 0) if e & 1 else (y[a] < cap[a]):
                u, v = ends(e)
                c = -cost[a] if e & 1 else cost[a]
                weight[e] = max(c - pot[u] + pot[v], 0)
        out: list[list[int]] = [[] for _ in range(n)]
        for e in weight:
            out[ends(e)[0]].append(e)
        dist: list[float] = [math.inf] * n
        heap: list[tuple[float, int]] = [(0, r) for r in roots]
        for r in roots:
            dist[r] = 0
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for e in out[u]:
                v = ends(e)[1]
                if d + weight[e] < dist[v]:
                    dist[v] = d + weight[e]
                    heapq.heappush(heap, (dist[v], v))
        targets = [v for v in range(n) if rest[v] < 0 and dist[v] < math.inf]
        if not targets:
            return None
        target = min(targets, key=lambda v: (dist[v], v))
        tight = [
            e
            for e in weight
            if dist[ends(e)[0]] + weight[e] == dist[ends(e)[1]] < math.inf
        ]
        depth = dict.fromkeys(roots, 0)
        queue = deque(roots)
        while queue:
            u = queue.popleft()
            for e in tight:
                tail, head = ends(e)
                if tail == u and head not in depth:
                    depth[head] = depth[u] + 1
                    queue.append(head)
        limit = dist[target]
        pot = [p - int(min(d, limit)) for p, d in zip(pot, dist, strict=True)]
        path = []
        v = target
        while v not in roots:
            e = min(
                e
                for e in tight
                if ends(e)[1] == v and depth.get(ends(e)[0]) == depth[v] - 1
            )
            path.append(e)
            v = ends(e)[0]
        delta = min(rest[v], -rest[target])
        for e in path:
            delta = min(delta, y[e >> 1] if e & 1 else cap[e >> 1] - y[e >> 1])
        for e in path:
            y[e >> 1] += -delta if e & 1 else delta
        rest[v] -= delta
        rest[target] += delta
    return normal.flow(y), pot


# --- against the other methods and the oracles --------------------------------


@given(problem=problems())
@settings(max_examples=150)
def test_against_the_pure_methods_and_networkx(problem: FlowProblem) -> None:
    found = solve(problem, method=METHOD)
    pure = solve(problem, method="successive_shortest_paths")
    simplex = solve(problem, method="network_simplex")
    status, value = networkx_oracle(problem)
    assert found.status == pure.status == simplex.status == status
    assert found.engine == ENGINE
    if found.status is Status.OPTIMAL:
        assert found.objective == pure.objective == simplex.objective == value
        check_exact_optimum(problem, found)
        return
    # The certificates come from the orchestration: the same improving
    # cycle, and the same cut (the smallest source side of a minimum cut,
    # whichever Dinic finds it).
    assert found.certificate == pure.certificate
    check_certificate(problem, found)


@given(problem=problems())
@settings(max_examples=150)
def test_the_documented_rules(problem: FlowProblem) -> None:
    # The flow and the potentials are those of the rules, whatever SciPy's
    # choices between ties: they depend on the inputs only.
    found = solve(problem, method=METHOD)
    expected = rules(problem)
    if found.status is Status.OPTIMAL:
        assert expected is not None
        assert (found.flow, list(found.potentials or ())) == expected
    elif found.status is Status.INFEASIBLE:
        assert expected is None


@given(problem=problems(float_costs=True))
@settings(max_examples=100)
def test_float_costs_against_the_pure_method(problem: FlowProblem) -> None:
    found = solve(problem, method=METHOD)
    pure = solve(problem, method="successive_shortest_paths")
    assert found.status == pure.status
    if not found.optimal:
        assert found.certificate == pure.certificate
        return
    assert same_value(found.objective, pure.objective)
    assert found.flow is not None
    assert found.potentials is not None
    assert not problem.violations(found.flow)
    largest = max((abs(c) for c in problem.cost), default=0)
    tol = 1e-9 * (1 + largest) * (problem.graph.n + 2)
    for a, rc in enumerate(reduced_costs(problem, found.potentials)):
        hi = problem.upper[a]
        if hi is None or found.flow[a] < hi:
            assert rc >= -tol
        if found.flow[a] > problem.lower[a]:
            assert rc <= tol


def test_ties_take_the_fewest_edges_then_the_smallest_index() -> None:
    # A direct arc and a path of two arcs, of the same cost: the tree
    # takes the fewest edges, the direct arc, despite its larger index.
    direct = FlowProblem(TRIANGLE, upper=(1, 1, 1), cost=(1, 1, 2), supply=(1, 0, -1))
    assert solve(direct, method=METHOD).flow == (0, 0, 1)
    # Parallel arcs of the same cost: the smallest index.
    two = FlowProblem(
        Digraph.from_arcs(2, [(0, 1), (0, 1)]), upper=(1, 1), supply=(1, -1)
    )
    assert solve(two, method=METHOD).flow == (1, 0)
    # Two sources, two targets at the same distance: node 2 first, from
    # source 0 by the smallest edge; then source 1 serves node 3.
    for arcs, flow in (
        ([(0, 2), (0, 3), (1, 2), (1, 3)], (1, 0, 0, 1)),
        ([(0, 3), (0, 2), (1, 3), (1, 2)], (0, 1, 1, 0)),
    ):
        square = FlowProblem(
            Digraph.from_arcs(4, arcs), upper=(1,) * 4, supply=(1, 1, -1, -1)
        )
        assert solve(square, method=METHOD).flow == flow


def test_counters_and_engine_whatever_the_outcome() -> None:
    optimal = solve(EXAMPLE, method=METHOD)
    assert (optimal.status, optimal.objective, optimal.flow) == (
        Status.OPTIMAL,
        7,
        (2, 2, 1),
    )
    # Two calls to SciPy per augmentation: the distances, then the depths.
    assert dict(optimal.counters) == {"augmentations": 2, "csgraph_calls": 4}
    # Infeasible: one augmentation, then distances that reach no target.
    one = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), upper=(1,), supply=(2, -2))
    infeasible = solve(one, method=METHOD)
    assert infeasible.status is Status.INFEASIBLE
    assert dict(infeasible.counters) == {"augmentations": 1, "csgraph_calls": 3}
    # Unbounded: found before the method runs.
    ring = FlowProblem(Digraph.from_arcs(2, [(0, 1), (1, 0)]), cost=(-1, 0))
    unbounded = solve(ring, method=METHOD)
    assert unbounded.status is Status.UNBOUNDED
    assert dict(unbounded.counters) == {"augmentations": 0, "csgraph_calls": 0}
    for result in (optimal, infeasible, unbounded):
        assert result.engine == ENGINE
    # The engine is outside the fingerprint, the method inside it.
    pure = solve(EXAMPLE, method="successive_shortest_paths")
    assert pure.engine is None
    assert optimal.inputs != pure.inputs
    assert optimal.inputs == solve(EXAMPLE, method=METHOD).inputs


def test_a_prepared_problem_keeps_its_residual_network() -> None:
    prepared = prepare(EXAMPLE, method=METHOD)
    first = prepared.solve()
    residual = prepared._residual  # type: ignore[attr-defined]
    assert residual is not None
    calls: list[tuple[tuple[int, ...] | None, Sense | None]] = [
        ((1, 1, 0), "min"),
        ((1, 2, 0), "max"),
        (None, None),
    ]
    for cost, sense in calls:
        again = prepared.solve(cost, sense)
        problem = EXAMPLE.with_cost(EXAMPLE.cost if cost is None else cost, sense)
        assert again == solve(problem, method=METHOD)
    assert prepared._residual is residual  # type: ignore[attr-defined]
    assert first == solve(EXAMPLE, method=METHOD)


# --- the domain ---------------------------------------------------------------


def test_int_costs_are_exact_up_to_the_domain() -> None:
    two = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    # Costs near 2**50 that differ by one: exact, as are the potentials.
    near = FlowProblem(two, upper=(1, 1), cost=(2**50 + 1, 2**50), supply=(1, -1))
    for sense, flow, value in (("min", (0, 1), 2**50), ("max", (1, 0), 2**50 + 1)):
        found = solve(near.with_cost(near.cost, sense), method=METHOD)  # type: ignore[arg-type]
        assert (found.flow, found.objective) == (flow, value)
        check_exact_optimum(near.with_cost(near.cost, sense), found)  # type: ignore[arg-type]
    # The last costs of the domain, negative ones counted by their absolute
    # value: exact; one more, refused, and the pure method stays exact.
    within = near.with_cost((-1, LARGEST - 1))
    found = solve(within, method=METHOD)
    assert (found.flow, found.objective) == ((1, 0), -1)
    check_exact_optimum(within, found)
    beyond = near.with_cost((-1, LARGEST))
    message = (
        f"the int costs sum to {LARGEST + 1} in absolute value, and 3 times that "
        "reaches 2**53; use successive_shortest_paths, exact on ints of any size"
    )
    with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)):
        solve(beyond, method=METHOD)
    assert isinstance(_csgraph.CsgraphDomainError(), ValueError)
    assert solve(beyond, method="successive_shortest_paths").flow == (1, 0)
    # Checked at each run: the prepared problem stays usable.
    prepared = prepare(within, method=METHOD)
    with pytest.raises(_csgraph.CsgraphDomainError, match="3 times that"):
        prepared.solve(beyond.cost)
    assert prepared.solve().flow == (1, 0)


def test_an_unbounded_problem_is_found_before_the_domain_is_checked() -> None:
    # The improving cycle is found exactly, in pure Python, before the
    # method runs: ints of any size.
    ring = FlowProblem(Digraph.from_arcs(2, [(0, 1), (1, 0)]), cost=(-(10**300), 0))
    found = solve(ring, method=METHOD)
    assert found.status is Status.UNBOUNDED
    check_certificate(ring, found)


def test_floats_and_ints_among_floats() -> None:
    # A float among the costs: every cost is read as a float, each int
    # exactly up to 2**53 in absolute value.
    two = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    mixed = FlowProblem(two, upper=(1, 1), cost=(2**53, 0.5), supply=(1, -1))
    found = solve(mixed, method=METHOD)
    assert (found.flow, found.objective) == ((0, 1), 0.5)
    high = solve(mixed.with_cost(mixed.cost, "max"), method=METHOD)
    assert (high.flow, high.objective) == ((1, 0), 2**53)
    assert _csgraph.costs_refusal([2**53, 0.5]) is None
    assert _csgraph.costs_refusal([-(2**53), 0.5]) is None
    # Beyond, whatever its sign or its position, refused: a float may not
    # hold it. successive_shortest_paths reads it as given.
    for cost in ((2**60, 0.5), (0.5, -(2**53) - 1), (2**70, 0.5)):
        beyond = mixed.with_cost(cost)
        big = next(c for c in cost if isinstance(c, int))
        message = (
            "successive_shortest_paths_csgraph reads costs that hold a float as "
            f"floats, and the int cost of arc {cost.index(big)}, {big}, is beyond "
            "2**53 in absolute value, where floats do not hold every int; use "
            "successive_shortest_paths, which reads the costs as given"
        )
        with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)):
            solve(beyond, method=METHOD)
        assert solve(beyond, method="successive_shortest_paths").optimal
        # Maximized, the refusal names the cost given, not its negation.
        with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)):
            solve(beyond.with_cost(cost, "max"), method=METHOD)
    # An int beyond the float range among floats: refused by the problem
    # itself, for every method.
    with pytest.raises(ValueError, match="an int beyond the float range"):
        mixed.with_cost((10**400, 0.5))


def test_the_domain_of_the_structure() -> None:
    one = Digraph.from_arcs(2, [(0, 1)])
    # The capacities and the absolute supplies sum below 2**62.
    within = FlowProblem(one, upper=(2**62 - 3,), cost=(1,), supply=(1, -1))
    assert solve(within, method=METHOD).flow == (1,)
    beyond = FlowProblem(one, upper=(2**62 - 2,), cost=(1,), supply=(1, -1))
    message = (
        "computes the flow in 64-bit ints: the capacities and the absolute "
        f"supplies, lower bounds removed, sum to {2**62}, at least 2**62; use "
        "successive_shortest_paths, exact on ints of any size"
    )
    with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)):
        solve(beyond, method=METHOD)
    # An arc without upper bound counts for big, the capacity that no
    # optimal flow reaches; checked at the first run, again until it holds.
    free = FlowProblem(one, cost=(1,), supply=(2**61, -(2**61)))
    big = 2**61 + 1
    prepared = prepare(free, method=METHOD)
    for _ in range(2):
        with pytest.raises(
            _csgraph.CsgraphDomainError,
            match=re.escape(f"(an arc without upper bound counting for {big})"),
        ):
            prepared.solve()
    assert solve(free, method="successive_shortest_paths").flow == (2**61,)
    # SciPy indexes the 2 m edges of the residual network in 32 bits.
    assert _csgraph.residual_refusal(2**30, (), (), None) == (
        "successive_shortest_paths_csgraph: the residual network of 1073741824 "
        "arcs has 2147483648 edges, beyond 2**31 - 1, the 32-bit indices of "
        "SciPy; use successive_shortest_paths"
    )
    assert _csgraph.residual_refusal(2**30 - 1, (1,), (0, 0), None) is None


# --- the maximum flow that supports the method ----------------------------------


def test_the_cut_of_infeasibility_follows_the_family_of_the_method() -> None:
    # SciPy's Dinic finds the cut, the same as Dinic in pure Python.
    one = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    short = FlowProblem(one, upper=(5, 2), supply=(4, 0, -4))
    prepared = prepare(short, method=METHOD)
    found = prepared.solve()
    assert found.status is Status.INFEASIBLE
    assert prepared.feasibility().method == "dinic_csgraph"
    assert prepared.feasibility().engine == ENGINE
    assert (
        found.certificate
        == solve(short, method="successive_shortest_paths").certificate
    )
    # Beyond its domain (capacities above 2**31 - 1 between two nodes), the
    # declared fallback: Dinic in pure Python, named by the result.
    wide = FlowProblem(one, upper=(2**40, 2**33), supply=(2**34, 0, -(2**34)))
    prepared = prepare(wide, method=METHOD)
    found = prepared.solve()
    assert found.status is Status.INFEASIBLE
    assert prepared.feasibility().method == "dinic"
    assert prepared.feasibility().engine is None
    check_certificate(wide, found)
    assert (
        found.certificate == solve(wide, method="successive_shortest_paths").certificate
    )


def test_the_support_table_covers_the_closed_registry() -> None:
    # Dinic in pure Python supports the methods in pure Python, SciPy's
    # Dinic those backed by SciPy, whose engine SciPy is.
    pure = {"network_simplex", "cycle_canceling", "successive_shortest_paths"}
    names = [info.name for info in methods("min_cost_flow")]
    assert list(SUPPORT) == names
    for name in names:
        assert SUPPORT[name] == ("dinic" if name in pure else "dinic_csgraph")
        assert engine(name) == (None if name in pure else ENGINE)
    assert SUPPORT[METHOD] == "dinic_csgraph"


# --- the checks of SciPy's answer ---------------------------------------------


def test_wrong_distances_of_scipy_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # Distances at zero everywhere: no tight path reaches the nodes they
    # claim to reach; an error, never a wrong flow.
    real = scipy.sparse.csgraph.dijkstra

    def zero(matrix: Any, **kwargs: Any) -> Any:
        if kwargs.get("unweighted"):
            return real(matrix, **kwargs)
        return np.zeros(matrix.shape[0])

    monkeypatch.setattr(_csgraph, "dijkstra", zero)
    with pytest.raises(RuntimeError, match="do not close on the weights"):
        solve(EXAMPLE, method=METHOD)


def test_a_target_scipy_does_not_reach_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Distances at inf but for the sources: no target reached, the problem
    # would be found infeasible. The distances are checked minimal first.
    real = scipy.sparse.csgraph.dijkstra

    def lost(matrix: Any, **kwargs: Any) -> Any:
        found = real(matrix, **kwargs)
        if not kwargs.get("unweighted"):
            found[found > 0] = math.inf
        return found

    monkeypatch.setattr(_csgraph, "dijkstra", lost)
    with pytest.raises(
        RuntimeError, match=re.escape("SciPy's distances are not minimal: node 1")
    ):
        solve(EXAMPLE, method=METHOD)


def test_the_final_check_reports_a_flow_that_is_not_optimal() -> None:
    view = array_view(TRIANGLE)
    normal = normalize(EXAMPLE)
    network = _csgraph.residual_network(
        3, view.tails, view.heads, normal.cap, normal.supply
    )
    c = np.array(signed_costs(EXAMPLE), dtype=np.int64)
    good_flow = np.array([2, 2, 1], dtype=np.int64)
    good = np.array([0, -2, -3], dtype=np.int64)
    _csgraph.check_optimal(network, c, good_flow, good, 0.0)
    unbalanced = np.array([2, 1, 1], dtype=np.int64)
    with pytest.raises(
        RuntimeError,
        match=re.escape("not give a feasible flow: node 1 sends -1 for a supply of 0"),
    ):
        _csgraph.check_optimal(network, c, unbalanced, good, 0.0)
    # Potentials at zero: arc 0 carries flow at the reduced cost 1 > 0.
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "not give an optimal flow: arc 0 carries 2 of 2 at the reduced cost 1"
        ),
    ):
        _csgraph.check_optimal(network, c, good_flow, np.zeros(3, np.int64), 0.0)
    beyond = np.array([3, 3, 0], dtype=np.int64)
    with pytest.raises(RuntimeError, match="arc 0 carries 3 of 2"):
        _csgraph.check_optimal(network, c, beyond, good, 0.0)


# --- disjoint paths -------------------------------------------------------------


@given(case=disjoint_cases(), disjoint=st.sampled_from(["nodes", "arcs"]))
@example(
    case=(
        Digraph.from_arcs(3, [(0, 1), (0, 1), (1, 2), (1, 2)]),
        [1, 2, 1, 2],
        0,
        2,
        2,
    ),
    disjoint="nodes",
)
@settings(max_examples=100)
def test_disjoint_paths_against_the_pure_method_and_networkx(
    case: tuple[Digraph, list[int], int, int, int], disjoint: Any
) -> None:
    graph, cost, s, t, k = case
    if s == t:
        return
    found = disjoint_paths(graph, cost, s, t, k, disjoint=disjoint, method=METHOD)
    pure = disjoint_paths(
        graph, cost, s, t, k, disjoint=disjoint, method="successive_shortest_paths"
    )
    assert (found.status, found.cost, found.max_paths) == (
        pure.status,
        pure.cost,
        pure.max_paths,
    )
    assert found.certificate == pure.certificate
    assert found.engine == ENGINE
    # SciPy's Dinic counts the paths (Menger), as a maximum flow of NetworkX
    # does: arcs of unit capacity, parallel ones summed; for node-disjoint
    # paths, each node v other than the ends behind an arc (v, "in") ->
    # (v, "out") of capacity 1.
    nxg: Any = nx.DiGraph()
    nxg.add_nodes_from((v, side) for v in range(graph.n) for side in ("in", "out"))
    for v in range(graph.n):
        unit = disjoint == "nodes" and v not in (s, t)
        nxg.add_edge((v, "in"), (v, "out"), **({"capacity": 1} if unit else {}))
    for u, v in graph.arcs():
        if u != v:
            edge = nxg.get_edge_data((u, "out"), (v, "in"))
            if edge is None:
                nxg.add_edge((u, "out"), (v, "in"), capacity=1)
            else:
                edge["capacity"] += 1
    assert found.max_paths == nx.maximum_flow_value(nxg, (s, "out"), (t, "in"))


def test_disjoint_paths_refuse_costs_outside_the_domain() -> None:
    graph = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    with pytest.raises(_csgraph.CsgraphDomainError, match="3 times that"):
        disjoint_paths(graph, [LARGEST, 1], 0, 1, 1, disjoint="arcs", method=METHOD)
    found = disjoint_paths(
        graph, [LARGEST - 1, 1], 0, 1, 2, disjoint="arcs", method=METHOD
    )
    assert (found.paths, found.cost) == (((0,), (1,)), LARGEST)
    assert dict(found.counters) == {
        "augmentations": 2,
        "csgraph_calls": 4,
        "max_flow_csgraph_calls": 2,
        "max_flow_node_pairs": 1,
        "max_flow_reached_nodes": 1,
    }
