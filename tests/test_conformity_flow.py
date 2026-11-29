# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Conformity of the flow methods to the common result model.

Every method of ``protee.flow.methods()``, for every problem of the
module, returns a result built on the common model; its certificate is
verified by a computation independent of the method.
"""

from __future__ import annotations

import itertools
from collections import Counter, deque
from collections.abc import Callable, Sequence
from typing import Any, Literal

import pytest
from assignment_cases import Matrix, check_hall_set, matrices
from conformity import check_core, check_options, check_registry
from hypothesis import example, given, settings
from hypothesis import strategies as st
from oracles import (
    all_flows,
    check_certificate,
    check_cut,
    disjoint_cases,
    free_path,
    networks,
    networkx_oracle,
    problems,
    same_value,
)

from protee import paths
from protee.flow import (
    Assignment,
    DisjointPaths,
    Feasibility,
    FlowProblem,
    FlowResult,
    InfeasibleCut,
    MaxFlowResult,
    Status,
    assignment,
    check_feasibility,
    disjoint_paths,
    max_flow,
    methods,
    prepare,
    solve,
)
from protee.flow.diagnostics import (
    BasisOptimality,
    FlowRanges,
    UnattainableBounds,
    Uniqueness,
    basis_optimality,
    flow_ranges,
    optimum_uniqueness,
    unattainable_bounds,
)
from protee.graph import Digraph
from protee.results import GuaranteeKind, MethodInfo, ResultCore

INFOS = {(info.problem, info.name): info for info in methods()}
MIN_COST = [info.name for info in methods("min_cost_flow")]
MAX_FLOW = [info.name for info in methods("max_flow")]
ASSIGNMENT = [info.name for info in methods("assignment")]
VARIANTS = [
    ("network_simplex", {"pivot_rule": "block_search"}),
    ("network_simplex", {"pivot_rule": "dantzig"}),
    ("cycle_canceling", {}),
    ("successive_shortest_paths", {}),
    ("successive_shortest_paths_csgraph", {}),
    ("highs", {}),
]
TRIANGLE = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
EXAMPLE = FlowProblem(TRIANGLE, upper=(2, 2, 1), cost=(1, 1, 3), supply=(3, 0, -3))
# Two arc-disjoint paths from 0 to 2, both through node 1.
BOTTLENECK = Digraph.from_arcs(3, [(0, 1), (0, 1), (1, 2), (1, 2)])
# The counters of each minimum cost flow method, as FlowResult documents
# them: the same names whatever the outcome.
COUNTERS = {
    "network_simplex": {"pivots", "degenerate_pivots", "bound_flips"},
    "cycle_canceling": {"cycles_canceled", "bellman_ford_runs"},
    "successive_shortest_paths": {"augmentations", "dijkstra_runs"},
    "successive_shortest_paths_csgraph": {"augmentations", "csgraph_calls"},
    "highs": {"lp_solves", "lp_rows", "lp_columns", "lp_nonzeros"},
}
# The minimum cost flow methods backed by SciPy: SciPy is their engine, and
# SciPy's Dinic supports them (their cut of infeasibility, their count of
# disjoint paths); Dinic in pure Python supports the others.
BY_SCIPY = {"successive_shortest_paths_csgraph", "highs"}
FEASIBILITY_COUNTERS = {"feasibility_augmentations", "feasibility_phases"}
# The counters of each assignment method, as Assignment documents them.
ASSIGNMENT_COUNTERS = {
    "jonker_volgenant": {"lsa_calls", "matrix_columns", "dual_passes", "hall_searches"},
    "network_simplex": {"pivots", "degenerate_pivots", "bound_flips", "hall_searches"},
    "greedy": {"greedy_choices", "repairs", "hall_searches"},
}
# The counters of each maximum flow method, as MaxFlowResult documents
# them; the feasibility check reports those of its method.
MAX_FLOW_COUNTERS = {
    "dinic": {"augmentations", "phases"},
    "dinic_csgraph": {"csgraph_calls", "node_pairs", "reached_nodes"},
    "edmonds_karp": {"augmentations", "phases"},
}
TWO_WAYS = Digraph.from_arcs(2, [(0, 1), (1, 0)])
# One arc cannot carry the supply; a cycle of negative cost and no bound.
INFEASIBLE = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), upper=(1,), supply=(2, -2))
UNBOUNDED = FlowProblem(TWO_WAYS, cost=(-1, 0))


def test_registry() -> None:
    check_registry(methods())
    expected = {
        "min_cost_flow": [
            "network_simplex",
            "cycle_canceling",
            "successive_shortest_paths",
            "successive_shortest_paths_csgraph",
            "highs",
        ],
        "max_flow": ["dinic", "dinic_csgraph", "edmonds_karp"],
        "feasibility": ["dinic", "dinic_csgraph", "edmonds_karp"],
        "disjoint_paths": [
            "network_simplex",
            "cycle_canceling",
            "successive_shortest_paths",
            "successive_shortest_paths_csgraph",
            "highs",
        ],
        "assignment": ["jonker_volgenant", "network_simplex", "greedy"],
        "flow_ranges": ["flow_ranges"],
        "unattainable_bounds": ["unattainable_bounds"],
        "optimum_uniqueness": ["optimum_uniqueness"],
        "basis_optimality": ["basis_optimality"],
    }
    found = {problem: [info.name for info in methods(problem)] for problem in expected}
    assert found == expected
    assert methods() == tuple(info for p in expected for info in methods(p))
    # Every method is exact, but the named heuristic of the assignment.
    for info in methods():
        bounded = (info.problem, info.name) == ("assignment", "greedy")
        kind = GuaranteeKind.BOUNDED if bounded else GuaranteeKind.EXACT
        assert info.guarantee.kind is kind, info
    assert [info.warm_start for info in methods("assignment")] == [False, True, False]
    with pytest.raises(ValueError, match="unknown flow problem 'shortest_paths'"):
        methods("shortest_paths")


def test_registry_options_are_keywords_of_their_functions() -> None:
    # The minimum cost flow methods take their options through **options,
    # checked by prepare against the registry.
    functions: dict[str, Callable[..., object]] = {
        "assignment": assignment,
        "disjoint_paths": disjoint_paths,
        "flow_ranges": flow_ranges,
        "unattainable_bounds": unattainable_bounds,
        "basis_optimality": basis_optimality,
    }
    for info in methods():
        if info.problem in functions:
            check_options(info, functions[info.problem])
    assert INFOS["flow_ranges", "flow_ranges"].options == ("method", "at_optimum")
    assert INFOS["unattainable_bounds", "unattainable_bounds"].options == ("method",)
    assert INFOS["basis_optimality", "basis_optimality"].options == ()


def test_counter_names_do_not_depend_on_the_outcome() -> None:
    # Unbounded is found before the method runs, infeasible by the
    # feasibility check (cycle canceling) or by the method: the counters of
    # the method are there all the same, at zero for the work not done.
    for method in MIN_COST:
        for problem in (EXAMPLE, INFEASIBLE, UNBOUNDED):
            result = solve(problem, method=method)
            assert set(result.counters) == COUNTERS[method], (method, result.status)
        assert dict(solve(UNBOUNDED, method=method).counters) == dict.fromkeys(
            COUNTERS[method], 0
        )
        names = {"solves", *COUNTERS[method], *FEASIBILITY_COUNTERS}
        for problem in (EXAMPLE, INFEASIBLE, UNBOUNDED):
            for at_optimum in (False, True):
                ranges = flow_ranges(problem, method=method, at_optimum=at_optimum)
                assert set(ranges.counters) == names, (method, ranges.status)
    cycle = solve(INFEASIBLE, method="cycle_canceling")
    assert cycle.status is Status.INFEASIBLE
    assert dict(cycle.counters) == {"cycles_canceled": 0, "bellman_ford_runs": 0}


# Minimum cost flow


@pytest.mark.parametrize(("method", "options"), VARIANTS)
@given(problem=problems())
@settings(max_examples=60)
def test_every_method_conforms(
    method: str, options: dict[str, str], problem: FlowProblem
) -> None:
    def run() -> FlowResult:
        return solve(problem, method=method, **options)

    result = solve(problem, method=method, **options)
    check_core(result, INFOS["min_cost_flow", method], run)
    assert set(result.counters) == COUNTERS[method]
    if result.status is Status.OPTIMAL:
        assert result.certificate is None
    else:
        check_certificate(problem, result)


@given(problem=problems())
@settings(max_examples=60)
def test_exact_methods_agree(problem: FlowProblem) -> None:
    results = [solve(problem, method=m, **o) for m, o in VARIANTS]
    first = results[0]
    for other in results[1:]:
        assert other.status is first.status
        if first.status is Status.OPTIMAL:
            assert same_value(other.objective, first.objective)


def test_parameters_are_the_effective_options() -> None:
    default = solve(EXAMPLE, method="network_simplex")
    dantzig = solve(EXAMPLE, method="network_simplex", pivot_rule="dantzig")
    assert dict(default.parameters) == {"pivot_rule": "block_search"}
    assert dict(dantzig.parameters) == {"pivot_rule": "dantzig"}
    assert default.inputs != dantzig.inputs
    assert dict(solve(EXAMPLE, method="cycle_canceling").parameters) == {}


def test_fingerprint_follows_the_inputs() -> None:
    p = EXAMPLE
    same = FlowProblem(
        Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)]),
        upper=[2, 2, 1],
        cost=[1, 1, 3],
        supply=[3, 0, -3],
    )
    base = solve(p, method="cycle_canceling")
    assert solve(same, method="cycle_canceling").inputs == base.inputs
    assert solve(p, method="successive_shortest_paths").inputs != base.inputs
    assert solve(p.with_cost((1, 1, 2)), method="cycle_canceling").inputs != (
        base.inputs
    )
    assert solve(p.with_cost(p.cost, "max"), method="cycle_canceling").inputs != (
        base.inputs
    )


def test_prepared_results_carry_the_costs_they_solved() -> None:
    # The same fingerprint: the same question on the same inputs, so the
    # same status and the same optimal value as a cold solve.
    p = EXAMPLE
    for method in MIN_COST:
        prepared = prepare(p, method=method)
        first = prepared.solve()
        second = prepared.solve((1, 1, 0))
        third = prepared.solve((1, 2, 0), "max")
        assert first.inputs != second.inputs
        for warm, costs in ((first, p), (second, p.with_cost((1, 1, 0)))):
            cold = solve(costs, method=method)
            assert warm.inputs == cold.inputs
            assert (warm.status, warm.objective) == (cold.status, cold.objective)
        cold = solve(p.with_cost((1, 2, 0), "max"), method=method)
        assert third.inputs == cold.inputs
        assert (third.status, third.objective) == (cold.status, cold.objective)


def test_a_warm_start_may_find_another_optimum_under_the_same_fingerprint() -> None:
    # The documented limit of the fingerprint (docs/results.md): two
    # parallel arcs of equal cost, so two optimal flows. Solved cold, the
    # flow takes the first arc; after another cost vector, the warm-started
    # tree keeps the second one. The fingerprints, the statuses and the
    # optimal values agree; the flows and the counters do not.
    two = FlowProblem(
        Digraph.from_arcs(2, [(0, 1), (0, 1)]),
        upper=(1, 1),
        cost=(1, 1),
        supply=(1, -1),
    )
    prepared = prepare(two, method="network_simplex")
    first = prepared.solve()
    prepared.solve((5, 1))
    again = prepared.solve((1, 1))
    assert again.inputs == first.inputs == solve(two, method="network_simplex").inputs
    assert (again.status, again.objective) == (first.status, first.objective)
    assert (first.flow, again.flow) == ((1, 0), (0, 1))
    assert dict(first.counters) != dict(again.counters)
    assert again != first


# Maximum flow


def check_minimum_cut(
    graph: Digraph,
    capacity: Sequence[int | None],
    source: int,
    target: int,
    result: MaxFlowResult,
) -> None:
    """The flow is feasible and the cut has its value: both are optimal
    (max-flow min-cut), recomputed from the graph."""
    balance = [0] * graph.n
    for (u, v), x, c in zip(graph.arcs(), result.flow, capacity, strict=True):
        assert 0 <= x <= (x if c is None else c)
        balance[u] += x
        balance[v] -= x
    assert balance[source] == result.value == -balance[target]
    assert all(balance[v] == 0 for v in range(graph.n) if v not in (source, target))
    side = result.source_side
    assert source in side
    assert target not in side
    leaving = [
        c
        for (u, v), c in zip(graph.arcs(), capacity, strict=True)
        if u in side and v not in side
    ]
    assert None not in leaving
    assert sum(c or 0 for c in leaving) == result.value


@pytest.mark.parametrize("method", MAX_FLOW)
@given(case=networks(free=True))
@settings(max_examples=60)
def test_max_flow_conforms(
    method: str, case: tuple[Digraph, list[int | None], int, int]
) -> None:
    graph, capacity, s, t = case
    if s == t:
        return

    def run() -> MaxFlowResult:
        return max_flow(graph, capacity, s, t, method=method)  # type: ignore[arg-type]

    if free_path(graph, capacity, s, t):
        with pytest.raises(ValueError, match="unbounded"):
            run()
        return
    result = run()
    check_core(result, INFOS["max_flow", method], run)
    assert result.status is Status.OPTIMAL
    assert result.certificate is None
    assert dict(result.parameters) == {}
    assert set(result.counters) == MAX_FLOW_COUNTERS[method]
    check_minimum_cut(graph, capacity, s, t, result)
    # The smallest source side of a minimum cut, whatever the method.
    assert (
        result.source_side
        == max_flow(graph, capacity, s, t, method="dinic").source_side
    )


def test_max_flow_fingerprint_and_counters() -> None:
    dinic = max_flow(TRIANGLE, [2, 2, 1], 0, 2, method="dinic")
    again = max_flow(
        Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)]), (2, 2, 1), 0, 2, method="dinic"
    )
    assert again.inputs == dinic.inputs
    karp = max_flow(TRIANGLE, [2, 2, 1], 0, 2, method="edmonds_karp")
    assert karp.inputs != dinic.inputs
    assert max_flow(TRIANGLE, [2, 2, 2], 0, 2, method="dinic").inputs != dinic.inputs
    assert max_flow(TRIANGLE, [2, 2, 1], 0, 1, method="dinic").inputs != dinic.inputs
    assert (dinic.value, karp.value) == (3, 3)
    assert dict(karp.counters) == {"augmentations": 2, "phases": 0}
    assert dinic.counters["phases"] == 2


# Feasibility


@pytest.mark.parametrize("method", MAX_FLOW)
@given(problem=problems())
@settings(max_examples=60)
def test_feasibility_conforms(method: str, problem: FlowProblem) -> None:
    def run() -> Feasibility:
        return check_feasibility(problem, method=method)  # type: ignore[arg-type]

    result = run()
    check_core(result, INFOS["feasibility", method], run)
    assert set(result.counters) == MAX_FLOW_COUNTERS[method]
    assert result.feasible == (result.status is Status.OPTIMAL)
    assert result.cut is result.certificate
    if result.feasible:
        assert result.certificate is None
        assert result.flow is not None
        assert not problem.violations(result.flow)
    else:
        assert result.flow is None
        check_certificate(problem, result)
    zero = problem.with_cost((0,) * problem.graph.m, "min")
    assert (networkx_oracle(zero)[0] == "optimal") == result.feasible


def test_feasibility_fingerprint() -> None:
    dinic = check_feasibility(EXAMPLE, method="dinic")
    again = check_feasibility(
        FlowProblem(TRIANGLE, upper=[2, 2, 1], cost=[1, 1, 3], supply=[3, 0, -3]),
        method="dinic",
    )
    assert again.inputs == dinic.inputs
    assert check_feasibility(EXAMPLE, method="edmonds_karp").inputs != dinic.inputs
    tighter = FlowProblem(TRIANGLE, upper=(1, 1, 1), supply=(3, 0, -3))
    assert check_feasibility(tighter, method="dinic").inputs != dinic.inputs
    assert dinic.inputs != solve(EXAMPLE, method="network_simplex").inputs


def test_feasibility_has_no_default_method() -> None:
    # Objective 2 of AGENTS.md: the caller names the method.
    with pytest.raises(TypeError, match="method"):
        check_feasibility(EXAMPLE)  # type: ignore[call-arg]
    # A prepared problem checks its structure with Dinic, and says so: in
    # pure Python, or by SciPy for a method backed by SciPy.
    for method in MIN_COST:
        counting: Literal["dinic", "dinic_csgraph"] = (
            "dinic_csgraph" if method in BY_SCIPY else "dinic"
        )
        prepared = prepare(EXAMPLE, method=method)
        assert prepared.feasibility().method == counting
        assert prepared.feasibility() == check_feasibility(EXAMPLE, method=counting)


def test_the_guarantee_of_a_method_backed_by_an_engine_states_its_domain() -> None:
    # A method whose results carry an engine (found by running it, not by
    # its name) states its domain in its guarantee: the bound it computes
    # within, and what it refuses beyond (docs/scale.md).
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])

    def call(f: Callable[..., ResultCore], *args: Any, **kw: Any) -> Callable[[], Any]:
        return lambda: f(*args, **kw)

    runs: list[tuple[MethodInfo, Callable[[], ResultCore]]] = []
    for info in methods("min_cost_flow"):
        runs.append((info, call(solve, EXAMPLE, method=info.name)))
    for info in methods("disjoint_paths"):
        runs.append(
            (
                info,
                call(
                    disjoint_paths,
                    g,
                    [1, 1, 1],
                    0,
                    2,
                    1,
                    disjoint="arcs",
                    method=info.name,
                ),
            )
        )
    for info in methods("max_flow"):
        runs.append((info, call(max_flow, g, [1, 1, 1], 0, 2, method=info.name)))
    for info in methods("feasibility"):
        runs.append((info, call(check_feasibility, EXAMPLE, method=info.name)))
    for info in methods("assignment"):
        runs.append((info, call(assignment, [[1, 2]], method=info.name)))
    for info in paths.methods():
        if info.problem == "shortest_paths":
            runs.append((info, call(getattr(paths, info.name), g, [1, 1, 1], 0)))
    backed = set()
    for info, run in runs:
        statement = info.guarantee.statement
        if run().engine is not None:
            backed.add(info.name)
            assert "2**" in statement, (info.problem, info.name, statement)
            assert "refused" in statement, (info.problem, info.name, statement)
        else:
            assert "refused" not in statement, (info.problem, info.name)
    assert backed == {
        "successive_shortest_paths_csgraph",
        "highs",
        "dinic_csgraph",
        "jonker_volgenant",
        "dijkstra_csgraph",
    }


def test_the_engine_is_that_of_the_method_whatever_the_outcome() -> None:
    for method in MIN_COST:
        for problem in (EXAMPLE, INFEASIBLE, UNBOUNDED):
            result = solve(problem, method=method)
            assert (result.engine is None) == (method not in BY_SCIPY)


# Disjoint paths


def unit_network(
    graph: Digraph, source: int, target: int, k: int, disjoint: str
) -> FlowProblem:
    """The flow problem of ``k`` disjoint paths, as the documentation of
    :class:`DisjointPaths` lays it out: entry ``v`` and exit ``n + v`` of
    each node, arc ``m + v`` between them."""
    n = graph.n
    if disjoint == "arcs":
        arcs, size, s, t = list(graph.arcs()), n, source, target
    else:
        arcs = [(n + u, v) for u, v in graph.arcs()] + [(v, n + v) for v in range(n)]
        size, s, t = 2 * n, n + source, target
    supply = [0] * size
    supply[s], supply[t] = k, -k
    return FlowProblem(
        Digraph.from_arcs(size, arcs), upper=(1,) * len(arcs), supply=supply
    )


def separates(
    graph: Digraph, source: int, target: int, arcs: set[int], nodes: set[int]
) -> bool:
    """Whether removing ``arcs`` and ``nodes`` leaves no path from
    ``source`` to ``target``."""
    seen = {source}
    queue = deque((source,))
    while queue:
        u = queue.popleft()
        for a in graph.out_arcs(u):
            v = graph.heads[a]
            if a not in arcs and v not in nodes and v not in seen:
                seen.add(v)
                queue.append(v)
    return target not in seen


@pytest.mark.parametrize("method", MIN_COST)
@given(case=disjoint_cases(), disjoint=st.sampled_from(["nodes", "arcs"]))
@example(case=(TRIANGLE, [1, 1, 3], 0, 2, 2), disjoint="nodes")
@example(case=(TRIANGLE, [1, 1, 3], 0, 2, 3), disjoint="arcs")
@example(case=(BOTTLENECK, [1, 1, 1, 1], 0, 2, 2), disjoint="arcs")
@example(case=(BOTTLENECK, [1, 1, 1, 1], 0, 2, 2), disjoint="nodes")
@settings(max_examples=60)
def test_disjoint_paths_conform(
    method: str, case: tuple[Digraph, list[int], int, int, int], disjoint: str
) -> None:
    graph, cost, s, t, k = case
    if s == t:
        return

    def run() -> DisjointPaths:
        return disjoint_paths(graph, cost, s, t, k, disjoint=disjoint, method=method)  # type: ignore[arg-type]

    result = run()
    check_core(result, INFOS["disjoint_paths", method], run)
    assert dict(result.parameters) == {"disjoint": disjoint}
    counting = "dinic_csgraph" if method in BY_SCIPY else "dinic"
    assert set(result.counters) == {
        *COUNTERS[method],
        *(f"max_flow_{name}" for name in MAX_FLOW_COUNTERS[counting]),
    }
    assert (result.engine is None) == (method not in BY_SCIPY)
    if counting == "dinic":
        assert result.counters["max_flow_augmentations"] == result.max_paths
    if result.status is Status.OPTIMAL:
        assert result.certificate is None
        assert len(result.paths) == k <= result.max_paths
        used = [a for path in result.paths for a in path]
        assert len(used) == len(set(used))
        if disjoint == "nodes":
            inner = [graph.heads[a] for path in result.paths for a in path[:-1]]
            assert len(inner) == len(set(inner))
        assert result.cost == sum(cost[a] for a in used)
        return
    assert result.status is Status.INFEASIBLE
    assert (result.paths, result.cost) == ((), None)
    cut = result.certificate
    assert isinstance(cut, InfeasibleCut)
    check_cut(unit_network(graph, s, t, k, disjoint), cut)
    assert cut.capacity == result.max_paths < k
    m = graph.m
    assert separates(
        graph,
        s,
        t,
        {a for a in cut.out_arcs if a < m},
        {a - m for a in cut.out_arcs if a >= m},
    )


def test_disjoint_paths_fingerprint() -> None:
    def run(k: int, disjoint: Literal["nodes", "arcs"], method: str) -> DisjointPaths:
        return disjoint_paths(
            TRIANGLE, [1, 1, 3], 0, 2, k, disjoint=disjoint, method=method
        )

    base = run(2, "arcs", "network_simplex")
    assert base.status is Status.OPTIMAL
    assert run(2, "arcs", "network_simplex").inputs == base.inputs
    assert run(1, "arcs", "network_simplex").inputs != base.inputs
    assert run(2, "nodes", "network_simplex").inputs != base.inputs
    assert run(2, "arcs", "cycle_canceling").inputs != base.inputs
    assert set(base.counters) == {
        "pivots",
        "degenerate_pivots",
        "bound_flips",
        "max_flow_augmentations",
        "max_flow_phases",
    }


# Assignment


@pytest.mark.parametrize("method", ASSIGNMENT)
@given(case=matrices())
@settings(max_examples=60)
def test_assignment_conforms(
    method: str, case: tuple[Matrix, list[int] | None]
) -> None:
    rows, capacity = case

    def run() -> Assignment:
        return assignment(rows, capacity=capacity, method=method)  # type: ignore[arg-type]

    result = run()
    check_core(result, INFOS["assignment", method], run)
    assert dict(result.parameters) == {}
    assert set(result.counters) == ASSIGNMENT_COUNTERS[method]
    # SciPy is the engine of jonker_volgenant, whatever the outcome.
    assert (result.engine is None) == (method != "jonker_volgenant")
    if result.status is Status.INFEASIBLE:
        check_hall_set(rows, capacity, result.certificate)
        return
    assert result.certificate is None
    exact = INFOS["assignment", method].guarantee.kind is GuaranteeKind.EXACT
    assert result.status is (Status.OPTIMAL if exact else Status.FEASIBLE)
    assert (result.row_duals is not None) == exact


def test_assignment_fingerprint() -> None:
    def run(rows: object, method: str = "network_simplex", **capacity: object) -> str:
        return assignment(rows, method=method, **capacity).inputs  # type: ignore[arg-type]

    base = run([[4, 1, 3], [2, 0, 5]])
    assert run(((4, 1, 3), (2, 0, 5))) == base
    assert run([[4, 1, 3], [2, 0, 5]], capacity=(1, 1, 1)) == base
    assert run([[4, 1, 3], [2, 0, 5]], capacity=(1, 2, 1)) != base
    assert run([[4, 1, 3], [2, 0, 4]]) != base
    others = {run([[4, 1, 3], [2, 0, 5]], method=m) for m in ASSIGNMENT}
    assert len(others) == 3
    # Named after its problem: never the fingerprint of a flow result.
    assert base not in {solve(EXAMPLE, method=m).inputs for m in MIN_COST}


# Diagnostics


@pytest.mark.parametrize("flow_method", MIN_COST)
@given(problem=problems(max_nodes=4, max_arcs=5), at_optimum=st.booleans())
@settings(max_examples=40)
def test_flow_ranges_conform(
    flow_method: str, problem: FlowProblem, at_optimum: bool
) -> None:
    def run() -> FlowRanges:
        return flow_ranges(problem, method=flow_method, at_optimum=at_optimum)

    result = run()
    check_core(result, INFOS["flow_ranges", "flow_ranges"], run)
    assert dict(result.parameters) == {"method": flow_method, "at_optimum": at_optimum}
    # The parameters are the keyword arguments of the call: they replay it.
    assert flow_ranges(problem, **result.parameters) == result  # type: ignore[arg-type]
    # The engine of the flow method, if any.
    assert (result.engine is None) == (flow_method not in BY_SCIPY)
    assert set(result.counters) == {
        "solves",
        *COUNTERS[flow_method],
        *FEASIBILITY_COUNTERS,
    }
    if result.status is not Status.OPTIMAL:
        assert (result.minimum, result.maximum) == (None, None)
        check_certificate(problem, result)
        return
    assert result.certificate is None
    m = problem.graph.m
    assert result.counters["solves"] == 2 * m + at_optimum
    assert result.minimum is not None
    assert result.maximum is not None
    for a in range(m):
        top = result.maximum[a]
        assert problem.lower[a] <= result.minimum[a]
        assert top is None or result.minimum[a] <= top


@given(problem=problems(max_nodes=4, max_arcs=5), at_optimum=st.booleans())
@settings(max_examples=40)
def test_diagnostics_agree_whatever_the_flow_method(
    problem: FlowProblem, at_optimum: bool
) -> None:
    ranges = [flow_ranges(problem, method=m, at_optimum=at_optimum) for m in MIN_COST]
    bounds = [unattainable_bounds(problem, method=m) for m in MIN_COST]
    for other in ranges[1:]:
        assert other.status is ranges[0].status
        assert (other.minimum, other.maximum) == (ranges[0].minimum, ranges[0].maximum)
    for found in bounds[1:]:
        assert (found.status, found.upper, found.lower) == (
            bounds[0].status,
            bounds[0].upper,
            bounds[0].lower,
        )


@pytest.mark.parametrize("flow_method", MIN_COST)
@given(problem=problems(max_nodes=4, max_arcs=5, finite=True, span=2))
@settings(max_examples=40)
def test_unattainable_bounds_conform(flow_method: str, problem: FlowProblem) -> None:
    def run() -> UnattainableBounds:
        return unattainable_bounds(problem, method=flow_method)

    result = run()
    check_core(result, INFOS["unattainable_bounds", "unattainable_bounds"], run)
    assert dict(result.parameters) == {"method": flow_method}
    assert unattainable_bounds(problem, **result.parameters) == result  # type: ignore[arg-type]
    assert result.status is result.ranges.status
    assert dict(result.counters) == dict(result.ranges.counters)
    assert result.engine == result.ranges.engine
    assert (result.engine is None) == (flow_method not in BY_SCIPY)
    flows = all_flows(problem)
    if result.status is not Status.OPTIMAL:
        assert not flows
        check_certificate(problem, result)
        return
    m = problem.graph.m
    upper = tuple(
        a for a in range(m) if all(x[a] < (problem.upper[a] or 0) for x in flows)
    )
    lower = tuple(a for a in range(m) if all(x[a] > problem.lower[a] for x in flows))
    assert (result.upper, result.lower) == (upper, lower)


@pytest.mark.parametrize("flow_method", MIN_COST)
@given(problem=problems(max_nodes=4, max_arcs=5, finite=True, span=2))
@settings(max_examples=40)
def test_optimum_uniqueness_conforms(flow_method: str, problem: FlowProblem) -> None:
    optimum = solve(problem, method=flow_method)
    if not optimum.optimal:
        return

    def run() -> Uniqueness:
        return optimum_uniqueness(problem, optimum)

    result = run()
    check_core(result, INFOS["optimum_uniqueness", "optimum_uniqueness"], run)
    assert result.status is Status.OPTIMAL
    assert result.certificate is None
    assert dict(result.parameters) == {}
    assert set(result.counters) == {"residual_edges", "components"}
    optimal = [
        x for x in all_flows(problem) if problem.objective(x) == optimum.objective
    ]
    assert result.unique == (len(optimal) == 1)
    assert result.unique == (result.direction is None)
    if result.direction is not None:
        assert optimum.flow is not None
        moved = list(optimum.flow)
        for a, sign in result.direction:
            moved[a] += sign
        assert tuple(moved) in optimal


def test_diagnostics_are_methods_of_their_own() -> None:
    g = Digraph.from_arcs(2, [(0, 1), (1, 0)])
    p = FlowProblem(g, lower=(0, 1), upper=(9, 3))
    ranges = flow_ranges(p, method="cycle_canceling", at_optimum=False)
    bounds = unattainable_bounds(p, method="cycle_canceling")
    optimal_ranges = flow_ranges(p, method="cycle_canceling", at_optimum=True)
    optimum = solve(p, method="cycle_canceling")
    unique = optimum_uniqueness(p, optimum)
    assert (ranges.method, bounds.method, unique.method) == (
        "flow_ranges",
        "unattainable_bounds",
        "optimum_uniqueness",
    )
    # Named after the diagnostic, a result never shares the fingerprint of
    # a solve of the same problem by its flow method.
    fingerprints = {r.inputs for r in (ranges, bounds, optimal_ranges, optimum, unique)}
    assert len(fingerprints) == 5
    other = flow_ranges(p, method="network_simplex", at_optimum=False)
    assert other.inputs != ranges.inputs


def test_counters_of_a_diagnostic_add_up_its_solves() -> None:
    g = Digraph.from_arcs(2, [(0, 1), (1, 0)])
    p = FlowProblem(g, lower=(0, 1), upper=(9, 3))
    for at_optimum in (False, True):
        ranges = flow_ranges(p, method="cycle_canceling", at_optimum=at_optimum)
        # Every counter is reported, at zero for the work not done.
        expected: Counter[str] = Counter(
            dict.fromkeys({*COUNTERS["cycle_canceling"], *FEASIBILITY_COUNTERS}, 0)
        )
        if at_optimum:
            expected.update(solve(p, method="cycle_canceling").counters)
        else:
            check = check_feasibility(p, method="dinic")
            expected.update({f"feasibility_{k}": v for k, v in check.counters.items()})
        # Zero costs: every feasible flow is optimal, the face is ``p``.
        prepared = prepare(p.with_cost((0, 0)), method="cycle_canceling")
        for a, sense in itertools.product(range(g.m), ("min", "max")):
            unit = [0] * g.m
            unit[a] = 1
            expected.update(prepared.solve(unit, sense).counters)  # type: ignore[arg-type]
        expected["solves"] = 2 * g.m + at_optimum
        assert dict(ranges.counters) == dict(expected)


def test_uniqueness_counters_and_fingerprint() -> None:
    loop = FlowProblem(Digraph.from_arcs(1, [(0, 0)]), upper=(2,))
    optimum = solve(loop, method="network_simplex")
    found = optimum_uniqueness(loop, optimum)
    assert not found.unique
    assert dict(found.counters) == {"residual_edges": 1, "components": 1}
    # The fingerprint follows the flow and the potentials, not the method
    # that found them.
    other = solve(loop, method="cycle_canceling")
    same = (other.flow, other.potentials) == (optimum.flow, optimum.potentials)
    assert (optimum_uniqueness(loop, other).inputs == found.inputs) == same
    wider = FlowProblem(Digraph.from_arcs(1, [(0, 0)]), upper=(3,))
    widened = solve(wider, method="network_simplex")
    assert optimum_uniqueness(wider, widened).inputs != found.inputs


@given(
    problem=problems(),
    vectors=st.lists(st.lists(st.integers(-4, 6), min_size=9, max_size=9), max_size=4),
    sense=st.sampled_from([None, "min", "max"]),
)
@settings(max_examples=60)
def test_basis_optimality_conforms(
    problem: FlowProblem, vectors: list[list[int]], sense: Literal["min", "max"] | None
) -> None:
    m = problem.graph.m
    costs = [v[:m] for v in vectors]
    if not solve(problem, method="network_simplex").optimal:
        return

    def run() -> BasisOptimality:
        # A prepared problem never solved: solved first, then read.
        prepared = prepare(problem, method="network_simplex")
        return basis_optimality(prepared, costs, sense=sense)

    result = run()
    check_core(result, INFOS["basis_optimality", "basis_optimality"], run)
    assert result.status is Status.OPTIMAL
    assert result.certificate is None
    assert dict(result.parameters) == {}
    assert set(result.counters) == {"vectors", "tree_levels", "priced_arcs"}
    assert result.counters["vectors"] == len(costs)
    for field in (result.optimal, result.breaking, result.objective, result.potentials):
        assert len(field) == len(costs)
    effective = problem.sense if sense is None else sense
    for k, cost in enumerate(costs):
        assert result.optimal[k] == (not result.breaking[k])
        assert (result.objective[k] is None) == (not result.optimal[k])
        assert (result.potentials[k] is None) == (not result.optimal[k])
        vector = problem.with_cost(cost, effective)
        status, value = networkx_oracle(vector)
        if result.optimal[k]:
            assert (status, value) == ("optimal", result.objective[k])


def test_basis_optimality_fingerprint() -> None:
    def run(
        costs: Sequence[Sequence[int]],
        sense: Literal["min", "max"] | None = None,
        problem: FlowProblem = EXAMPLE,
        **options: str,
    ) -> BasisOptimality:
        prepared = prepare(problem, method="network_simplex", **options)
        return basis_optimality(prepared, costs, sense=sense)

    base = run([(1, 1, 3), (1, 1, 1)])
    assert run([[1, 1, 3], [1, 1, 1]]).inputs == base.inputs
    assert run([(1, 1, 3), (1, 1, 1)], "min").inputs == base.inputs
    assert run([(1, 1, 3)]).inputs != base.inputs
    assert run([(1, 1, 3), (1, 1, 1)], "max").inputs != base.inputs
    assert run([(1, 1, 3), (1, 1, 1)], pivot_rule="dantzig").inputs != base.inputs
    other = EXAMPLE.with_cost((1, 2, 3))
    assert run([(1, 1, 3), (1, 1, 1)], problem=other).inputs != base.inputs
    # Named after the diagnostic: never the fingerprint of a solve.
    assert base.inputs != solve(EXAMPLE, method="network_simplex").inputs
    assert dict(base.counters) == {"vectors": 2, "tree_levels": 2, "priced_arcs": 2}
