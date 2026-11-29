# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""``dinic_csgraph``: the maximum flow and the feasibility check by SciPy,
against the pure-Python ``dinic`` and ``edmonds_karp`` and NetworkX; the
flow of each arc, the minimum cut, every refusal of the domain, and the
check that turns an inconsistent answer of SciPy into an error."""

from __future__ import annotations

import re
import sysconfig
from collections import deque
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast

import networkx as nx
import numpy as np
import pytest
import scipy
import scipy.sparse.csgraph
from hypothesis import given, settings
from hypothesis import strategies as st
from oracles import check_certificate, free_path, networkx_oracle, problems
from scipy.sparse import csr_array

from protee import _csgraph
from protee.flow import (
    FlowProblem,
    MaxFlowResult,
    Status,
    check_feasibility,
    max_flow,
    methods,
)
from protee.flow._maxflow import MaxFlowMethod
from protee.graph import Digraph

LIMIT = 2**31 - 1
BEYOND = (
    "beyond 2**31 - 1: SciPy's maximum_flow computes in 32-bit ints without "
    "checking them, and returns a zero or a wrong flow beyond, without error; "
    "use dinic, exact on ints of any size"
)
COUNTERS = {"csgraph_calls", "node_pairs", "reached_nodes"}
# Two antiparallel arcs between 1 and 2 at the limit: SciPy's residual
# capacity of 1 -> 2 reaches 2 (2**31 - 1) once 2 -> 1 is saturated, beyond
# 32 bits, and its flow stops at half the maximum.
ANTIPARALLEL = Digraph.from_arcs(
    6, [(0, 2), (2, 1), (1, 3), (0, 4), (4, 1), (1, 2), (2, 5), (5, 3)]
)


# --- independent checks -------------------------------------------------------


def networkx_value(
    graph: Digraph, capacity: Sequence[int | None], s: int, t: int
) -> int:
    """The value of a maximum flow by NetworkX: parallel arcs summed, an
    arc without capacity without the attribute (infinite)."""
    nxg: Any = nx.DiGraph()
    nxg.add_nodes_from(range(graph.n))
    for (u, v), c in zip(graph.arcs(), capacity, strict=True):
        if u == v:
            continue
        old = nxg.get_edge_data(u, v)
        if old is None:
            nxg.add_edge(u, v, **({} if c is None else {"capacity": c}))
        elif "capacity" in old:
            if c is None:
                del old["capacity"]
            else:
                old["capacity"] += c
    return int(nx.maximum_flow_value(nxg, s, t))


def check_flow_and_cut(
    graph: Digraph,
    capacity: Sequence[int | None],
    s: int,
    t: int,
    result: MaxFlowResult,
) -> None:
    """The flow is feasible and has the value; the arcs leaving the source
    side all have a capacity, and sum to the value: both are optimal."""
    balance = [0] * graph.n
    for (u, v), x, c in zip(graph.arcs(), result.flow, capacity, strict=True):
        assert 0 <= x
        assert c is None or x <= c
        balance[u] += x
        balance[v] -= x
    assert balance[s] == result.value == -balance[t]
    assert all(balance[v] == 0 for v in range(graph.n) if v not in (s, t))
    side = result.source_side
    assert s in side
    assert t not in side
    leaving = [
        c
        for (u, v), c in zip(graph.arcs(), capacity, strict=True)
        if u in side and v not in side
    ]
    assert None not in leaving
    assert sum(c or 0 for c in leaving) == result.value


def check_shares(
    graph: Digraph, capacity: Sequence[int | None], stand_in: int, flow: Sequence[int]
) -> None:
    """The flow of a pair of nodes fills its arcs by increasing index, each
    up to its capacity (``stand_in`` for an arc without capacity); a loop
    carries nothing; of two opposite pairs, one carries nothing (the flow
    is net)."""
    pairs: dict[tuple[int, int], list[int]] = {}
    for a, (u, v) in enumerate(graph.arcs()):
        if u == v:
            assert flow[a] == 0
        else:
            pairs.setdefault((u, v), []).append(a)
    carried = {}
    for (u, v), arcs in pairs.items():
        left = carried[u, v] = sum(flow[a] for a in arcs)
        for a in arcs:
            c = capacity[a]
            share = min(stand_in if c is None else c, left)
            assert flow[a] == share, (u, v, arcs)
            left -= share
    for (u, v), total in carried.items():
        assert not (total and carried.get((v, u)))


def stand_in(graph: Digraph, capacity: Sequence[int | None], s: int) -> int:
    """The capacity of the cut around the nodes that the arcs without
    capacity reach from ``s``, in pure Python."""
    reach = {s}
    queue = deque((s,))
    while queue:
        u = queue.popleft()
        for a in graph.out_arcs(u):
            v = graph.heads[a]
            if capacity[a] is None and v not in reach:
                reach.add(v)
                queue.append(v)
    return sum(
        c or 0
        for (u, v), c in zip(graph.arcs(), capacity, strict=True)
        if u in reach and v not in reach
    )


def within_domain(graph: Digraph, capacity: Sequence[int | None], s: int) -> bool:
    """The domain of ``dinic_csgraph``, computed in pure Python: the
    capacities between two nodes, both directions summed, at most
    ``2**31 - 1``, an arc without capacity standing for :func:`stand_in`."""
    bound = stand_in(graph, capacity, s)
    between: dict[frozenset[int], int] = {}
    for (u, v), c in zip(graph.arcs(), capacity, strict=True):
        if u != v:
            key = frozenset((u, v))
            between[key] = between.get(key, 0) + (bound if c is None else c)
    return all(total <= LIMIT for total in between.values())


# --- against dinic, edmonds_karp and NetworkX -----------------------------------


@st.composite
def capacities(draw: st.DrawFn) -> int | None:
    """Mostly small, sometimes none, sometimes near or beyond the limit."""
    kind = draw(st.integers(0, 9))
    if kind < 6:
        return draw(st.integers(0, 6))
    if kind < 8:
        return None
    return draw(st.sampled_from([2**28, 2**30 - 1, 2**30, LIMIT, 2**31, 2**70]))


@st.composite
def multigraph_networks(
    draw: st.DrawFn,
) -> tuple[Digraph, list[int | None], int, int]:
    """Maximum flow instances with parallel arcs, opposite arcs and loops
    forced, arcs without capacity, and capacities near the limit."""
    n = draw(st.integers(2, 7))
    node = st.integers(0, n - 1)
    arcs = draw(st.lists(st.tuples(node, node), max_size=12))
    if arcs:
        arcs += draw(st.lists(st.sampled_from(arcs), max_size=4))
        arcs += [(v, u) for u, v in draw(st.lists(st.sampled_from(arcs), max_size=3))]
    arcs += [(v, v) for v in draw(st.lists(node, max_size=2))]
    capacity = [draw(capacities()) for _ in arcs]
    s = draw(node)
    t = draw(node.filter(lambda v: v != s))
    return Digraph.from_arcs(n, arcs), capacity, s, t


@settings(max_examples=400)
@given(case=multigraph_networks())
def test_dinic_csgraph_against_the_pure_methods_and_networkx(
    case: tuple[Digraph, list[int | None], int, int],
) -> None:
    graph, capacity, s, t = case
    if free_path(graph, capacity, s, t):
        for method in ("dinic", "dinic_csgraph"):
            with pytest.raises(ValueError, match="unbounded: a path of arcs without"):
                max_flow(graph, capacity, s, t, method=method)
        return
    dinic = max_flow(graph, capacity, s, t, method="dinic")
    if not within_domain(graph, capacity, s):
        with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(BEYOND)):
            max_flow(graph, capacity, s, t, method="dinic_csgraph")
        return
    found = max_flow(graph, capacity, s, t, method="dinic_csgraph")
    karp = max_flow(graph, capacity, s, t, method="edmonds_karp")
    assert found.value == dinic.value == karp.value
    assert found.value == networkx_value(graph, capacity, s, t)
    # The smallest source side of a minimum cut: the same for every method.
    assert found.source_side == dinic.source_side == karp.source_side
    check_flow_and_cut(graph, capacity, s, t, found)
    check_shares(graph, capacity, stand_in(graph, capacity, s), found.flow)
    assert set(found.counters) == COUNTERS
    assert found.counters["reached_nodes"] == len(found.source_side)
    assert found.counters["node_pairs"] == len(
        {(u, v) for u, v in graph.arcs() if u != v}
    )
    assert found.counters["csgraph_calls"] == 2 + (None in capacity)


@settings(max_examples=300)
@given(problem=problems(max_nodes=6, max_arcs=10))
def test_feasibility_against_dinic(problem: FlowProblem) -> None:
    found = check_feasibility(problem, method="dinic_csgraph")
    dinic = check_feasibility(problem, method="dinic")
    assert found.status is dinic.status
    # The violated cut is the smallest source side, the same for both.
    assert found.certificate == dinic.certificate
    if found.flow is None:
        check_certificate(problem, found)
    else:
        assert not problem.violations(found.flow)
    zero = problem.with_cost((0,) * problem.graph.m, "min")
    assert (networkx_oracle(zero)[0] == "optimal") == found.feasible
    assert set(found.counters) == COUNTERS
    assert found.engine == f"scipy {scipy.__version__} ({sysconfig.get_platform()})"


# --- written cases ------------------------------------------------------------


def test_parallel_arcs_share_the_flow_by_increasing_index() -> None:
    # Arcs 0 and 1 from 0 to 1 (3 and 4), arc 2 on to 2 (5); a loop at 0.
    g = Digraph.from_arcs(3, [(0, 1), (0, 1), (1, 2), (0, 0)])
    found = max_flow(g, [3, 4, 5, 9], 0, 2, method="dinic_csgraph")
    assert (found.value, found.flow) == (5, (3, 2, 5, 0))
    assert found.source_side == {0, 1}
    assert dict(found.counters) == {
        "csgraph_calls": 2,
        "node_pairs": 2,
        "reached_nodes": 2,
    }
    assert found.engine == f"scipy {scipy.__version__} ({sysconfig.get_platform()})"
    # In the other order, the first arc takes what it can.
    again = max_flow(g, [4, 3, 5, 9], 0, 2, method="dinic_csgraph")
    assert again.flow == (4, 1, 5, 0)


def test_arcs_without_capacity_stand_for_a_finite_cut() -> None:
    # 0 -> 1 has no capacity: it reaches 1, whose arcs out carry 2 and 3.
    g = Digraph.from_arcs(4, [(0, 1), (1, 3), (1, 2), (2, 3), (3, 3)])
    capacity = [None, 2, 3, 1, None]
    found = max_flow(g, capacity, 0, 3, method="dinic_csgraph")
    assert found.value == 3 == max_flow(g, capacity, 0, 3, method="dinic").value
    assert found.flow == (3, 2, 1, 1, 0)
    assert found.source_side == {0, 1, 2}
    assert dict(found.counters) == {
        "csgraph_calls": 3,
        "node_pairs": 4,
        "reached_nodes": 3,
    }
    with pytest.raises(ValueError, match="unbounded: a path of arcs without capacity"):
        max_flow(g, [None, None, 3, 1, 5], 0, 3, method="dinic_csgraph")


def test_the_largest_capacities_are_exact() -> None:
    g = Digraph.from_arcs(4, [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)])
    capacity = [LIMIT, LIMIT, LIMIT, LIMIT, 0]
    found = max_flow(g, capacity, 0, 3, method="dinic_csgraph")
    # The value is beyond 32 bits; each pair stays within.
    assert found.value == 2 * LIMIT
    assert found.flow == (LIMIT, LIMIT, LIMIT, LIMIT, 0)
    # Opposite arcs summing to the limit, and a loop beyond it, are taken.
    g = Digraph.from_arcs(3, [(0, 1), (1, 0), (1, 2), (1, 1)])
    capacity = [2**30, 2**30 - 1, 7, 2**70]
    assert max_flow(g, capacity, 0, 2, method="dinic_csgraph").value == 7


@pytest.mark.parametrize(
    ("arcs", "capacity", "message"),
    [
        (
            [(0, 1)],
            [2**31],
            "between nodes 0 and 1, both directions together, sum to 2147483648",
        ),
        (
            [(0, 1), (0, 1)],
            [2**30, 2**30],
            "nodes 0 and 1, both directions together, sum to 2147483648",
        ),
        (
            [(1, 0), (0, 1)],
            [2**30, 2**30],
            "nodes 0 and 1, both directions together, sum to 2147483648",
        ),
        ([(0, 1), (1, 0)], [LIMIT, LIMIT], f"sum to {2 * LIMIT},"),
        ([(0, 1)], [2**70], f"sum to {2**70},"),
        (
            [(0, 1), (1, 1), (1, 1)],
            [2**64, 2**63, 1],  # a loop is not given to SciPy
            f"between nodes 0 and 1, both directions together, sum to {2**64},",
        ),
        (
            [(0, 2), (2, 1), (2, 1)],
            [None, 2**31, 5],
            (
                f"between nodes 0 and 2, both directions together, sum to {2**31 + 5}, "
                f"the arcs without capacity standing for {2**31 + 5}, the capacity of "
                "the cut around the nodes they reach from the source, beyond"
            ),
        ),
    ],
    ids=[
        "one-arc",
        "parallel",
        "parallel-in-another-order",
        "opposite",
        "beyond-64-bits",
        "beyond-64-bits-with-loops",
        "stand-in",
    ],
)
def test_outside_the_domain(
    arcs: list[tuple[int, int]], capacity: list[int | None], message: str
) -> None:
    g = Digraph.from_arcs(3, arcs)
    with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)) as e:
        max_flow(g, capacity, 0, 1, method="dinic_csgraph")
    assert str(e.value).startswith("dinic_csgraph: the capacities of the arcs between")
    assert str(e.value).endswith(BEYOND)
    assert isinstance(e.value, ValueError)
    # dinic, exact on ints of any size, computes them.
    max_flow(g, capacity, 0, 1, method="dinic")


def test_the_last_example_of_the_domain_is_refused_with_its_exact_sum() -> None:
    # The stand-in is 2**30; the arcs between 0 and 2 sum to it plus 8: in
    # the domain. A larger arc 2 -> 0 takes them beyond.
    g = Digraph.from_arcs(3, [(0, 2), (2, 1), (2, 0), (0, 2)])
    inside = [None, 2**30, 7, 1]
    assert max_flow(g, inside, 0, 1, method="dinic_csgraph").value == 2**30
    outside = [None, 2**30, 2**30, 1]
    with pytest.raises(_csgraph.CsgraphDomainError, match=f"sum to {2**31 + 1},"):
        max_flow(g, outside, 0, 1, method="dinic_csgraph")


def test_the_refusal_names_the_reason_or_nothing() -> None:
    # The domain, as a function that a choice of method can call.
    tails = np.array([0, 1], dtype=np.int64)
    heads = np.array([1, 0], dtype=np.int64)

    def refusal(capacity: list[int | None]) -> str | None:
        return _csgraph.max_flow_refusal(
            _csgraph.flow_network(2, tails, heads, capacity, 0, 1)
        )

    assert refusal([2**30, 2**30 - 1]) is None
    assert refusal([2**30, 2**30]) == (
        "dinic_csgraph: the capacities of the arcs between nodes 0 and 1, both "
        f"directions together, sum to 2147483648, {BEYOND}"
    )
    empty = np.zeros(0, dtype=np.int64)
    assert (
        _csgraph.max_flow_refusal(_csgraph.flow_network(2, empty, empty, [], 0, 1))
        is None
    )


def test_graphs_without_pairs() -> None:
    empty = Digraph.from_arcs(2, [])
    found = max_flow(empty, [], 0, 1, method="dinic_csgraph")
    assert (found.value, found.flow, found.source_side) == (0, (), frozenset({0}))
    assert dict(found.counters) == {
        "csgraph_calls": 2,
        "node_pairs": 0,
        "reached_nodes": 1,
    }
    loops = Digraph.from_arcs(2, [(0, 0), (1, 1)])
    found = max_flow(loops, [None, 3], 0, 1, method="dinic_csgraph")
    assert (found.value, found.flow, found.source_side) == (0, (0, 0), frozenset({0}))
    assert dict(found.counters) == {
        "csgraph_calls": 3,
        "node_pairs": 0,
        "reached_nodes": 1,
    }


def test_the_methods_are_named_and_checked() -> None:
    assert [info.name for info in methods("max_flow")] == [
        "dinic",
        "dinic_csgraph",
        "edmonds_karp",
    ]
    g = Digraph.from_arcs(2, [(0, 1)])
    choices = "choose among ['dinic', 'dinic_csgraph', 'edmonds_karp']"
    with pytest.raises(ValueError, match=re.escape(choices)):
        max_flow(g, [1], 0, 1, method="push_relabel")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=re.escape(choices)):
        check_feasibility(FlowProblem(g), method="push_relabel")  # type: ignore[arg-type]
    # The checks of dinic come first, with the same messages.
    with pytest.raises(ValueError, match="non-negative integer, got -1"):
        max_flow(g, [-1], 0, 1, method="dinic_csgraph")
    with pytest.raises(ValueError, match="distinct"):
        max_flow(g, [1], 0, 0, method="dinic_csgraph")
    with pytest.raises(ValueError, match="expected 1 capacities"):
        max_flow(g, [], 0, 1, method="dinic_csgraph")


@pytest.mark.parametrize("method", ["dinic", "dinic_csgraph", "edmonds_karp"])
def test_numpy_capacities_are_read_as_python_ints(method: MaxFlowMethod) -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    expected = max_flow(g, [2, 2, 1], 0, 2, method=method)
    for capacity in (
        np.array([2, 2, 1]),
        np.array([2, 2, 1], dtype=np.uint8),
        [np.int64(2), 2, np.uint16(1)],
        np.array([2, 2, 1], dtype=object),
    ):
        found = max_flow(g, capacity, 0, 2, method=method)  # type: ignore[arg-type]
        assert found == expected
        assert found.inputs == expected.inputs
        assert all(type(x) is int for x in found.flow)
    unbounded = max_flow(g, [np.int64(2), None, 1], 0, 2, method=method)  # type: ignore[list-item]
    assert unbounded.value == 3
    for wrong in (
        [np.float64(2.0), 2, 1],
        [np.bool_(True), 2, 1],
        [np.int64(-1), 2, 1],
    ):
        with pytest.raises(
            ValueError, match="capacity of arc 0 must be a non-negative"
        ):
            max_flow(g, wrong, 0, 2, method=method)  # type: ignore[arg-type]
    # The feasibility check reads its problem, whose bounds and supplies a
    # FlowProblem reads as Python ints.
    upper, supply = np.array([2, 2, 1]), np.array([3, 0, -3])
    p = FlowProblem(g, upper=upper, supply=supply)  # type: ignore[arg-type]
    assert check_feasibility(p, method=method) == check_feasibility(
        FlowProblem(g, upper=(2, 2, 1), supply=(3, 0, -3)), method=method
    )


def test_fingerprint_and_engine() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    found = max_flow(g, [2, 2, 1], 0, 2, method="dinic_csgraph")
    dinic = max_flow(g, [2, 2, 1], 0, 2, method="dinic")
    assert found.inputs != dinic.inputs
    assert found.inputs == max_flow(g, (2, 2, 1), 0, 2, method="dinic_csgraph").inputs
    assert (found.value, found.flow, found.source_side) == (
        dinic.value,
        dinic.flow,
        dinic.source_side,
    )
    assert dinic.engine is None
    p = FlowProblem(g, upper=(2, 2, 1), supply=(3, 0, -3))
    assert check_feasibility(p, method="dinic").engine is None
    feasible = check_feasibility(p, method="dinic_csgraph")
    assert (
        feasible.engine
        == found.engine
        == f"scipy {scipy.__version__} ({sysconfig.get_platform()})"
    )
    assert feasible.inputs != check_feasibility(p, method="dinic").inputs


def test_the_network_holds_fewer_than_2_31_nodes() -> None:
    empty = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError, match="fewer than 2\\*\\*31 nodes, got 2147483648"):
        _csgraph.flow_network(2**31, empty, empty, [], 0, 1)


# --- the check of SciPy's answer ---------------------------------------------


def test_beyond_the_domain_scipy_errs_and_the_check_reports_it() -> None:
    # Why the domain sums both directions: on ANTIPARALLEL, at the limit,
    # SciPy's flow stops at the limit instead of twice it (scipy#26888).
    # The kernel called beyond its domain reports it, never a wrong result;
    # a SciPy without the overflow returns the right flow, which the check
    # accepts. The refusal does not depend on SciPy.
    capacity: list[int | None] = [LIMIT] * 8
    assert max_flow(ANTIPARALLEL, capacity, 0, 3, method="dinic").value == 2 * LIMIT
    view_tails = np.array(ANTIPARALLEL.tails, dtype=np.int64)
    view_heads = np.array(ANTIPARALLEL.heads, dtype=np.int64)
    network = _csgraph.flow_network(6, view_tails, view_heads, capacity, 0, 3)
    assert _csgraph.max_flow_refusal(network) is not None
    outcome: _csgraph.MaxFlow | str
    try:
        outcome = _csgraph.max_flow_arrays(network)
    except RuntimeError as error:
        outcome = str(error)
    if isinstance(outcome, str):
        assert outcome.startswith("SciPy's maximum flow is not consistent")
    else:
        assert outcome.value == 2 * LIMIT
        fixed = SimpleNamespace(
            value=outcome.value, flow=outcome.flow, source_side=outcome.side
        )
        check_flow_and_cut(ANTIPARALLEL, capacity, 0, 3, cast(MaxFlowResult, fixed))
    # Half the limit on each arc is in the domain, and exact.
    half: list[int | None] = [LIMIT // 2] * 8
    found = max_flow(ANTIPARALLEL, half, 0, 3, method="dinic_csgraph")
    assert found.value == 2 * (LIMIT // 2)
    check_flow_and_cut(ANTIPARALLEL, half, 0, 3, found)


def wrong_flow(
    monkeypatch: pytest.MonkeyPatch, *, value: int | None = None, zero: bool = False
) -> None:
    """Replace SciPy's maximum flow by one whose value or flow is wrong."""

    def wrong(matrix: Any, source: int, target: int, **kwargs: Any) -> Any:
        found = scipy.sparse.csgraph.maximum_flow(matrix, source, target, **kwargs)
        flow = found.flow
        if zero:
            flow = csr_array(matrix.shape, dtype=np.int32)
        return SimpleNamespace(
            flow_value=found.flow_value if value is None else np.int64(value),
            flow=flow,
        )

    monkeypatch.setattr(_csgraph, "maximum_flow", wrong)


@pytest.mark.parametrize(
    ("value", "zero", "message"),
    [
        (
            0,
            True,
            "value 0, flow out of the source 0, conserved True, target on the source side True, cut 0",
        ),
        (None, True, "value 3, flow out of the source 0, conserved False"),
        (4, False, "value 4, flow out of the source 3, conserved False"),
    ],
    ids=["zero-flow-without-error", "zero-flow-of-value-3", "value-beyond-the-flow"],
)
def test_an_inconsistent_answer_of_scipy_is_reported(
    monkeypatch: pytest.MonkeyPatch, value: int | None, zero: bool, message: str
) -> None:
    wrong_flow(monkeypatch, value=value, zero=zero)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(RuntimeError, match=re.escape(message)):
        max_flow(g, [2, 2, 1], 0, 2, method="dinic_csgraph")
    p = FlowProblem(g, upper=(2, 2, 1), supply=(3, 0, -3))
    with pytest.raises(RuntimeError, match="SciPy's maximum flow is not consistent"):
        check_feasibility(p, method="dinic_csgraph")


def test_a_cut_beyond_the_value_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # A flow conserved, of SciPy's value, but not maximum: its residual
    # network reaches the target.
    def short(matrix: Any, source: int, target: int, **kwargs: Any) -> Any:
        found = scipy.sparse.csgraph.maximum_flow(matrix, source, target, **kwargs)
        flow = found.flow.toarray()
        flow[0, 2] = flow[2, 0] = 0  # the direct arc 0 -> 2 is left empty
        return SimpleNamespace(flow_value=np.int64(2), flow=csr_array(flow))

    monkeypatch.setattr(_csgraph, "maximum_flow", short)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(
        RuntimeError,
        match="value 2, flow out of the source 2, conserved True, target on the source side True",
    ):
        max_flow(g, [2, 2, 1], 0, 2, method="dinic_csgraph")


# --- feasibility --------------------------------------------------------------


def test_feasibility_with_bounds_and_free_arcs() -> None:
    g = Digraph.from_arcs(4, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 3), (1, 0)])
    p = FlowProblem(
        g,
        lower=(1, 0, 0, 2, 0, 0),
        upper=(2, None, 1, None, 4, 1),
        supply=(3, 0, 0, -3),
    )
    found = check_feasibility(p, method="dinic_csgraph")
    assert found.feasible
    assert found.flow is not None
    assert not p.violations(found.flow)
    assert found.flow[4] == 0  # the loop carries its lower bound
    # Once the lower bounds are removed, supplies 2 at node 0 and 1 at node
    # 1, demands 2 at node 2 and 1 at node 3: 4 arcs from the super-source
    # or to the super-sink, and 5 pairs of the problem's arcs.
    assert dict(found.counters) == {
        "csgraph_calls": 3,
        "node_pairs": 9,
        "reached_nodes": 1,
    }
    tight = FlowProblem(
        g, lower=(1, 0, 0, 2, 0, 0), upper=(1, 0, 1, None, 4, 0), supply=(3, 0, 0, -3)
    )
    refused = check_feasibility(tight, method="dinic_csgraph")
    assert refused.status is Status.INFEASIBLE
    assert refused.certificate == check_feasibility(tight, method="dinic").certificate
    check_certificate(tight, refused)


@pytest.mark.parametrize(
    ("arcs", "lower", "upper", "supply", "message"),
    [
        (
            [(0, 1), (0, 2)],
            (0, 0),
            (2**30, 2**30),
            (2**31, -(2**30), -(2**30)),
            "node 0 has a supply of 2147483648 once the lower bounds are removed",
        ),
        (
            [(0, 2), (1, 2)],
            (0, 0),
            (2**30, 2**30),
            (2**30, 2**30, -(2**31)),
            "node 2 has a demand of 2147483648 once the lower bounds are removed",
        ),
        (
            [(0, 1)],
            (2**31,),
            (2**31 + 5,),
            (0, 0),
            "node 0 has a demand of 2147483648 once the lower bounds are removed",
        ),
        (
            [(0, 1), (1, 0)],
            (0, 1),
            (2**31, 6),
            (0, 0),
            (
                "the upper minus lower bounds of the arcs between nodes 0 and 1, both "
                f"directions together, sum to {2**31 + 5}, beyond"
            ),
        ),
        (
            [(0, 2), (2, 3), (1, 3)],
            (0, 0, 0),
            (None, 2**30, 2**30),
            (2**30, 2**30, -(2**30), -(2**30)),
            (
                "the upper minus lower bounds of the arcs between nodes 0 and 2, both "
                "directions together, sum to 2147483648, the arcs without upper bound "
                "standing for 2147483648, the total supply once the lower bounds are "
                "removed, beyond"
            ),
        ),
    ],
    ids=["supply", "demand", "lower-bound", "bounds", "total-supply"],
)
def test_feasibility_outside_the_domain(
    arcs: list[tuple[int, int]],
    lower: tuple[int, ...],
    upper: tuple[int | None, ...],
    supply: tuple[int, ...],
    message: str,
) -> None:
    p = FlowProblem(
        Digraph.from_arcs(len(supply), arcs), lower=lower, upper=upper, supply=supply
    )
    with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)) as e:
        check_feasibility(p, method="dinic_csgraph")
    assert str(e.value).startswith("dinic_csgraph: ")
    assert str(e.value).endswith(BEYOND)
    check_feasibility(p, method="dinic")


def test_feasibility_refusal_names_the_reason_or_nothing() -> None:
    tails = np.array([0, 2], dtype=np.int64)
    heads = np.array([1, 1], dtype=np.int64)
    network = _csgraph.flow_network(4, tails, heads, [5, 9], 2, 3)
    assert _csgraph.feasibility_refusal(network, 2) is None
