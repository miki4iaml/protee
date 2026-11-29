# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Maximum flow: Edmonds-Karp and Dinic on a residual network, and Dinic
by SciPy (``dinic_csgraph``)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from protee._numbers import python_numbers
from protee.flow._problem import _is_int
from protee.flow._registry import MAX_FLOW
from protee.graph import Digraph
from protee.results import ResultCore, Status

type MaxFlowMethod = Literal["dinic", "dinic_csgraph", "edmonds_karp"]


class Residual:
    """Residual network: edge ``e`` and its reverse ``e ^ 1``."""

    __slots__ = ("adj", "cap", "head")

    def __init__(self, n: int) -> None:
        self.head: list[int] = []
        self.cap: list[int] = []
        self.adj: list[list[int]] = [[] for _ in range(n)]

    def add(self, u: int, v: int, capacity: int) -> int:
        """Add arc ``u -> v``; return the index of its forward edge."""
        e = len(self.head)
        self.head += (v, u)
        self.cap += (capacity, 0)
        self.adj[u].append(e)
        self.adj[v].append(e + 1)
        return e

    def reachable(self, s: int) -> list[bool]:
        """Nodes reachable from ``s`` through edges of positive capacity."""
        seen = [False] * len(self.adj)
        seen[s] = True
        queue = deque((s,))
        while queue:
            u = queue.popleft()
            for e in self.adj[u]:
                v = self.head[e]
                if self.cap[e] > 0 and not seen[v]:
                    seen[v] = True
                    queue.append(v)
        return seen


def edmonds_karp(net: Residual, s: int, t: int, counters: dict[str, int]) -> int:
    """Augment along shortest paths (BFS) until none is left."""
    value = 0
    n = len(net.adj)
    while True:
        parent = [-1] * n
        parent[s] = -2
        queue = deque((s,))
        while queue and parent[t] == -1:
            u = queue.popleft()
            for e in net.adj[u]:
                v = net.head[e]
                if net.cap[e] > 0 and parent[v] == -1:
                    parent[v] = e
                    queue.append(v)
        if parent[t] == -1:
            return value
        delta = None
        v = t
        while v != s:
            e = parent[v]
            delta = net.cap[e] if delta is None else min(delta, net.cap[e])
            v = net.head[e ^ 1]
        assert delta is not None
        v = t
        while v != s:
            e = parent[v]
            net.cap[e] -= delta
            net.cap[e ^ 1] += delta
            v = net.head[e ^ 1]
        value += delta
        counters["augmentations"] += 1


def dinic(net: Residual, s: int, t: int, counters: dict[str, int]) -> int:
    """Blocking flows on the level graph (Dinic), iterative search."""
    value = 0
    n = len(net.adj)
    while True:
        level = [-1] * n
        level[s] = 0
        queue = deque((s,))
        while queue:
            u = queue.popleft()
            for e in net.adj[u]:
                v = net.head[e]
                if net.cap[e] > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        if level[t] < 0:
            return value
        counters["phases"] += 1
        pointer = [0] * n
        path: list[int] = []
        u = s
        while True:
            if u == t:
                delta = min(net.cap[e] for e in path)
                for e in path:
                    net.cap[e] -= delta
                    net.cap[e ^ 1] += delta
                value += delta
                counters["augmentations"] += 1
                first = next(i for i, e in enumerate(path) if net.cap[e] == 0)
                del path[first:]
                u = s if not path else net.head[path[-1]]
                continue
            adj = net.adj[u]
            while pointer[u] < len(adj):
                e = adj[pointer[u]]
                if net.cap[e] > 0 and level[net.head[e]] == level[u] + 1:
                    break
                pointer[u] += 1
            if pointer[u] < len(adj):
                e = adj[pointer[u]]
                path.append(e)
                u = net.head[e]
                continue
            if u == s:
                break
            level[u] = -1
            e = path.pop()
            u = net.head[e ^ 1]
            pointer[u] += 1


ALGORITHMS: dict[str, Callable[[Residual, int, int, dict[str, int]], int]] = {
    "dinic": dinic,
    "edmonds_karp": edmonds_karp,
}


def run(net: Residual, s: int, t: int, method: str) -> tuple[int, dict[str, int]]:
    """Run a named maximum flow method in pure Python on ``net``."""
    if method not in ALGORITHMS:
        raise ValueError(
            f"unknown maximum flow method {method!r}; choose among {sorted(MAX_FLOW)}"
        )
    counters = {"augmentations": 0, "phases": 0}
    return ALGORITHMS[method](net, s, t, counters), counters


def engine(method: str) -> str | None:
    """The external engine of the maximum flow ``method``, its version,
    the operating system and the processor architecture; ``None`` for a
    method in pure Python."""
    if method != "dinic_csgraph":
        return None
    from protee._csgraph import ENGINE

    return ENGINE


def supported[T](run: Callable[[MaxFlowMethod], T], method: MaxFlowMethod) -> T:
    """``run(method)``, a maximum flow that supports a minimum cost flow
    method (its cut of infeasibility, its count of disjoint paths).

    For ``dinic_csgraph``, the declared fallback: ``run("dinic")`` when the
    numbers are outside its domain (``CsgraphDomainError``), ``dinic``
    being exact on ints of any size. The result of ``run`` names the
    method that ran (``Feasibility.method``) or its counters do.
    """
    if method != "dinic_csgraph":
        return run(method)
    from protee._csgraph import CsgraphDomainError

    try:
        return run(method)
    except CsgraphDomainError:
        return run("dinic")


@dataclass(frozen=True, slots=True, kw_only=True)
class MaxFlowResult(ResultCore):
    """Maximum flow and minimum cut.

    On top of the fields of :class:`~protee.results.ResultCore` (status,
    always ``optimal``; method, ``"dinic"``, ``"dinic_csgraph"`` or
    ``"edmonds_karp"``; guarantee, parameters, counters, version, engine
    and the fingerprint of the inputs):

    Attributes
    ----------
    value : int
        Value of the maximum flow.
    flow : tuple of int
        Flow on each arc.
    source_side : frozenset of int
        Nodes reachable from the source in the final residual network: the
        arcs leaving this set form a minimum cut, whose capacity equals
        ``value`` (the dual certificate of optimality). The same set for
        every maximum flow (the smallest source side of a minimum cut), so
        the same for every method.

    Notes
    -----
    ``counters``: ``augmentations`` (augmenting paths) and ``phases``
    (level graphs of Dinic, zero for Edmonds-Karp), for ``dinic`` and
    ``edmonds_karp``. For ``dinic_csgraph``, the work of protee around
    SciPy, not comparable with those: ``csgraph_calls`` (calls to SciPy:
    the maximum flow, the search of the source side, and, when some arcs
    have no capacity, the search of the nodes they reach from the source),
    ``node_pairs`` (the entries of the matrix of capacities given to
    SciPy: ordered pairs of distinct nodes joined by an arc) and
    ``reached_nodes`` (the nodes of ``source_side``). ``inputs`` covers
    the graph, the capacities, the source and the target; ``engine``
    (SciPy, its version, the operating system and the processor
    architecture, for ``dinic_csgraph``) is outside it.
    """

    value: int
    flow: tuple[int, ...]
    source_side: frozenset[int]


def _by_csgraph(
    graph: Digraph, capacity: Sequence[int | None], source: int, target: int
) -> tuple[int, tuple[int, ...], frozenset[int], dict[str, int]]:
    """The kernel of :func:`_max_flow` for ``dinic_csgraph``."""
    from protee import _csgraph
    from protee._arrays import array_view

    view = array_view(graph)
    network = _csgraph.flow_network(
        graph.n, view.tails, view.heads, capacity, source, target
    )
    refusal = _csgraph.max_flow_refusal(network)
    if refusal is not None:
        raise _csgraph.CsgraphDomainError(refusal)
    run = _csgraph.max_flow_arrays(network)
    return run.value, tuple(run.flow), run.side, run.counters


def _max_flow(
    graph: Digraph,
    capacity: Sequence[int | None],
    source: int,
    target: int,
    method: str,
) -> tuple[int, tuple[int, ...], frozenset[int], dict[str, int]]:
    """Value, flow, source side of a minimum cut and counters: the kernel of
    :func:`max_flow`, for the callers of the package. NumPy capacities are
    read as the Python numbers of the same values."""
    capacity = python_numbers(capacity)
    if len(capacity) != graph.m:
        raise ValueError(f"expected {graph.m} capacities, got {len(capacity)}")
    if source == target or not (0 <= source < graph.n and 0 <= target < graph.n):
        raise ValueError("source and target must be two distinct nodes")
    finite = 0
    for a, c in enumerate(capacity):
        if c is not None:
            if not _is_int(c) or c < 0:
                raise ValueError(
                    f"capacity of arc {a} must be a non-negative integer, got {c!r}"
                )
            finite += c
    if method == "dinic_csgraph":
        return _by_csgraph(graph, capacity, source, target)
    big = finite + 1
    net = Residual(graph.n)
    edges = [
        net.add(t, h, big if c is None else c)
        for (t, h), c in zip(graph.arcs(), capacity, strict=True)
    ]
    value, counters = run(net, source, target, method)
    if value >= big:
        raise ValueError(
            "unbounded: a path of arcs without capacity joins the source to the target"
        )
    flow = tuple(net.cap[e ^ 1] for e in edges)
    side = net.reachable(source)
    return value, flow, frozenset(v for v in range(graph.n) if side[v]), counters


def max_flow(
    graph: Digraph,
    capacity: Sequence[int | None],
    source: int,
    target: int,
    *,
    method: MaxFlowMethod,
) -> MaxFlowResult:
    """Maximum flow from ``source`` to ``target``.

    Parameters
    ----------
    graph : Digraph
    capacity : sequence of int or None
        Non-negative integer capacities; ``None`` means unbounded. A NumPy
        array, or NumPy integers in a sequence, are read as the Python ints
        of the same values.
    source, target : int
        Distinct nodes.
    method : {"dinic", "dinic_csgraph", "edmonds_karp"}
        Dinic's blocking flows, :math:`O(n^2 m)`, in pure Python or by
        SciPy (``dinic_csgraph``, see Notes), or Edmonds-Karp's shortest
        augmenting paths, :math:`O(n m^2)`.

    Returns
    -------
    MaxFlowResult
        Status ``optimal``, with the flow and a minimum cut.

    Raises
    ------
    ValueError
        If the method is unknown, a capacity is negative, the nodes are not
        distinct, or a path of unbounded arcs joins the source to the
        target. For ``dinic_csgraph``, capacities outside its domain (see
        Notes), which ``dinic`` computes exactly: the message names the
        first pair of nodes beyond it, its sum, and points to ``dinic``.

    Notes
    -----
    **dinic_csgraph.** SciPy (``scipy.sparse.csgraph.maximum_flow``,
    compiled) solves the flow on the pairs of nodes, the capacities of
    parallel arcs summed; protee shares the flow of each pair among its
    arcs by increasing index, each up to its capacity (a loop carries
    nothing), recomputes the source side on the residual network, and
    checks that the flow is conserved and that the cut has its value: a
    ``RuntimeError`` would report an inconsistent answer of SciPy, never a
    wrong result.

    *Domain.* SciPy casts the capacities to 32-bit ints without a check
    and computes the residual capacities in them: beyond ``2**31 - 1`` it
    returns a zero or a wrong flow, without error. Between two nodes, the
    capacities of the arcs in both directions must therefore sum to at
    most ``2**31 - 1`` (the residual capacity of one direction reaches that
    sum). An arc without capacity stands for the capacity of the cut around
    the nodes that such arcs reach from the source, which bounds the value
    and changes no minimum cut.

    *Determinism.* ``value`` and ``source_side`` depend on the inputs
    only; ``flow`` on SciPy's choice of a maximum flow among several, the
    same with the same installation of SciPy, whose version, operating
    system and processor architecture ``engine`` names, outside ``inputs``.

    The array view of the graph is built at the first call, and kept in
    the graph for the next ones.
    """
    capacity = python_numbers(capacity)
    value, flow, side, counters = _max_flow(graph, capacity, source, target, method)
    return MaxFlowResult(
        status=Status.OPTIMAL,
        method=method,
        guarantee=MAX_FLOW[method].guarantee,
        counters=counters,
        engine=engine(method),
        value=value,
        flow=flow,
        source_side=side,
        _sources=(graph, tuple(capacity), source, target),
    )
