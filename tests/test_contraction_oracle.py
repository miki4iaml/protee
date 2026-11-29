# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The contraction of degree-2 paths against an independent oracle.

The oracle restates the rule of protee on a NetworkX multigraph, without
protee's code:

1. **Interior node.** A node is interior when it is not protected, has no
   loop, and, in ``"series"`` mode, one arc in and one arc out; in
   ``"two_way"`` mode, exactly two neighbors ``x`` and ``y``, at most one
   arc in each direction between the node and each neighbor, and every arc
   in continued: an arc from ``x`` if and only if an arc to ``y``, an arc
   from ``y`` if and only if an arc to ``x``. Every other node is a branch
   vertex.
2. **Continuation.** Each arc into an interior node is followed by the arc
   out of it (``"series"``), or by the arc out of it towards the other
   neighbor (``"two_way"``).
3. **Paths.** The weak components of the continuation graph, whose nodes
   are the arcs, are the contracted arcs: a path in order, or a cycle of
   interior nodes, cut at its smallest node. The kept nodes are the branch
   vertices and these cut nodes, each the end of a loop.

The properties check, in both modes and with protected nodes, the interior
nodes, the paths, the kept nodes and the counts of nodes and arcs;
maximality relative to the graph given; and what a second contraction
finds: nothing in ``"series"`` mode, possibly more in ``"two_way"`` mode.

The explicit cases isolate four ways in which protee's count can differ
from that of another contraction rule on the same graph: H1 loops, H2
mixed one-way and two-way chains, H3 dead ends and U-turns, H4 a second
``"two_way"`` contraction. Each says in which direction it moves protee's
count away from a rule that contracts every node with two neighbors,
applied until nothing changes.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from typing import Literal, NamedTuple

import networkx as nx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from oracles import balanced

from protee import structure, transforms
from protee.flow import FlowProblem
from protee.graph import Digraph

type Mode = Literal["series", "two_way"]
MODES: tuple[Mode, ...] = ("series", "two_way")


def two(u: int, v: int) -> list[tuple[int, int]]:
    """A two-way link: the arcs ``u -> v`` and ``v -> u``."""
    return [(u, v), (v, u)]


# The smallest case of H4: a one-way path 0 -> 2 -> 1 beside the opposite
# arc 1 -> 0, between the junctions 0 and 1.
H4_SMALLEST = Digraph.from_arcs(5, [(0, 2), (2, 1), (1, 0), *two(0, 3), *two(1, 4)])


class Contracted(NamedTuple):
    """What the oracle expects of a contraction."""

    interior: frozenset[int]
    cut: frozenset[int]
    paths: tuple[tuple[int, ...], ...]
    nodes: tuple[int, ...]
    arcs: tuple[tuple[int, int], ...]

    @property
    def counts(self) -> tuple[int, int]:
        return len(self.nodes), len(self.arcs)


def _multigraph(graph: Digraph) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_nodes_from(range(graph.n))
    for a, (t, h) in enumerate(graph.arcs()):
        g.add_edge(t, h, key=a)
    return g


def _is_interior(g: nx.MultiDiGraph, v: int, mode: Mode) -> bool:
    if g.has_edge(v, v):
        return False
    if mode == "series":
        return bool(g.in_degree(v) == 1 and g.out_degree(v) == 1)
    neighbors = set(g.predecessors(v)) | set(g.successors(v))
    if len(neighbors) != 2:
        return False
    if any(
        g.number_of_edges(w, v) > 1 or g.number_of_edges(v, w) > 1 for w in neighbors
    ):
        return False
    x, y = neighbors
    return bool(
        g.has_edge(x, v) == g.has_edge(v, y) and g.has_edge(y, v) == g.has_edge(v, x)
    )


def oracle(graph: Digraph, protected: Iterable[int], mode: Mode) -> Contracted:
    """The contraction of ``graph`` by the rules of the module docstring."""
    g = _multigraph(graph)
    keep = set(protected)
    interior = frozenset(
        v for v in range(graph.n) if v not in keep and _is_interior(g, v, mode)
    )
    follow = nx.DiGraph()
    follow.add_nodes_from(range(graph.m))
    for v in interior:
        for u, _, a in g.in_edges(v, keys=True):
            (b,) = [
                b for _, w, b in g.out_edges(v, keys=True) if mode == "series" or w != u
            ]
            follow.add_edge(a, b)
    paths = []
    cut = set()
    for component in nx.weakly_connected_components(follow):
        part = follow.subgraph(component)
        if nx.is_directed_acyclic_graph(part):
            paths.append(tuple(nx.topological_sort(part)))
        else:
            first = min(component, key=lambda a: (graph.tails[a], a))
            cut.add(graph.tails[first])
            paths.append(tuple(a for a, _ in nx.find_cycle(part, source=first)))
    paths.sort()
    nodes = tuple(v for v in range(graph.n) if v not in interior or v in cut)
    arcs = tuple((graph.tails[p[0]], graph.heads[p[-1]]) for p in paths)
    return Contracted(interior, frozenset(cut), tuple(paths), nodes, arcs)


def until_stable(
    graph: Digraph, protected: Iterable[int], mode: Mode
) -> tuple[int, int]:
    """Counts of nodes and arcs when the oracle contracts its own result
    again, until no node is interior."""
    keep = set(protected)
    while True:
        o = oracle(graph, keep, mode)
        if not o.interior:
            return graph.n, graph.m
        index = {v: i for i, v in enumerate(o.nodes)}
        graph = Digraph.from_arcs(
            len(o.nodes), [(index[t], index[h]) for t, h in o.arcs]
        )
        keep = {index[v] for v in keep}


@st.composite
def roads(draw: st.DrawFn) -> tuple[Digraph, frozenset[int]]:
    """A small road-like graph, and a few protected nodes.

    Chains follow a random order of the nodes, sometimes cut, sometimes
    closed into a ring; a few random links add junctions, loops and
    parallel arcs. Each link is one-way, in either direction, or two-way.
    """
    n = draw(st.integers(1, 8))
    node = st.integers(0, n - 1)
    order = draw(st.permutations(range(n)))
    links = list(itertools.pairwise(order))
    if draw(st.booleans()):
        links.append((order[-1], order[0]))
    links = [link for link in links if draw(st.integers(0, 4))]
    links += draw(st.lists(st.tuples(node, node), max_size=4))
    arcs: list[tuple[int, int]] = []
    for u, v in links:
        way = draw(st.sampled_from(("forward", "backward", "both")))
        if way != "backward":
            arcs.append((u, v))
        if way == "backward" or (way == "both" and u != v):
            arcs.append((v, u))
    return Digraph.from_arcs(n, arcs), draw(st.frozensets(node, max_size=2))


@pytest.mark.parametrize("mode", MODES)
@given(case=roads())
@settings(max_examples=300)
def test_contraction_matches_the_oracle(
    mode: Mode, case: tuple[Digraph, frozenset[int]]
) -> None:
    graph, protected = case
    want = oracle(graph, protected, mode)
    assert structure.interior_nodes(graph, protected=protected, mode=mode) == (
        want.interior
    )
    assert structure.degree2_paths(graph, protected=protected, mode=mode) == want.paths
    c = structure.contract_paths(graph, protected=protected, mode=mode)
    assert (c.graph.n, c.graph.m) == want.counts
    assert c.nodes == want.nodes
    assert tuple((c.nodes[t], c.nodes[h]) for t, h in c.graph.arcs()) == want.arcs


@pytest.mark.parametrize("mode", MODES)
@given(case=roads())
@settings(max_examples=300)
def test_paths_are_maximal_for_the_graph_given(
    mode: Mode, case: tuple[Digraph, frozenset[int]]
) -> None:
    """Every interior node of the graph given is inside a path, except the
    smallest node of a cycle of interior nodes; no path can be extended."""
    graph, protected = case
    want = oracle(graph, protected, mode)
    paths = structure.degree2_paths(graph, protected=protected, mode=mode)
    assert {graph.heads[a] for p in paths for a in p[:-1]} == want.interior - want.cut
    for p in paths:
        start, end = graph.tails[p[0]], graph.heads[p[-1]]
        if start in want.interior or end in want.interior:
            assert start == end == min(graph.tails[a] for a in p)
            assert start in want.cut


@pytest.mark.parametrize("mode", MODES)
@given(case=roads())
@example(case=(H4_SMALLEST, frozenset()))
@settings(max_examples=300)
def test_a_second_contraction(mode: Mode, case: tuple[Digraph, frozenset[int]]) -> None:
    """In ``"series"`` mode, a second contraction finds no interior node.

    In ``"two_way"`` mode it may find some (H4): branch vertices of the
    graph given, never one of its interior nodes, and the oracle finds the
    same ones in the contracted graph.
    """
    graph, protected = case
    c = structure.contract_paths(graph, protected=protected, mode=mode)
    kept = [i for i, v in enumerate(c.nodes) if v in protected]
    again = structure.interior_nodes(c.graph, protected=kept, mode=mode)
    assert again == oracle(c.graph, kept, mode).interior
    if mode == "series":
        assert not again
    assert not {c.nodes[i] for i in again} & oracle(graph, protected, mode).interior


@st.composite
def flow_problems(draw: st.DrawFn) -> tuple[FlowProblem, frozenset[int]]:
    """A road-like graph with balanced supplies, and a few protected nodes."""
    graph, protected = draw(roads())
    return FlowProblem(graph, supply=balanced(draw, graph.n, 3)), protected


@given(case=flow_problems())
@settings(max_examples=200)
def test_flow_contraction_matches_the_oracle(
    case: tuple[FlowProblem, frozenset[int]],
) -> None:
    """``transforms.contract_paths`` contracts in ``"series"`` mode, with the
    nodes of non-zero supply protected."""
    problem, protected = case
    supplied = {v for v, b in enumerate(problem.supply) if b}
    want = oracle(problem.graph, protected | supplied, "series")
    contracted = transforms.contract_paths(problem, protected=protected)
    assert contracted.contraction.paths == want.paths
    assert contracted.contraction.nodes == want.nodes
    g = contracted.problem.graph
    assert (g.n, g.m) == want.counts


def contract(
    graph: Digraph, mode: Mode, protected: Iterable[int] = ()
) -> structure.PathContraction:
    """protee's contraction, checked against the oracle."""
    keep = frozenset(protected)
    c = structure.contract_paths(graph, protected=keep, mode=mode)
    assert (c.graph.n, c.graph.m) == oracle(graph, keep, mode).counts
    return c


def test_h1_loops_are_kept() -> None:
    """H1, loops: protee keeps them, and makes one of an isolated cycle.

    A cycle of interior nodes has no branch vertex to end at: protee cuts
    it at its smallest node, which stays as the end of a loop. An isolated
    one-way ring becomes one loop in both modes. An isolated two-way ring
    becomes two loops, one per direction, in ``"two_way"`` mode; in
    ``"series"`` mode each node has two arcs in, and nothing is contracted.
    An isolated two-way link ``0 <-> 1`` is a cycle of two interior nodes in
    ``"series"`` mode: one loop. A loop already in the graph makes its node
    a branch vertex, so the path through that node is not contracted.

    An implementation that drops loops, or isolated cycles, keeps fewer arcs
    than protee: this goes in the direction of the gap (protee above).
    """
    one_way_ring = Digraph.from_arcs(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    for mode in MODES:
        c = contract(one_way_ring, mode)
        assert (c.graph.n, tuple(c.graph.arcs())) == (1, ((0, 0),))
    two_way_ring = Digraph.from_arcs(4, two(0, 1) + two(1, 2) + two(2, 3) + two(3, 0))
    assert contract(two_way_ring, "series").graph.m == 8
    c = contract(two_way_ring, "two_way")
    assert (c.nodes, tuple(c.graph.arcs())) == ((0,), ((0, 0), (0, 0)))
    isolated_link = Digraph.from_arcs(2, two(0, 1))
    c = contract(isolated_link, "series")
    assert (c.nodes, tuple(c.graph.arcs())) == ((0,), ((0, 0),))
    assert contract(isolated_link, "two_way").graph.m == 2
    chain = [(0, 1), (1, 2)]
    for mode in MODES:
        assert contract(Digraph.from_arcs(3, chain), mode).graph.m == 1
        c = contract(Digraph.from_arcs(3, [*chain, (1, 1)]), mode)
        assert (c.graph.n, c.graph.m) == (3, 3)


def test_h2_mixed_chains_are_not_contracted() -> None:
    """H2, chains that mix one-way and two-way links: protee keeps them.

    The chain ``0 -> 1 <-> 2 -> 3 <-> 4`` runs between two junctions, 0 and
    4, protected so that only the chain is at stake. In ``"two_way"`` mode,
    a node where a one-way and a two-way link meet is a branch vertex: an
    arc in is not always continued (at node 1, the arc from 2 can only turn
    back). In ``"series"`` mode, nodes 1, 2 and 3 have two arcs in or two
    arcs out. The chain keeps its five nodes and six arcs in both modes,
    whereas its three inner nodes all have two neighbors. For reference, a
    wholly two-way chain becomes a pair of arcs in ``"two_way"`` mode, and
    a wholly one-way chain one arc in both modes.

    An implementation that contracts every node with two neighbors keeps
    fewer arcs on such a chain: in the direction of the gap.
    """
    ends = (0, 4)
    mixed = Digraph.from_arcs(5, [(0, 1), *two(1, 2), (2, 3), *two(3, 4)])
    for mode in MODES:
        c = contract(mixed, mode, ends)
        assert (c.graph.n, c.graph.m) == (5, 6)
    two_way = Digraph.from_arcs(5, two(0, 1) + two(1, 2) + two(2, 3) + two(3, 4))
    assert contract(two_way, "series", ends).graph.m == 8
    c = contract(two_way, "two_way", ends)
    assert tuple(c.graph.arcs()) == ((0, 1), (1, 0))
    one_way = Digraph.from_arcs(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    for mode in MODES:
        assert tuple(contract(one_way, mode, ends).graph.arcs()) == ((0, 1),)


def test_h3_dead_ends_and_u_turns() -> None:
    """H3, dead ends and U-turns: the two modes part.

    A two-way spur ``0 <-> 1 <-> 2`` hangs from a junction, 0, protected;
    2 is a dead end. In ``"series"`` mode, the dead end has one arc in and
    one arc out: it is interior, and the U-turn ``1 -> 2 -> 1`` becomes a
    loop at 1, which has two arcs in and stays. In ``"two_way"`` mode, the
    dead end has one neighbor: it stays, as a branch vertex; node 1 is
    interior, the spur becomes the pair ``0 <-> 2``, and the U-turn at 1 is
    lost (exact for shortest paths with non-negative costs). A spur of one
    link, ``0 <-> 1``, becomes a loop at 0 in ``"series"`` mode and stays
    in ``"two_way"`` mode.

    A rule on the number of neighbors keeps dead ends, as ``"two_way"``
    does: no gap in that mode. In ``"series"`` mode, protee keeps fewer arcs
    (a loop for a pair), against the direction of the gap, unless the other
    implementation drops that loop (H1) or prunes dead ends.
    """
    spur = Digraph.from_arcs(3, two(0, 1) + two(1, 2))
    c = contract(spur, "series", [0])
    assert (c.nodes, tuple(c.graph.arcs())) == ((0, 1), ((0, 1), (1, 0), (1, 1)))
    c = contract(spur, "two_way", [0])
    assert (c.nodes, tuple(c.graph.arcs())) == ((0, 2), ((0, 1), (1, 0)))
    link = Digraph.from_arcs(2, two(0, 1))
    c = contract(link, "series", [0])
    assert (c.nodes, tuple(c.graph.arcs())) == ((0,), ((0, 0),))
    assert contract(link, "two_way", [0]).graph.m == 2


def test_h4_a_second_two_way_contraction_may_contract_more() -> None:
    """H4: the ``"two_way"`` contraction is not idempotent.

    protee contracts, in one pass, the paths through the interior nodes of
    the graph given. On a dual carriageway, a two-way road ``0 <-> 1``
    splits into two one-way carriageways ``1 -> 2 -> 3`` and ``3 -> 4 ->
    1``, which join again before the two-way road ``3 <-> 5``; 0 and 5 are
    protected junctions. Nodes 1 and 3 have three neighbors: they are
    branch vertices. Once the carriageways are contracted, they have two
    neighbors, with a pair of opposite arcs towards each: a second
    contraction removes them. The smallest case is a one-way path ``0 -> 2
    -> 1`` beside the opposite arc ``1 -> 0``, between two junctions. In
    ``"series"`` mode, a second contraction changes nothing.

    A rule applied until nothing changes keeps 4 fewer arcs here than
    protee: in the direction of the gap.
    """
    dual = Digraph.from_arcs(
        6, two(0, 1) + [(1, 2), (2, 3), (3, 4), (4, 1)] + two(3, 5)
    )
    ends = [0, 5]
    c = contract(dual, "two_way", ends)
    assert (c.nodes, c.graph.m) == ((0, 1, 3, 5), 6)
    again = contract(c.graph, "two_way", [0, 3])
    assert tuple(c.nodes[v] for v in again.nodes) == (0, 5)
    assert again.graph.m == 2
    assert until_stable(dual, ends, "two_way") == (2, 2)
    c = contract(dual, "series", ends)
    assert (c.graph.n, c.graph.m) == (4, 6)
    assert not structure.interior_nodes(c.graph, protected=[0, 3], mode="series")
    assert until_stable(dual, ends, "series") == (4, 6)
    c = contract(H4_SMALLEST, "two_way")
    assert (c.graph.n, c.graph.m) == (4, 6)
    again = contract(c.graph, "two_way")
    assert (again.graph.n, again.graph.m) == (2, 2)
    assert until_stable(H4_SMALLEST, (), "two_way") == (2, 2)
