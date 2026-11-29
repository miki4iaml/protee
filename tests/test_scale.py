# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The methods that call SciPy against those in pure Python, on road-like
graphs (``roadlike.py``): shortest paths, maximum flows of unit
capacities, and 3 disjoint paths of minimum length, by arcs and by nodes.

Unmarked, in the CI: a reduced graph of 50,000 arcs and 35,000 nodes.
Marked ``scale``, run locally with ``uv run pytest -m scale``: the
reference graph of 577,019 arcs and 404,188 nodes. Methods are compared
with each other, never with a value of the graph, which depends on the
stream of NumPy's generator. ``measure_scale.py`` times them.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import pytest
from roadlike import SEED, RoadLike, road_like

from protee import flow
from protee.flow import DisjointPaths, MaxFlowResult, disjoint_paths, max_flow
from protee.graph import Digraph
from protee.paths import ShortestPaths, dijkstra, dijkstra_csgraph
from protee.structure import strong_components

type Number = int | float

REDUCED = {"nodes": 35_000, "arcs": 50_000, "side": 120}
REFERENCE = {"nodes": 404_188, "arcs": 577_019, "side": 380}


@pytest.fixture(scope="module")
def reduced() -> RoadLike:
    return road_like(**REDUCED, seed=SEED)


def three_paths(case: RoadLike, disjoint: str, method: str) -> DisjointPaths:
    """3 disjoint paths of minimum length, in decimetres, from the source
    to the target of ``case``."""
    return disjoint_paths(
        case.graph,
        case.length_dm,
        case.source,
        case.target,
        3,
        disjoint=disjoint,  # type: ignore[arg-type]
        method=method,
    )


@pytest.fixture(scope="module")
def reduced_paths(reduced: RoadLike) -> dict[str, DisjointPaths]:
    """3 disjoint paths on the reduced graph, by the pure-Python
    successive shortest paths, by arcs and by nodes."""
    return {
        mode: three_paths(reduced, mode, "successive_shortest_paths")
        for mode in ("arcs", "nodes")
    }


def check_tree(graph: Digraph, weight: Sequence[Number], result: ShortestPaths) -> None:
    """The tree of ``result`` is a shortest path tree, in linear time: each
    arc of it is tight (so that each path sums, from left to right, to the
    distance of its end), and the walk back from each reached node ends at
    a source."""
    d, pred = result.distance, result.predecessor
    depth = dict.fromkeys(result.sources, 0)
    for v in range(graph.n):
        a = pred[v]
        if a == -1:
            assert v in depth or d[v] == math.inf
            continue
        assert graph.heads[a] == v
        assert d[graph.tails[a]] + weight[a] == d[v]
    for v in range(graph.n):
        chain = []
        while d[v] != math.inf and v not in depth:
            chain.append(v)
            assert len(chain) <= graph.n  # a cycle of the tree
            v = graph.tails[pred[v]]
        level = depth.get(v, 0)
        for u in reversed(chain):
            level += 1
            depth[u] = level


def check_against_dijkstra(
    graph: Digraph, weight: Sequence[Number], sources: Sequence[int]
) -> None:
    found = dijkstra_csgraph(graph, weight, sources)
    expected = dijkstra(graph, weight, sources)
    assert found.distance == expected.distance
    assert [float(x).hex() for x in found.distance] == [
        float(x).hex() for x in expected.distance
    ]
    check_tree(graph, weight, found)


def check_flow(graph: Digraph, source: int, target: int, result: MaxFlowResult) -> None:
    """The unit flow of ``result`` is feasible and has its value, and the
    arcs that leave its source side are saturated and sum to it."""
    balance = [0] * graph.n
    for (u, v), x in zip(graph.arcs(), result.flow, strict=True):
        assert 0 <= x <= 1
        balance[u] += x
        balance[v] -= x
    assert balance[source] == result.value == -balance[target]
    assert all(b == 0 for v, b in enumerate(balance) if v not in (source, target))
    side = result.source_side
    leaving = [
        a for a, (u, v) in enumerate(graph.arcs()) if u in side and v not in side
    ]
    assert len(leaving) == result.value
    assert all(result.flow[a] == 1 for a in leaving)


def check_against_dinic(graph: Digraph, source: int, target: int) -> None:
    unit = (1,) * graph.m
    found = max_flow(graph, unit, source, target, method="dinic_csgraph")
    expected = max_flow(graph, unit, source, target, method="dinic")
    assert found.value == expected.value >= 3
    assert found.source_side == expected.source_side
    check_flow(graph, source, target, found)


# --- the reduced graph, in the CI ----------------------------------------------


def test_the_generator_gives_exact_sizes_and_three_disjoint_paths(
    reduced: RoadLike, reduced_paths: dict[str, DisjointPaths]
) -> None:
    g = reduced.graph
    assert (g.n, g.m) == (REDUCED["nodes"], REDUCED["arcs"])
    assert len(set(strong_components(g))) == 1
    assert reduced.length == tuple(x / 10 for x in reduced.length_dm)
    assert all(x >= 0 for x in reduced.length_dm)
    side = REDUCED["side"]
    assert reduced.source == (side // 4) * side + side // 4
    assert reduced.target == (3 * side // 4) * side + 3 * side // 4
    for found in reduced_paths.values():
        assert found.status is flow.Status.OPTIMAL


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nodes": 100, "arcs": 200, "side": 9}, "side must be even and at least 8"),
        ({"nodes": 100, "arcs": 200, "side": 6}, "side must be even and at least 8"),
        ({"nodes": 63, "arcs": 200, "side": 8}, "63 nodes are fewer than the 64"),
        ({"nodes": 100, "arcs": 147, "side": 8}, "fewer than 8 two-way streets"),
        ({"nodes": 64, "arcs": 300, "side": 8}, "too many for 64 nodes"),
        ({"nodes": 100, "arcs": 270, "side": 8}, "too many for 100 nodes"),
    ],
)
def test_the_generator_refuses_impossible_counts(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        road_like(**kwargs, seed=SEED)


def test_the_generator_is_reproducible() -> None:
    small = {"nodes": 120, "arcs": 180, "side": 8}
    assert road_like(**small, seed=1) == road_like(**small, seed=1)
    assert road_like(**small, seed=1) != road_like(**small, seed=2)
    every = road_like(nodes=64, arcs=224, side=8, seed=1)  # all streets two-way
    assert every.graph.m == 224
    assert len(set(strong_components(every.graph))) == 1


@pytest.mark.parametrize("unit", ["metres", "decimetres"])
def test_dijkstra_csgraph_equals_dijkstra_on_the_reduced_graph(
    reduced: RoadLike, unit: str
) -> None:
    weight = reduced.length if unit == "metres" else reduced.length_dm
    g = reduced.graph
    check_against_dijkstra(g, weight, [reduced.source])
    check_against_dijkstra(g, weight, [reduced.source, reduced.target, g.n // 2])


def test_dinic_csgraph_equals_dinic_on_the_reduced_graph(reduced: RoadLike) -> None:
    check_against_dinic(reduced.graph, reduced.source, reduced.target)


def check_paths(case: RoadLike, found: DisjointPaths, expected: DisjointPaths) -> None:
    """``found`` has the status, the optimal length and the count of
    ``expected``; its paths join the source to the target, disjoint, and
    sum to its length."""
    g = case.graph
    assert (found.status, found.cost, found.max_paths) == (
        expected.status,
        expected.cost,
        expected.max_paths,
    )
    assert found.status is flow.Status.OPTIMAL
    assert len(found.paths) == 3
    used = [a for path in found.paths for a in path]
    assert len(used) == len(set(used))
    if found.parameters["disjoint"] == "nodes":
        inner = [g.heads[a] for path in found.paths for a in path[:-1]]
        assert len(inner) == len(set(inner))
    for path in found.paths:
        assert g.tails[path[0]] == case.source
        assert g.heads[path[-1]] == case.target
        assert all(g.heads[a] == g.tails[b] for a, b in itertools.pairwise(path))
    assert found.cost == sum(case.length_dm[a] for a in used)


@pytest.mark.parametrize("mode", ["arcs", "nodes"])
def test_successive_shortest_paths_csgraph_on_the_reduced_graph(
    reduced: RoadLike, reduced_paths: dict[str, DisjointPaths], mode: str
) -> None:
    found = three_paths(reduced, mode, "successive_shortest_paths_csgraph")
    check_paths(reduced, found, reduced_paths[mode])


# --- the reference graph, locally ------------------------------------------------


@pytest.mark.scale
def test_dijkstra_csgraph_equals_dijkstra_at_scale() -> None:
    reference = road_like(**REFERENCE, seed=SEED)
    g = reference.graph
    assert (g.n, g.m) == (REFERENCE["nodes"], REFERENCE["arcs"])
    sources = [reference.source, reference.target, g.n // 2]
    for weight in (reference.length, reference.length_dm):
        check_against_dijkstra(g, weight, sources)


@pytest.mark.scale
def test_dinic_csgraph_equals_dinic_at_scale() -> None:
    reference = road_like(**REFERENCE, seed=SEED)
    check_against_dinic(reference.graph, reference.source, reference.target)


@pytest.mark.scale
@pytest.mark.parametrize("mode", ["arcs", "nodes"])
def test_successive_shortest_paths_csgraph_at_scale(mode: str) -> None:
    reference = road_like(**REFERENCE, seed=SEED)
    found = three_paths(reference, mode, "successive_shortest_paths_csgraph")
    expected = three_paths(reference, mode, "successive_shortest_paths")
    check_paths(reference, found, expected)
