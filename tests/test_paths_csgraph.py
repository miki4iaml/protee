# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""``dijkstra_csgraph``: distances against the pure-Python ``dijkstra``, to
the bit for floats; the canonical tree against an independent oracle, a
search by levels in pure Python; every refusal of its domain."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import scipy
import scipy.sparse.csgraph
from hypothesis import given, settings
from hypothesis import strategies as st
from oracles import graphs

from protee import _csgraph
from protee.graph import Digraph
from protee.paths import ShortestPaths, dijkstra, dijkstra_csgraph
from protee.results import Status

type Number = int | float

FLOATS = (0.0, -0.0, 0.1, 1 / 3, 1e-17, 1e20, 1.0, 2.0**60)


# --- independent checks -------------------------------------------------------


def level_tree(
    graph: Digraph,
    weight: Sequence[Number],
    sources: Collection[int],
    excluded: Collection[int],
    distance: Sequence[Number],
) -> list[int]:
    """The canonical tree, by a search by levels in pure Python on the
    tight arcs of ``distance`` (from the pure-Python ``dijkstra``): the
    predecessor of a node is the tight arc of smallest index coming from
    the previous level."""
    tight = [
        a not in excluded
        and distance[u] != math.inf
        and distance[u] + weight[a] == distance[v]
        for a, (u, v) in enumerate(graph.arcs())
    ]
    level = dict.fromkeys(sources, 0)
    pred = [-1] * graph.n
    frontier = sorted(level)
    while frontier:
        found: dict[int, int] = {}
        for u in frontier:
            for a in graph.out_arcs(u):
                v = graph.heads[a]
                if tight[a] and v not in level:
                    found[v] = min(found.get(v, a), a)
        for v, a in found.items():
            level[v] = level[graph.tails[a]] + 1
            pred[v] = a
        frontier = sorted(found)
    return pred


def check_paths(
    graph: Digraph, weight: Sequence[Number], result: ShortestPaths
) -> None:
    """Each path of the tree starts at a source, and its weights, summed
    from left to right, give the distance of its end exactly."""
    for v in range(graph.n):
        path = result.path(v)
        if result.distance[v] == math.inf:
            assert path is None
            continue
        assert path is not None
        total: Number = 0
        for a in path:
            total += weight[a]
        assert total == result.distance[v]
        start = graph.tails[path[0]] if path else v
        assert start in result.sources


def same_bits(found: Sequence[Number], expected: Sequence[Number]) -> bool:
    """Equal as floats, to the bit (an int distance as the float of the
    same value)."""
    return [float(x).hex() for x in found] == [float(x).hex() for x in expected]


# --- against dijkstra and the oracle of the tree ------------------------------


@st.composite
def cases(
    draw: st.DrawFn,
) -> tuple[Digraph, list[Number], list[int], frozenset[int]]:
    g = draw(graphs(max_nodes=7, max_arcs=14))
    kind = draw(st.sampled_from(["ints", "floats", "mixed"]))
    ints = st.integers(0, 9)
    floats = st.sampled_from(FLOATS)
    one = {"ints": ints, "floats": floats, "mixed": ints | floats}[kind]
    weight: list[Number] = [draw(one) for _ in range(g.m)]
    sources = draw(st.lists(st.integers(0, g.n - 1), min_size=1, max_size=3))
    excluded: frozenset[int] = frozenset()
    if g.m:
        excluded = frozenset(draw(st.sets(st.integers(0, g.m - 1), max_size=3)))
    return g, weight, sources, excluded


@settings(max_examples=400)
@given(case=cases())
def test_distances_of_dijkstra_and_the_canonical_tree(
    case: tuple[Digraph, list[Number], list[int], frozenset[int]],
) -> None:
    g, w, sources, excluded = case
    found = dijkstra_csgraph(g, w, sources, excluded=excluded)
    assert found.status is Status.OPTIMAL
    assert found.sources == tuple(dict.fromkeys(sources))
    ints = all(isinstance(x, int) for x in w)
    # SciPy reads a list that mixes ints and floats as floats.
    read = w if ints else [float(x) for x in w]
    expected = dijkstra(g, read, sources, excluded=excluded).distance
    assert same_bits(found.distance, expected)
    assert found.distance == dijkstra(g, w, sources, excluded=excluded).distance
    if ints:
        assert all(type(d) is int for d in found.distance if d != math.inf)
    else:
        assert all(type(d) is float for d in found.distance)
    assert list(found.predecessor) == level_tree(g, read, sources, excluded, expected)
    check_paths(g, read, found)
    assert dict(found.counters) == {
        "csgraph_calls": 2,
        "csr_arcs": g.m - len(excluded),
        "reached_nodes": sum(d != math.inf for d in expected),
        "tight_arcs": sum(
            a not in excluded
            and expected[u] != math.inf
            and expected[u] + read[a] == expected[v]
            for a, (u, v) in enumerate(g.arcs())
        ),
    }


# --- written cases ------------------------------------------------------------


def test_a_cycle_of_weight_zero_is_no_cycle_of_the_tree() -> None:
    # 1 and 2 reach each other at no cost: every arc of the cycle is tight.
    g = Digraph.from_arcs(4, [(2, 1), (0, 1), (1, 2), (2, 3)])
    found = dijkstra_csgraph(g, [0, 0, 0, 1], 0)
    assert found.distance == (0, 0, 0, 1)
    assert found.predecessor == (-1, 1, 2, 3)
    assert found.path(3) == (1, 2, 3)
    assert found.counters["tight_arcs"] == 4


@pytest.mark.parametrize(
    "weight", [[1e20, 1.0, 1e20], [1.0, 1e20, 1e20]], ids=["large-first", "small-first"]
)
def test_absorbed_weights(weight: list[float]) -> None:
    # 1e20 + 1.0 == 1e20 in floats, in either order: the path through 1 and
    # the direct arc tie, and the tree takes the fewest arcs.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    found = dijkstra_csgraph(g, weight, 0)
    assert found.distance == dijkstra(g, weight, 0).distance
    assert found.distance[2] == 1e20
    assert found.predecessor[2] == 2
    assert found.counters["tight_arcs"] == 3


def test_an_absorbed_cycle_is_no_cycle_of_the_tree() -> None:
    # d[1] = 1e20 and d[2] = 1e20 + 1.0 = 1e20: the arc 2 -> 1 is tight too.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (2, 1)])
    found = dijkstra_csgraph(g, [1e20, 1.0, 1.0], 0)
    assert found.distance == (0.0, 1e20, 1e20)
    assert found.predecessor == (-1, 0, 1)
    assert found.counters["tight_arcs"] == 3


def test_ties_take_the_smallest_arc_index() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (0, 1), (0, 1), (1, 2), (0, 2), (0, 2)])
    found = dijkstra_csgraph(g, [2, 1, 1, 1, 2, 2], 0)
    assert found.distance == (0, 1, 2)
    # Into 2: arcs 3 (from level 1), 4 and 5 (from level 0) tie.
    assert found.predecessor == (-1, 1, 4)
    # Excluded arcs are never tight, nor given to SciPy.
    barred = dijkstra_csgraph(g, [2, 1, 1, 1, 2, 2], 0, excluded={1, 4})
    assert barred.predecessor == (-1, 2, 5)
    assert dict(barred.counters) == {
        "csgraph_calls": 2,
        "csr_arcs": 4,
        "reached_nodes": 3,
        "tight_arcs": 3,
    }


def test_several_sources_target_counters_and_unreached_nodes() -> None:
    g = Digraph.from_arcs(5, [(0, 1), (2, 1), (1, 3)])
    found = dijkstra_csgraph(g, [5, 1, 1], [2, 0], 3)
    assert found.sources == (2, 0)
    assert found.distance == (0, 1, 0, 2, math.inf)
    assert found.predecessor == (-1, 1, -1, 2, -1)
    assert (found.path(3), found.path(0), found.path(4)) == ((1, 2), (), None)
    assert dict(found.counters) == {
        "csgraph_calls": 2,
        "csr_arcs": 3,
        "reached_nodes": 4,
        "tight_arcs": 2,
    }
    assert found.engine == f"scipy {scipy.__version__}"
    # The target takes part in the inputs, not in the distances, all final.
    assert found.distance == dijkstra_csgraph(g, [5, 1, 1], [0, 2]).distance
    assert found.inputs != dijkstra_csgraph(g, [5, 1, 1], [2, 0]).inputs
    assert found.inputs != dijkstra(g, [5, 1, 1], [2, 0], 3).inputs
    # No source: nothing is reached.
    nothing = dijkstra_csgraph(g, [5, 1, 1], [])
    assert nothing.distance == (math.inf,) * 5
    assert nothing.predecessor == (-1,) * 5
    empty = dijkstra_csgraph(Digraph.from_arcs(0, []), [], [])
    assert (empty.distance, empty.predecessor) == ((), ())


@pytest.mark.parametrize(
    ("weight", "distance"),
    [
        (np.array([1, 2, 5], dtype=np.int64), (0, 1, 3)),
        (np.array([1, 2, 5], dtype=np.uint8), (0, 1, 3)),
        (np.array([True, True, False]), (0, 1, 0)),
        (np.array([1, 2, 5], dtype=object), (0, 1, 3)),
        ([np.int64(1), 2, np.uint16(5)], (0, 1, 3)),
        (np.array([0.5, 0.25, 4.0], dtype=np.float32), (0.0, 0.5, 0.75)),
        (np.array([0.1, 0.2, 0.3], dtype=np.float16), None),
        ([1, 0.5, 5], (0.0, 1.0, 1.5)),
    ],
    ids=[
        "int64",
        "uint8",
        "bool",
        "object",
        "numpy-scalars",
        "float32",
        "float16",
        "mixed",
    ],
)
def test_numpy_and_mixed_weights(
    weight: Any, distance: tuple[Number, ...] | None
) -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    found = dijkstra_csgraph(g, weight, 0)
    reference = dijkstra(g, weight, 0)
    assert same_bits(found.distance, reference.distance)
    if distance is not None:
        assert found.distance == distance
        assert [type(d) for d in found.distance] == [type(d) for d in distance]
    # The fingerprint is that of the list of the same values.
    as_list = weight.tolist() if isinstance(weight, np.ndarray) else list(weight)
    assert found.inputs == dijkstra_csgraph(g, as_list, 0).inputs


def test_numpy_sources_and_untouched_weights() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    weights = np.array([1, 1, 5])
    one = dijkstra_csgraph(g, weights, np.int64(0))  # type: ignore[arg-type]
    assert one.sources == (0,)
    assert type(one.sources[0]) is int
    several = dijkstra_csgraph(g, weights, np.array([2, 0, 2]))  # type: ignore[arg-type]
    assert several.sources == (2, 0)
    assert several.distance == (0, 1, 0)
    # The caller's array stays writable; the result keeps a frozen copy.
    assert weights.flags.writeable
    weights[0] = 7
    assert one.inputs == dijkstra_csgraph(g, [1, 1, 5], 0).inputs


def test_the_largest_int_sum_is_exact() -> None:
    # Sums below 2**53 are exact in floats: 2**52 + (2**52 - 1).
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    weight = [2**52, 2**52 - 1]
    found = dijkstra_csgraph(g, weight, 0)
    assert found.distance == dijkstra(g, weight, 0).distance == (0, 2**52, 2**53 - 1)
    assert all(type(d) is int for d in found.distance)
    # An excluded arc does not count in the sum.
    barred = dijkstra_csgraph(g, [2**52, 2**52], 0, excluded=[1])
    assert barred.distance == (0, 2**52, math.inf)
    # Nor does a float that would overflow along a path.
    top = 1.7e308
    assert dijkstra_csgraph(g, [top, top], 0, excluded=[1]).distance[1] == top


# --- refusals -------------------------------------------------------------------

DOMAIN = "dijkstra_csgraph computes in floats: "


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        ([Fraction(1, 2), 1], "the weight of arc 0 is a Fraction; use dijkstra, exact"),
        ([1, Decimal("0.5")], "the weight of arc 1 is a Decimal; use dijkstra"),
        (np.array([1.0, 2.0], dtype=np.longdouble), "arc 0 is a longdouble;"),
        (np.array([1 + 0j, 2]), "arc 0 is a complex128;"),
        (np.array(["1", "2"]), "arc 0 is a str_;"),
        ([1, 2**70], f"arc 1 is {2**70}, beyond 2**53; use dijkstra, exact on ints"),
        (
            [2**52, 2**52],
            "the int weights of the arcs not excluded sum to 9007199254740992, at least 2**53",
        ),
        (np.array([2**63, 0], dtype=np.uint64), f"sum to {2**63}, at least 2**53"),
        (np.array([2**62, 2**62], dtype=np.int64), f"sum to {2**63}, at least 2**53"),
    ],
    ids=[
        "fraction",
        "decimal",
        "longdouble",
        "complex",
        "str",
        "int-beyond-64-bits",
        "sum",
        "uint64",
        "int64",
    ],
)
def test_outside_the_domain(weight: Any, message: str) -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with pytest.raises(_csgraph.CsgraphDomainError, match=re.escape(message)) as e:
        dijkstra_csgraph(g, weight, 0)
    assert str(e.value).startswith(DOMAIN)
    assert isinstance(e.value, ValueError)
    # dijkstra, exact, computes them (but the strings and complex numbers).
    if not isinstance(weight, np.ndarray) or weight.dtype.kind in "iuf":
        dijkstra(g, weight, 0)


def test_the_refusal_names_the_reason_or_nothing() -> None:
    # The domain, as a function that a choice of method can call.
    none = np.zeros(2, dtype=np.bool_)
    assert _csgraph.dijkstra_refusal(np.array([1, 2]), none) is None
    assert _csgraph.dijkstra_refusal(np.array([0.5, 2.0]), none) is None
    reason = _csgraph.dijkstra_refusal(np.array([Fraction(1), 2], dtype=object), none)
    assert (
        reason
        == f"{DOMAIN}the weight of arc 0 is a Fraction; use dijkstra, exact on ints, fractions and decimals"
    )
    assert _csgraph.dijkstra_refusal(np.array([2**52, 2**52]), none) is not None
    assert (
        _csgraph.dijkstra_refusal(np.array([2**52, 2**52]), np.array([False, True]))
        is None
    )


@pytest.mark.parametrize(
    ("weight", "excluded", "message"),
    [
        ([1, -1], (), "the weight of arc 1 is negative (-1): use bellman_ford"),
        ([1.0, -0.5], (), "the weight of arc 1 is negative (-0.5): use bellman_ford"),
        ([math.nan, 1.0], (), "the weight of arc 0 is not finite: nan"),
        ([1.0, math.inf], (1,), "the weight of arc 1 is not finite: inf"),
        (np.array([1.0, -math.inf], dtype=np.float32), (), "arc 1 is not finite: -inf"),
        ([1e308, 1e308], (), "the absolute weights sum beyond the float range"),
        ([1, 2, 3], (), "expected 2 weights, got 3"),
        (
            np.array([[1, 2]]),
            (),
            "expected 2 weights in one dimension, got an array of shape (1, 2)",
        ),
        (
            np.float64(1.0),
            (),
            "expected 2 weights in one dimension, got an array of shape ()",
        ),
        ([1, 2], (5,), "excluded arc 5 does not exist"),
        ([Fraction(1), 2], (-1,), "excluded arc -1 does not exist"),
    ],
)
def test_invalid_weights_are_refused_as_by_dijkstra(
    weight: Any, excluded: tuple[int, ...], message: str
) -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with pytest.raises(ValueError, match=re.escape(message)) as e:
        dijkstra_csgraph(g, weight, 0, excluded=excluded)
    assert not isinstance(e.value, _csgraph.CsgraphDomainError)


def test_sources_and_target_are_checked() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="source 9 is not a node"):
        dijkstra_csgraph(g, [1, 1], 9)
    with pytest.raises(ValueError, match="target 9 is not a node"):
        dijkstra_csgraph(g, [1, 1], 0, 9)
    with pytest.raises(TypeError):
        dijkstra_csgraph(g, [1, 1], 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dijkstra_csgraph(g, [1, 1], 0, excluded=[0.0])  # type: ignore[list-item]


def test_distances_that_do_not_close_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A SciPy that returned a wrong distance would leave a node at a finite
    # distance without a tight path: the kernel reports it, never a tree.
    def wrong(*args: Any, **kwargs: Any) -> Any:
        found = scipy.sparse.csgraph.dijkstra(*args, **kwargs)
        if not kwargs.get("unweighted"):
            found[1] += 1.0
        return found

    monkeypatch.setattr(_csgraph, "dijkstra", wrong)
    g = Digraph.from_arcs(2, [(0, 1)])
    with pytest.raises(RuntimeError, match="node 1 has no tight path from a source"):
        dijkstra_csgraph(g, [1], 0)
