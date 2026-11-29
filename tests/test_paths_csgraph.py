# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""``dijkstra_csgraph``: distances against the pure-Python ``dijkstra``, to
the bit for floats; the canonical tree against an independent oracle, a
search by levels in pure Python; every refusal of its domain."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import warnings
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
from oracles import graphs, scipy_engine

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
    # Decided over the arcs not excluded, as dijkstra: SciPy reads a list
    # whose weights used mix ints and floats as floats.
    ints = all(isinstance(x, int) for a, x in enumerate(w) if a not in excluded)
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
    assert found.engine == scipy_engine()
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
        ([np.uint64(1), np.int64(2), np.uint64(5)], (0, 1, 3)),
        (np.array([np.uint64(1), np.int64(2), 5], dtype=object), (0, 1, 3)),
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
        "uint64-and-int64-scalars",
        "uint64-and-int64-objects",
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


def test_the_engine_names_the_system_and_the_architecture_of_the_process() -> None:
    assert _csgraph.ENGINE == scipy_engine()

    def processor() -> str:
        raise AssertionError("never read on Windows: it names the processor")

    for build, arch in (
        ("win-amd64", "amd64"),
        ("win-arm64", "arm64"),
        ("win-arm32", "arm"),
        ("win32", "x86"),
    ):
        assert _csgraph.process_platform("win32", build, processor) == f"win32, {arch}"
    # Elsewhere, the architecture the process runs, whatever the build
    # (a universal2 interpreter, an arm64 or x86_64 process).
    for machine in ("x86_64", "arm64", "AARCH64"):
        found = _csgraph.process_platform(
            "darwin", "macosx-10.13-universal2", machine.__str__
        )
        assert found == f"darwin, {machine.lower()}"
    # No environment variable changes it.
    env = {
        **os.environ,
        "_PYTHON_HOST_PLATFORM": "other-platform",
        "PROCESSOR_ARCHITECTURE": "ARM64",
        "PROCESSOR_ARCHITEW6432": "ARM64",
    }
    printed = subprocess.run(
        [sys.executable, "-c", "from protee import _csgraph; print(_csgraph.ENGINE)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert printed == _csgraph.ENGINE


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


@pytest.mark.parametrize(
    "weight",
    [
        [1, 2**60],
        [1, 2**63 + 1],
        [1, 2**70],
        [1, 10**400],
        np.array([1, 2**63], dtype=np.uint64),
        np.array([1, 2**70], dtype=object),
    ],
    ids=["2**60", "uint64-band", "beyond-64-bits", "beyond-floats", "uint64", "object"],
)
def test_the_int_sum_counts_the_arcs_not_excluded_only(weight: Any) -> None:
    # Excluded, an int of any size is never read: the ints of the other
    # arcs sum to 1, exact, as for dijkstra; not excluded, it is refused.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    found = dijkstra_csgraph(g, weight, 0, excluded={1})
    assert found.distance == dijkstra(g, weight, 0, excluded={1}).distance
    assert found.distance == (0, 1, math.inf)
    assert type(found.distance[1]) is int
    with pytest.raises(_csgraph.CsgraphDomainError, match="at least 2[*][*]53"):
        dijkstra_csgraph(g, weight, 0)
    # Excluded or not, the sum counts the other arcs: 2**52 + 2**52 - 1
    # stays exact, and one more is refused.
    three = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    within = [2**52, 2**52 - 1, 2**70]
    assert dijkstra_csgraph(three, within, 0, excluded={2}).distance == (
        0,
        2**52,
        2**53 - 1,
    )
    with pytest.raises(_csgraph.CsgraphDomainError, match=f"sum to {2**53},"):
        dijkstra_csgraph(three, [2**52, 2**52, 2**70], 0, excluded={2})


# --- refusals -------------------------------------------------------------------

DOMAIN = "dijkstra_csgraph computes in floats: "


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        ([Fraction(1, 2), 1], "the weight of arc 0 is a Fraction; use dijkstra, exact"),
        ([1, Decimal("0.5")], "the weight of arc 1 is a Decimal; use dijkstra"),
        (np.array([1.0, 2.0], dtype=np.longdouble), "arc 0 is a longdouble;"),
        (
            [1, 2**70],
            f"sum to {2**70 + 1}, at least 2**53; use dijkstra, exact on ints",
        ),
        ([1, 2**63 + 1], f"sum to {2**63 + 2}, at least 2**53"),
        ([2**64 - 1, 1], f"sum to {2**64}, at least 2**53"),
        ([np.uint64(2**63), np.int64(1)], f"sum to {2**63 + 1}, at least 2**53"),
        (np.array([1, 2**63 + 1], dtype=object), f"sum to {2**63 + 2}, at least 2**53"),
        (
            [2**60 + 1, 0.5],
            (
                "weights that hold a float are read as floats, and the int weight "
                f"of arc 0, {2**60 + 1}, is beyond 2**53, where floats do not hold "
                "every int; use dijkstra, which adds the weights as given"
            ),
        ),
        ([2**70, 0.5], f"the int weight of arc 0, {2**70}, is beyond 2**53"),
        ([0.5, 2**53 + 1], f"the int weight of arc 1, {2**53 + 1}, is beyond 2**53"),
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
        "int-beyond-64-bits",
        "int-in-the-uint64-band",
        "ints-to-2**64",
        "uint64-and-int64-scalars",
        "object-ints",
        "2**60-among-floats",
        "2**70-among-floats",
        "2**53+1-among-floats",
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
    # dijkstra, exact, computes them.
    dijkstra(g, weight, 0)


def test_weights_that_hold_a_float_are_read_as_floats() -> None:
    g = Digraph.from_arcs(4, [(0, 1), (1, 2), (2, 3)])
    # Every int at most 2**53 is a float exactly: accepted, and the
    # distances are those of dijkstra on the same floats, which may differ
    # from those of dijkstra on the weights as given (2**53 + 3 is no float).
    for weight in ([2**53, 0.5, 1], [2**52 + 1, 2**52 + 2, 0.5]):
        found = dijkstra_csgraph(g, weight, 0)
        floats = [float(x) for x in weight]
        assert same_bits(found.distance, dijkstra(g, floats, 0).distance)
        assert all(type(d) is float for d in found.distance)
    assert dijkstra(g, [2**52 + 1, 2**52 + 2, 0.5], 0).distance[2] == 2**53 + 3
    assert dijkstra_csgraph(g, [2**52 + 1, 2**52 + 2, 0.5], 0).distance[2] == 2**53 + 4
    # An int beyond the float range: refused as dijkstra refuses it, with
    # the same ValueError, not as outside the domain.
    message = "the absolute weights sum beyond the float range"
    for weight in ([10**400, 0.5, 1], [1, 0.5, 2**1100]):
        with pytest.raises(ValueError, match=message) as e:
            dijkstra_csgraph(g, weight, 0)
        assert not isinstance(e.value, _csgraph.CsgraphDomainError)
        with pytest.raises(ValueError, match=message):
            dijkstra(g, weight, 0)
    # An int beyond 2**53 is refused wherever it is in the list; on an
    # excluded arc, never read, it is left out, as by dijkstra.
    for big in (2**60, 10**400):
        weight = [0.5, 1, big]
        found = dijkstra_csgraph(g, weight, 0, excluded={2})
        assert found.distance == (0.0, 0.5, 1.5, math.inf)
        assert all(type(d) is float for d in found.distance)
        reference = dijkstra(g, weight, 0, excluded={2}).distance
        assert same_bits(found.distance, reference)
    # 2**60 is a float: dijkstra on the same floats gives the same distances;
    # read on an arc not excluded, it is refused.
    weight = [0.5, 1, 2**60]
    floats = [float(x) for x in weight]
    found = dijkstra_csgraph(g, weight, 0, excluded={2})
    assert same_bits(found.distance, dijkstra(g, floats, 0, excluded={2}).distance)
    with pytest.raises(
        _csgraph.CsgraphDomainError, match=f"the int weight of arc 2, {2**60},"
    ):
        dijkstra_csgraph(g, weight, 0, excluded={1})


@pytest.mark.parametrize(
    "barred",
    [0.5, Fraction(1, 2), Decimal("0.5"), np.longdouble(0.5), 10**400, 2**60],
    ids=["float", "fraction", "decimal", "longdouble", "10**400", "2**60"],
)
def test_an_excluded_arc_is_never_read(barred: Any) -> None:
    # Everything about the weights is decided over the arcs not excluded,
    # as dijkstra decides it: the type, whether they hold a float, the
    # sums. On 0 -> 1 -> 2 -> 3 and 0 -> 3 excluded, the ints used stay
    # ints, exact, whatever the excluded weight.
    g = Digraph.from_arcs(4, [(0, 1), (1, 2), (2, 3), (0, 3)])
    for used in ([1, 2, 3], [2**52, 1, 2]):
        weight = [*used, barred]
        found = dijkstra_csgraph(g, weight, 0, excluded={3})
        reference = dijkstra(g, weight, 0, excluded={3})
        assert found.distance == reference.distance
        assert [type(d) for d in found.distance] == [int] * 4
    # Ints used that sum to 2**53 or more are refused, never rounded, even
    # with a float on the excluded arc; dijkstra computes them exactly.
    weight = [2**53, 1, 1, barred]
    with pytest.raises(_csgraph.CsgraphDomainError, match=f"sum to {2**53 + 2},"):
        dijkstra_csgraph(g, weight, 0, excluded={3})
    assert dijkstra(g, weight, 0, excluded={3}).distance[3] == 2**53 + 2
    # Floats used: the distances of dijkstra on the same floats.
    weight = [0.5, 1, 2, barred]
    found = dijkstra_csgraph(g, weight, 0, excluded={3})
    assert found.distance == (0.0, 0.5, 1.5, 3.5)
    assert same_bits(found.distance, dijkstra(g, weight, 0, excluded={3}).distance)


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (
            [Fraction(1, 2), -1],
            "the weight of arc 1 is negative (-1): use bellman_ford",
        ),
        (
            [Decimal("0.5"), -1],
            "the weight of arc 1 is negative (-1): use bellman_ford",
        ),
        ([np.longdouble(0.5), -1], "the weight of arc 1 is negative (-1)"),
        ([Fraction(1, 2), math.nan], "the weight of arc 1 is not finite: nan"),
        ([Decimal("Infinity"), 1], "the weight of arc 0 is not finite: Infinity"),
        ([Fraction(10**400), 1], "the weight of arc 0 is beyond the float range"),
        ([Fraction(1, 2), 10**400], "the absolute weights sum beyond the float range"),
    ],
    ids=[
        "fraction-negative",
        "decimal-negative",
        "longdouble-negative",
        "fraction-nan",
        "decimal-infinity",
        "fraction-beyond-floats",
        "sum-beyond-floats",
    ],
)
def test_what_dijkstra_refuses_is_refused_first(weight: Any, message: str) -> None:
    # A refusal of the domain points to dijkstra: it comes only for weights
    # that dijkstra accepts. Those it refuses raise its own ValueError.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with pytest.raises(ValueError, match=re.escape(message)) as e:
        dijkstra_csgraph(g, weight, 0)
    assert not isinstance(e.value, _csgraph.CsgraphDomainError)
    with pytest.raises(ValueError, match=re.escape(message)):
        dijkstra(g, weight, 0)


@pytest.mark.parametrize(
    "weight",
    [
        np.array([1 + 2j, 2]),
        [np.complex128(1 + 2j), 2],
        [1 + 2j, 2],
        np.array(["1", "2"]),
        [1, "2"],
        [1, None],
        [1, [2]],
    ],
    ids=["numpy-complex", "complex128", "complex", "numpy-str", "str", "none", "list"],
)
def test_a_weight_that_is_no_real_number_raises_a_type_error(weight: Any) -> None:
    # Not a number dijkstra computes on: a TypeError, as from dijkstra for
    # the strings and None, never a refusal that points to it.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ComplexWarning, an error
        with pytest.raises(TypeError, match="must be a real number, got"):
            dijkstra_csgraph(g, weight, 0)
        with pytest.raises(TypeError, match="must be a real number, got"):
            dijkstra_csgraph(g, weight, 0, excluded={0, 1})
        with pytest.raises(TypeError, match="must be real number"):
            dijkstra(g, weight, 0)


@pytest.mark.parametrize(
    "weight",
    [[Fraction(1, 2), 1], [2**52, 2**52], [2**60, 0.5], np.array([2**62, 2**62])],
    ids=["fraction", "int-sum", "int-among-floats", "int64-sum"],
)
def test_sources_and_target_are_checked_before_the_domain(weight: Any) -> None:
    # The checks of dijkstra come first, in its order: a bad source or
    # target raises the ValueError of dijkstra, even on weights outside the
    # domain; then the refusal that points to dijkstra.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    for source, target, message in ((9, None, "source 9"), (0, 9, "target 9")):
        with pytest.raises(ValueError, match=f"{message} is not a node") as e:
            dijkstra_csgraph(g, weight, source, target)
        assert not isinstance(e.value, _csgraph.CsgraphDomainError)
        with pytest.raises(ValueError, match=f"{message} is not a node"):
            dijkstra(g, weight, source, target)
    with pytest.raises(_csgraph.CsgraphDomainError):
        dijkstra_csgraph(g, weight, 0, 2)


@pytest.mark.parametrize(
    "weight",
    [np.array([1e308, -1e308]), [-1, 10**400, 0.5], [-1.0, 1e308, 1e308]],
    ids=["floats", "objects", "list"],
)
def test_the_float_bound_comes_before_the_signs_as_for_dijkstra(weight: Any) -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    w = list(weight)[: g.m] + [1.0] * (g.m - len(weight))
    message = "the absolute weights sum beyond the float range"
    with pytest.raises(ValueError, match=message):
        dijkstra_csgraph(g, w, 0)
    with pytest.raises(ValueError, match=message):
        dijkstra(g, w, 0)


def test_ints_are_never_promoted_to_floats() -> None:
    # NumPy reads [1, 2**63 + 1] as floats (int64 and uint64 promote to
    # float64): protee reads each number as it is.
    assert np.asarray([1, 2**63 + 1]).dtype == np.float64
    read = _csgraph.weight_array([1, 2**63 + 1], 2)
    assert read.dtype == object
    assert read.tolist() == [1, 2**63 + 1]
    assert _csgraph.weight_array([np.uint64(5), np.int64(1)], 2).dtype == np.int64
    assert _csgraph.weight_array([True, 2], 2).dtype == np.int64
    assert _csgraph.weight_array((0.5, 2.0), 2).dtype == np.float64
    assert _csgraph.weight_array([1, 0.5], 2).dtype == object
    narrow = np.array([1, 2], dtype=np.uint8)
    assert _csgraph.weight_array(narrow, 2) is narrow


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
        # Ints among floats, or beyond 64 bits: checked as Python numbers.
        ([1, math.nan], (), "the weight of arc 1 is not finite: nan"),
        ([2**70, -1], (), "the weight of arc 1 is negative (-1): use bellman_ford"),
        ([0.5, -1], (), "the weight of arc 1 is negative (-1): use bellman_ford"),
        ([1e308, 2**1023], (), "the absolute weights sum beyond the float range"),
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


def stub_distances(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    """Replace SciPy's weighted Dijkstra by ``change(distances)``; the
    unweighted search of the tree stays SciPy's."""

    def wrong(matrix: Any, **kwargs: Any) -> Any:
        found = scipy.sparse.csgraph.dijkstra(matrix, **kwargs)
        return found if kwargs.get("unweighted") else change(found)

    monkeypatch.setattr(_csgraph, "dijkstra", wrong)


def test_distances_too_small_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # A distance below that of every path: no tight path reaches the node
    # (the minimality check passes, every arc reaching its head above).
    def smaller(d: Any) -> Any:
        d[1] -= 0.5
        return d

    stub_distances(monkeypatch, smaller)
    g = Digraph.from_arcs(2, [(0, 1)])
    with pytest.raises(RuntimeError, match="node 1 has no tight path from a source"):
        dijkstra_csgraph(g, [1], 0)


def test_distances_too_large_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # A distance too large may still be the length of a path, which the
    # tight paths alone would accept: on 0 -> 1 (1), 1 -> 2 (1), 0 -> 2 (5),
    # d[2] = 5 is the length of arc 2. The minimality check reports arc 1.
    def larger(d: Any) -> Any:
        d[2] = 5.0
        return d

    stub_distances(monkeypatch, larger)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "SciPy's distances are not minimal: node 2 is at 5.0, but arc 1 "
            "reaches it at 2.0"
        ),
    ):
        dijkstra_csgraph(g, [1, 1, 5], 0)


def test_a_reachable_node_at_infinity_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A node SciPy leaves at inf while an arc reaches it from a node at a
    # finite distance; the tight paths alone would accept it (no claim).
    def lost(d: Any) -> Any:
        d[2] = math.inf
        return d

    stub_distances(monkeypatch, lost)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    with pytest.raises(
        RuntimeError, match=re.escape("node 2 is at inf, but arc 1 reaches it at 2.0")
    ):
        dijkstra_csgraph(g, [1, 1], 0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d + 7.0, "source 0 is at 7.0"),
        (lambda d: np.full_like(d, math.inf), "source 0 is at inf"),
        (lambda d: np.where(d == 2.0, -1.0, d), "node 2 is at -1.0"),
        (lambda d: np.where(d == 2.0, math.nan, d), "node 2 is at nan"),
    ],
    ids=["shifted", "source-at-infinity", "negative", "nan"],
)
def test_distances_that_leave_their_source_are_reported(
    monkeypatch: pytest.MonkeyPatch, change: Any, message: str
) -> None:
    # Shifted by a constant, every arc keeps its tight paths and none
    # reaches its head below its distance; the source left at inf has no
    # arc from a finite distance. Only the sources at 0 and the distances
    # non-negative close the proof.
    stub_distances(monkeypatch, change)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(
        RuntimeError, match=re.escape(f"SciPy's distances are not minimal: {message}")
    ):
        dijkstra_csgraph(g, [1, 1, 5], 0)
    # Of two sources, the second shifted with its component.
    two = Digraph.from_arcs(4, [(0, 1), (2, 3)])

    def second(d: Any) -> Any:
        d[2:] += 3.0
        return d

    stub_distances(monkeypatch, second)
    with pytest.raises(RuntimeError, match="source 2 is at 3.0"):
        dijkstra_csgraph(two, [1, 1], [0, 2])


def test_an_engine_that_drops_zero_weights_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A SciPy that eliminated the explicit zeros of the matrix (it does so
    # for some sparse formats) would lose the arcs of weight 0: on 0 -> 1
    # (0), 1 -> 2 (1), 0 -> 2 (5), node 1 at inf and node 2 at 5.
    real = scipy.sparse.csgraph.dijkstra

    def dropping(matrix: Any, **kwargs: Any) -> Any:
        if not kwargs.get("unweighted"):
            matrix = matrix.copy()
            matrix.eliminate_zeros()
        return real(matrix, **kwargs)

    monkeypatch.setattr(_csgraph, "dijkstra", dropping)
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    assert dijkstra(g, [0, 1, 5], 0).distance == (0, 0, 1)
    with pytest.raises(
        RuntimeError, match=re.escape("node 1 is at inf, but arc 0 reaches it at 0.0")
    ):
        dijkstra_csgraph(g, [0, 1, 5], 0)
