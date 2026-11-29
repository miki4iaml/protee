# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Kernels of the named methods that call ``scipy.sparse.csgraph``.

SciPy computes in 64-bit floats or 32-bit ints, and works on pairs of
nodes: its ``dijkstra`` keeps the cheapest of parallel arcs, its
``maximum_flow`` sums their capacities; its predecessors are nodes, whose
choice between ties may change with its version. The kernels check the
domain of their method, call SciPy, and rebuild from its answer what
protee returns, independently of SciPy's choices: the canonical shortest
path tree of :func:`shortest_paths`, from distances checked minimal; the
flow of each arc and the minimum cut of :func:`max_flow_arrays`, checked
against the value of the flow; the augmenting paths of
:func:`successive_shortest_paths`, along canonical trees of SciPy's
distances, and its flow checked against its potentials.

Every compressed sparse row matrix is built from ``(data, indices,
indptr)``, never from ``(data, (rows, cols))``, which sums the entries of
parallel arcs.

This module imports NumPy and SciPy: the methods import it in their body,
so that ``import protee.paths`` and ``import protee.flow`` stay light.
"""

from __future__ import annotations

import math
import operator
import platform
import sys
import sysconfig
from collections.abc import Callable, Collection, Sequence
from decimal import Decimal
from numbers import Real
from typing import Any, NamedTuple

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow

from protee._arrays import ArrayView
from protee._fingerprint import freeze
from protee._numbers import python_number
from protee.paths import _finite

#: The architecture of the interpreter on Windows, by its platform tag.
_WINDOWS = {
    "win-amd64": "amd64",
    "win-arm64": "arm64",
    "win-arm32": "arm",
    "win32": "x86",
}


def process_platform(system: str, build: str, machine: Callable[[], str]) -> str:
    """The operating system and the processor architecture of the process,
    in lower case: ``"win32, amd64"``, ``"linux, x86_64"``, ``"darwin,
    arm64"``.

    Parameters
    ----------
    system : str
        ``sys.platform``.
    build : str
        ``sysconfig.get_platform()``: on Windows, it names the architecture
        the interpreter, hence the process, was compiled for, from
        ``sys.version``.
    machine : callable
        ``platform.machine``, read elsewhere: from ``os.uname``, the
        architecture the process runs (``x86_64`` under Rosetta). On
        Windows it names the processor, not the process, and may read
        environment variables: it is not called there.
    """
    arch = _WINDOWS.get(build, build) if system == "win32" else machine()
    return f"{system}, {arch.lower()}"


#: The engine of the methods backed by SciPy, recorded in their results:
#: SciPy, its version, the operating system and the processor architecture
#: of the process, for instance ``"scipy 1.18.1 (win32, amd64)"``; not the
#: build of SciPy. No environment variable changes it.
ENGINE = (
    f"scipy {scipy.__version__} "
    f"({process_platform(sys.platform, sysconfig.get_platform(), platform.machine)})"
)

#: Ints below it are floats exactly, and so are their sums below it.
_EXACT = 2**53

#: The types of the items that need no conversion: Python's numbers.
_PLAIN = frozenset({int, bool, float})

#: The largest capacity of SciPy's ``maximum_flow``, which casts the
#: capacities to 32-bit ints without a check and computes the residual
#: capacities in them.
_INT32 = 2**31 - 1

#: Capacities are read clipped at it: a clipped value is beyond the limit,
#: and so is every sum that holds it; the sums of at most ``2**31`` of them
#: stay within 64 bits.
_CLIP = 2**31

#: The end of every refusal of the domain of ``dinic_csgraph``.
_BEYOND_INT32 = (
    "beyond 2**31 - 1: SciPy's maximum_flow computes in 32-bit ints without "
    "checking them, and returns a zero or a wrong flow beyond, without error; "
    "use dinic, exact on ints of any size"
)


class CsgraphDomainError(ValueError):
    """Numbers outside the domain of a method that calls SciPy.

    SciPy computes in 64-bit floats: the method refuses the numbers it
    would round (a fraction, a decimal, ints whose sums reach ``2**53``,
    an int beyond ``2**53`` among floats), and a method in pure Python,
    which reads them as given, stays available: of the
    same algorithm (``dijkstra`` for ``dijkstra_csgraph``,
    ``successive_shortest_paths`` for ``successive_shortest_paths_csgraph``),
    or of another (``network_simplex`` for the assignment by
    ``jonker_volgenant``). A ``ValueError``, so that a caller may fall back
    on that method explicitly, as the minimum cost flow methods backed by
    SciPy do for their support maximum flow (``dinic_csgraph``, then
    ``dinic``).
    """


class Paths(NamedTuple):
    """What :func:`shortest_paths` found, and its work."""

    distance: list[int | float]
    predecessor: list[int]
    counters: dict[str, int]


def excluded_mask(m: int, excluded: Collection[int]) -> NDArray[np.bool_]:
    """One flag per arc: ``True`` for an excluded arc.

    Raises
    ------
    ValueError
        If an excluded arc does not exist.
    """
    skip = np.zeros(m, dtype=np.bool_)
    for a in excluded:
        if not 0 <= a < m:
            raise ValueError(f"excluded arc {a} does not exist")
        skip[operator.index(a)] = True
    return skip


def _numbers(items: Sequence[object]) -> NDArray[Any]:
    """``items`` as an array, each read as a Python number
    (:func:`~protee._numbers.python_number`), never promoted from one to
    another as NumPy would (an int and an int beyond ``2**63`` to a float):
    ints only (booleans included), ``int64``, or objects when one is beyond
    64 bits; floats only, ``float64``; ints and floats, or another item (a
    fraction, a decimal, a ``longdouble``), objects."""
    kinds = set(map(type, items))
    if not kinds <= _PLAIN:
        items = [python_number(x) for x in items]
        kinds = set(map(type, items))
    if kinds <= {int, bool}:
        try:
            return np.array(items, dtype=np.int64)
        except OverflowError:  # an int beyond 64 bits
            pass
    elif kinds == {float}:
        return np.array(items, dtype=np.float64)
    return np.fromiter(items, dtype=object, count=len(items))


def weight_array(weight: object, m: int) -> NDArray[Any]:
    """The weights as an array of one dimension, one per arc.

    A NumPy array of booleans, ints or floats (``longdouble`` apart) is
    kept as it is. The items of another array, or of a sequence, are read
    as Python numbers, each as it is (:func:`_numbers`): never promoted by
    NumPy from one to another, so that the domain sees the numbers given.

    Raises
    ------
    ValueError
        If the weights do not have one dimension, or not ``m`` values.
    """
    if isinstance(weight, np.ndarray):
        w = weight
    elif isinstance(weight, list | tuple) and set(map(type, weight)) <= _PLAIN:
        w = _numbers(weight)  # a sequence of Python numbers: flat
    else:
        w = np.asarray(weight, dtype=object)
    if w.ndim != 1:
        raise ValueError(
            f"expected {m} weights in one dimension, got an array of shape {w.shape}"
        )
    if len(w) != m:
        raise ValueError(f"expected {m} weights, got {len(w)}")
    if w.dtype.kind in "biuf" and w.dtype.char != "g":
        return w
    return _numbers(list(w))


def as_given(weight: Sequence[object] | NDArray[Any]) -> object:
    """A copy of the weights as given, for the fingerprint of the inputs: a
    NumPy array, frozen; a sequence, as a tuple. Both fingerprint as the
    list of their values."""
    if isinstance(weight, np.ndarray):
        return freeze(weight)
    return tuple(weight)


def _first(flags: NDArray[np.bool_]) -> int | None:
    found = np.flatnonzero(flags)
    return int(found[0]) if found.size else None


#: The start of every refusal of the domain of ``dijkstra_csgraph``.
_DIJKSTRA = "dijkstra_csgraph computes in floats: "


def _overflows() -> ValueError:
    return ValueError(
        "the absolute weights sum beyond the float range: "
        "the sum along a path could overflow"
    )


def _int_sum_refusal(total: int) -> str | None:
    """The refusal of int weights of the arcs not excluded summing to
    ``total``, or ``None`` below ``2**53``."""
    if total < _EXACT:
        return None
    return (
        f"{_DIJKSTRA}the int weights of the arcs not excluded sum to {total}, at "
        "least 2**53; use dijkstra, exact on ints of any size"
    )


def _items_refusal(items: Sequence[Any], skip: Sequence[bool]) -> str | None:
    """:func:`dijkstra_refusal` of weights held as Python objects: ints,
    one of them beyond 64 bits; ints and floats; or other numbers (a
    fraction, a decimal, a ``longdouble``).

    First the checks of ``dijkstra``, in its order, so that a refusal of
    the domain, which points to it, only comes for weights its checks
    accept (a decimal does not mix with floats or fractions in its sums
    either): every weight a real number and finite, excluded or not; the
    absolute weights of the arcs not excluded, when one is not an int,
    summing within the float range; every weight non-negative. Then the
    domain, decided over the arcs not excluded only, the others being
    never read.
    """
    for a, x in enumerate(items):
        real = isinstance(x, Real | Decimal)  # Any, as dijkstra reads it
        if not real:
            raise TypeError(f"the weight of arc {a} must be a real number, got {x!r}")
        if not _finite(x, a):
            raise ValueError(f"the weight of arc {a} is not finite: {x}")
    pairs = enumerate(zip(items, skip, strict=True))
    used = [(a, x) for a, (x, barred) in pairs if not barred]
    if not all(isinstance(x, int) for _, x in used):
        # As dijkstra: the float sum of the absolute weights used.
        try:
            bound = sum(abs(float(x)) for _, x in used)
        except OverflowError:  # an int beyond the float range
            raise _overflows() from None
        if not math.isfinite(bound):
            raise _overflows()
    for a, x in enumerate(items):
        if x < 0:
            raise ValueError(
                f"the weight of arc {a} is negative ({x}): use bellman_ford"
            )
    for a, x in used:
        if not isinstance(x, int | float):
            return (
                f"{_DIJKSTRA}the weight of arc {a} is a {type(x).__name__}; use "
                "dijkstra, exact on ints, fractions and decimals"
            )
    if not any(isinstance(x, float) for _, x in used):
        return _int_sum_refusal(sum(x for _, x in used))
    for a, x in used:
        if not isinstance(x, float) and x > _EXACT:
            return (
                f"{_DIJKSTRA}weights that hold a float are read as floats, and the "
                f"int weight of arc {a}, {x}, is beyond 2**53, where floats do not "
                "hold every int; use dijkstra, which adds the weights as given"
            )
    return None


def dijkstra_refusal(w: NDArray[Any], skip: NDArray[np.bool_]) -> str | None:
    """Why ``dijkstra_csgraph`` refuses the weights ``w``, or ``None`` when
    they are in its domain.

    The domain, decided over the arcs not excluded only, which SciPy reads:
    ints (booleans included) whose sum stays below ``2**53``, so that every
    sum SciPy computes along a path is exact; or floats (``float64`` and
    narrower). Weights that hold a float are read as floats: each int must
    be at most ``2**53``, which a float holds. Refused: ints whose sum
    reaches ``2**53``, an int beyond ``2**53`` among floats, a fraction, a
    decimal, a ``longdouble``. The weight of an excluded arc, never read,
    only needs what ``dijkstra`` needs: a real number, non-negative and
    finite.

    Parameters
    ----------
    w : ndarray
        The weights, from :func:`weight_array`.
    skip : ndarray of bool
        The excluded arcs, from :func:`excluded_mask`.

    Raises
    ------
    ValueError
        For weights that ``dijkstra`` refuses as well, checked first and
        in its order: a weight not finite; weights of the arcs not
        excluded, one of them not an int, whose absolute sum is beyond the
        float range; a weight negative.
    TypeError
        For a weight that is not a real number, as ``dijkstra``.
    """
    kind = w.dtype.kind
    if kind == "O":
        return _items_refusal(w.tolist(), skip.tolist())
    used = w[~skip]
    if kind == "f":
        if (a := _first(~np.isfinite(w))) is not None:
            raise ValueError(f"the weight of arc {a} is not finite: {w[a].item()}")
        # As dijkstra, before the signs: every value computed along a path
        # is at most this sum.
        with np.errstate(over="ignore"):
            bound = float(np.sum(np.abs(used), dtype=np.float64))
        if not math.isfinite(bound):
            raise _overflows()
    if (a := _first(w < 0)) is not None:
        raise ValueError(
            f"the weight of arc {a} is negative ({w[a].item()}): use bellman_ford"
        )
    if kind == "f":
        return None
    # A value computed along a path, d[u] + w[a], sums a simple path to u
    # and an arc that leaves u, not on it: at most the sum of the weights.
    # Summed exactly, by halves of 32 bits (m < 2**31: no half overflows).
    u = used.astype(np.uint64)
    high = int(np.sum(u >> 32, dtype=np.uint64))
    low = int(np.sum(u & 0xFFFFFFFF, dtype=np.uint64))
    return _int_sum_refusal((high << 32) + low)


def float_weights(
    w: NDArray[Any], skip: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], bool]:
    """The weights as SciPy reads them, 64-bit floats, and whether they are
    ints (the distances are then ints).

    Without checks: weights in the domain of :func:`dijkstra_refusal`, so
    that every weight of an arc not excluded is a float exactly. Whether
    the weights are ints is decided over the arcs not excluded: an array
    of floats whose arcs are all excluded gives ints, as ``dijkstra``. In
    an array of objects, an excluded arc, which SciPy never reads, is at
    0: it may hold a fraction, a decimal, or an int beyond the float range.
    """
    if w.dtype.kind != "O":
        return w.astype(np.float64), w.dtype.kind != "f" or bool(skip.all())
    pairs = list(zip(w.tolist(), skip.tolist(), strict=True))
    values = (0 if barred else x for x, barred in pairs)
    found = np.fromiter(values, dtype=np.float64, count=len(pairs))
    return found, not any(isinstance(x, float) for x, barred in pairs if not barred)


def _rows(
    view: ArrayView, keep: NDArray[np.bool_]
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """``indptr`` and ``indices`` of the arcs that ``keep`` flags, in the
    order of the compressed rows."""
    count = np.zeros(len(keep) + 1, dtype=np.int32)
    np.cumsum(keep, dtype=np.int32, out=count[1:])
    return count[view.indptr], view.indices[keep]


def _distances(
    view: ArrayView,
    w64: NDArray[np.float64],
    skip: NDArray[np.bool_],
    roots: NDArray[np.int32],
) -> NDArray[np.float64]:
    """SciPy's distances from the ``roots`` (sorted), on the arcs not
    skipped: one call to SciPy."""
    n = len(view.indptr) - 1
    data = w64[view.order]
    if skip.any():
        keep = ~skip[view.order]
        indptr, indices = _rows(view, keep)
        data = data[keep]
    else:
        indptr, indices = view.indptr, view.indices
    weighted = csr_array((data, indices, indptr), shape=(n, n))
    return dijkstra(weighted, directed=True, indices=roots, min_only=True)


def _check_minimal(
    view: ArrayView,
    w64: NDArray[np.float64],
    skip: NDArray[np.bool_],
    roots: NDArray[np.int32],
    d: NDArray[np.float64],
    what: str = "arc",
) -> None:
    """SciPy's distances ``d`` from the ``roots`` are minimal: every root at
    0, every distance non-negative (``inf`` for a node SciPy did not
    reach), and no arc not skipped, from a node at a finite distance,
    reaching its head below the distance of that head, in floats. By
    induction along a shortest path, each distance is then at most the
    least fixed point of ``d[v] = min(d[u] + w)``.

    SciPy's distances are that least fixed point, the sums rounded as
    here: a correct answer always passes.

    Raises
    ------
    RuntimeError
        If a root is not at 0, a distance is negative or NaN, or an arc
        reaches its head below its distance.
    """
    if (r := _first(d[roots] != 0)) is not None:
        s = int(roots[r])
        raise RuntimeError(
            f"SciPy's distances are not minimal: source {s} is at {d[s].item()}"
        )
    if (v := _first(~(d >= 0))) is not None:
        raise RuntimeError(
            f"SciPy's distances are not minimal: node {v} is at {d[v].item()}"
        )
    du = d[view.tails]
    with np.errstate(over="ignore"):  # an arc skipped may overflow
        through = du + w64
    shorter = ~skip & np.isfinite(du) & (through < d[view.heads])
    if (a := _first(shorter)) is not None:
        v = int(view.heads[a])
        raise RuntimeError(
            f"SciPy's distances are not minimal: node {v} is at {d[v].item()}, "
            f"but {what} {a} reaches it at {through[a].item()}"
        )


def _canonical(
    view: ArrayView,
    w64: NDArray[np.float64],
    skip: NDArray[np.bool_],
    roots: NDArray[np.int32],
    d: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    """The tight arcs and the predecessors of the canonical shortest path
    tree of the distances ``d`` from the ``roots``: one call to SciPy (see
    :func:`shortest_paths`).

    Raises
    ------
    RuntimeError
        If a node at a finite distance has no tight path from a root.
    """
    n = len(view.indptr) - 1
    m = len(view.tails)
    du = d[view.tails]
    with np.errstate(over="ignore"):  # an arc skipped may overflow
        tight = ~skip & np.isfinite(du) & (du + w64 == d[view.heads])
    indptr, indices = _rows(view, tight[view.order])
    ones = np.ones(len(indices), dtype=np.float64)
    hops = csr_array((ones, indices, indptr), shape=(n, n))
    h = dijkstra(hops, directed=True, indices=roots, min_only=True, unweighted=True)
    if (v := _first(np.isfinite(d) & ~np.isfinite(h))) is not None:
        raise RuntimeError(
            "SciPy's distances do not close on the weights: "
            f"node {v} has no tight path from a source"
        )
    # A tight arc into a root never qualifies: h is 0 there, at least 1 at
    # its tail.
    candidates = np.flatnonzero(tight & (h[view.tails] + 1 == h[view.heads]))
    pred = np.full(n, m, dtype=np.int64)
    np.minimum.at(pred, view.heads[candidates], candidates)
    pred[pred == m] = -1
    return tight, pred


def shortest_paths(
    view: ArrayView,
    w: NDArray[Any],
    skip: NDArray[np.bool_],
    sources: Sequence[int],
) -> Paths:
    """Distances by SciPy's Dijkstra, and the canonical shortest path tree.

    Without checks: weights from :func:`weight_array` in the domain of
    :func:`dijkstra_refusal`, existing sources. An arc ``a = (u, v)`` not
    excluded is tight when ``d[u]`` is finite and ``d[u] + w[a] == d[v]``
    in floats (exact for ints in the domain); the depth ``h[v]`` of a node
    is the least number of tight arcs from a source to it. The predecessor
    of a node reached that is not a source is the tight arc ``(u, v)`` of
    smallest index such that ``h[u] = h[v] - 1``; ``-1`` for a source and
    an unreached node.

    The distances are unique (the least fixed point of the relaxation, for
    non-negative weights and a rounding that never decreases a sum): the
    tree depends on the inputs only, not on how SciPy breaks ties. Each arc
    of it is tight, so that the weights of a path, summed from left to
    right, give the distance of its end; the depth increases by one along
    it, so it has no cycle, even through cycles of weight zero.

    SciPy's distances are checked, in two steps that together prove them
    the least fixed point: minimal (every source at 0, no distance
    negative, no arc reaching its head below its distance,
    :func:`_check_minimal`), and each the length of a path (every node at a
    finite distance has a tight path from a source).

    Counters: ``csgraph_calls`` (2: the distances, then the depths),
    ``csr_arcs`` (the arcs given to SciPy, those not excluded),
    ``reached_nodes`` (at a finite distance, the sources included) and
    ``tight_arcs``.

    Raises
    ------
    RuntimeError
        If an arc reaches its head below its distance, or a node at a
        finite distance has no tight path from a source: SciPy's distances
        are not the shortest ones (never expected).
    """
    m = len(view.tails)
    w64, ints = float_weights(w, skip)
    # Without weights, the sources are at the int 0, as for dijkstra.
    ints = ints or m == 0
    roots = np.array(sorted(sources), dtype=np.int32)
    d = _distances(view, w64, skip, roots)
    _check_minimal(view, w64, skip, roots, d)
    reached = np.isfinite(d)
    tight, pred = _canonical(view, w64, skip, roots, d)
    distance: list[int | float]
    if ints:
        distance = np.where(reached, d, 0).astype(np.int64).tolist()
        for v in np.flatnonzero(~reached).tolist():
            distance[v] = math.inf
    else:
        distance = d.tolist()
    counters = {
        "csgraph_calls": 2,
        "csr_arcs": m - int(np.count_nonzero(skip)),
        "reached_nodes": int(np.count_nonzero(reached)),
        "tight_arcs": int(np.count_nonzero(tight)),
    }
    return Paths(distance, pred.tolist(), counters)


# --- maximum flow ------------------------------------------------------------


class FlowNetwork(NamedTuple):
    """A maximum flow instance in arrays, its capacities summed by ordered
    pair of nodes as SciPy's ``maximum_flow`` reads them.

    Built by :func:`flow_network`; checked by :func:`max_flow_refusal` or
    :func:`feasibility_refusal`; solved by :func:`max_flow_arrays`.

    Attributes
    ----------
    n, source, target : int
    tails, heads : ndarray of int64
        The arcs.
    given : sequence of int or None
        The capacities as given: non-negative Python ints, ``None`` for an
        arc without capacity. The messages of a refusal read them, exact.
    capacity : ndarray of int64
        One per arc, clipped at ``2**31``: the stand-in for an arc without
        capacity.
    free : ndarray of bool
        The arcs without capacity.
    reach : ndarray of bool
        The nodes that the arcs without capacity reach from the source.
    stand_in : int
        The capacity of the arcs without capacity: that of the cut around
        ``reach``, clipped at ``2**31``.
    arcs : ndarray of int64
        The arcs that are not loops, by pair of nodes, then by index.
    group : ndarray of int64
        For each item of ``arcs``, the index of its pair.
    before : ndarray of int64
        For each item of ``arcs``, the capacity of the arcs of its pair
        that come before it.
    keys : ndarray of int64
        ``tail * n + head`` of each pair, increasing.
    pair_capacity : ndarray of int64
        The capacity of each pair: the sum of those of its arcs.
    searches : int
        The calls to SciPy made to build the network.
    """

    n: int
    source: int
    target: int
    tails: NDArray[np.int64]
    heads: NDArray[np.int64]
    given: Sequence[int | None]
    capacity: NDArray[np.int64]
    free: NDArray[np.bool_]
    reach: NDArray[np.bool_]
    stand_in: int
    arcs: NDArray[np.int64]
    group: NDArray[np.int64]
    before: NDArray[np.int64]
    keys: NDArray[np.int64]
    pair_capacity: NDArray[np.int64]
    searches: int


class MaxFlow(NamedTuple):
    """What :func:`max_flow_arrays` found, and its work."""

    value: int
    flow: list[int]
    side: frozenset[int]
    counters: dict[str, int]


class _Excess(NamedTuple):
    """The first pair of nodes beyond the limit of SciPy's maximum flow."""

    tail: int
    head: int
    total: int
    stand_in: int | None


def _reached(
    n: int, rows: NDArray[np.int64], cols: NDArray[np.int64], root: int
) -> NDArray[np.bool_]:
    """The nodes that the arcs ``rows[i] -> cols[i]`` reach from ``root``,
    by SciPy's breadth-first search, as one flag per node."""
    order = np.argsort(rows, kind="stable")
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(rows, minlength=n), dtype=np.int32, out=indptr[1:])
    ones = np.ones(len(rows), dtype=np.float64)
    graph = csr_array((ones, cols[order].astype(np.int32), indptr), shape=(n, n))
    found = breadth_first_order(graph, root, directed=True, return_predecessors=False)
    reached = np.zeros(n, dtype=np.bool_)
    reached[found] = True
    return reached


def _capacity_array(capacity: Sequence[int | None]) -> NDArray[np.int64]:
    """The capacities as int64, clipped at ``2**31``; ``-1`` for none."""
    try:
        found = np.array(capacity, dtype=np.int64)
    except (TypeError, OverflowError):  # an arc without capacity, a large int
        return np.fromiter(
            (-1 if c is None else min(c, _CLIP) for c in capacity),
            dtype=np.int64,
            count=len(capacity),
        )
    return np.minimum(found, _CLIP)


def flow_network(
    n: int,
    tails: NDArray[np.int64],
    heads: NDArray[np.int64],
    capacity: Sequence[int | None],
    source: int,
    target: int,
) -> FlowNetwork:
    """A maximum flow instance prepared for SciPy, without solving it.

    The arcs without capacity stand for a finite one: ``reach`` is the set
    of the nodes they reach from the source, and the arcs that leave it all
    have a capacity, whose sum is that of a cut. It bounds the value of the
    maximum flow, and a maximum flow without circuit carries at most its
    value on each arc: taking that sum for the arcs without capacity
    changes neither the value nor the minimum cuts.

    Parameters
    ----------
    n : int
        The nodes, fewer than ``2**31``.
    tails, heads : ndarray of int64
        The arcs.
    capacity : sequence of int or None
        Non-negative ints, ``None`` for no capacity: checked by the caller.
    source, target : int
        Two distinct nodes, checked by the caller.

    Raises
    ------
    ValueError
        If ``n`` is ``2**31`` or more, or a path of arcs without capacity
        joins the source to the target (the flow is unbounded).
    """
    if n >= _CLIP:
        raise ValueError(
            f"the maximum flow by SciPy takes fewer than 2**31 nodes, got {n}"
        )
    cap = _capacity_array(capacity)
    free = cap < 0
    reach = np.zeros(n, dtype=np.bool_)
    reach[source] = True
    searches = 0
    if free.any():
        reach = _reached(n, tails[free], heads[free], source)
        searches = 1
        if reach[target]:
            raise ValueError(
                "unbounded: a path of arcs without capacity joins the source to the target"
            )
    leaving = ~free & reach[tails] & ~reach[heads]
    stand_in = min(int(np.sum(cap[leaving], dtype=np.int64)), _CLIP)
    cap[free] = stand_in
    inner = np.flatnonzero(tails != heads)
    key = tails[inner] * n + heads[inner]
    order = np.argsort(key, kind="stable")  # by pair, then by arc index
    arcs = inner[order]
    key = key[order]
    first = np.ones(len(key), dtype=np.bool_)
    first[1:] = key[1:] != key[:-1]
    starts = np.flatnonzero(first)
    group = np.cumsum(first, dtype=np.int64) - 1
    total = np.zeros(len(arcs) + 1, dtype=np.int64)
    np.cumsum(cap[arcs], out=total[1:])
    ends = np.append(starts[1:], len(arcs))
    return FlowNetwork(
        n=n,
        source=source,
        target=target,
        tails=tails,
        heads=heads,
        given=capacity,
        capacity=cap,
        free=free,
        reach=reach,
        stand_in=stand_in,
        arcs=arcs,
        group=group,
        before=total[:-1] - total[starts][group],
        keys=key[starts],
        pair_capacity=total[ends] - total[starts],
        searches=searches,
    )


def _excess(network: FlowNetwork) -> _Excess | None:
    """The first pair of nodes, in the order of the keys, whose capacities
    in both directions sum beyond ``2**31 - 1``, or ``None``.

    SciPy computes the residual capacity of an arc ``u -> v`` as its
    capacity minus its flow, in 32-bit ints: once the arcs ``v -> u``
    carry their capacity, it reaches the capacities of both directions.
    """
    n, keys, pair = network.n, network.keys, network.pair_capacity
    if not len(pair) or pair.max() <= _INT32 // 2:
        return None  # no two pairs can sum beyond
    back = (keys % n) * n + keys // n
    at = np.minimum(np.searchsorted(keys, back), max(len(keys) - 1, 0))
    both = pair + np.where(keys[at] == back, pair[at], 0)
    i = _first(both > _INT32)
    if i is None:
        return None
    u, v = divmod(int(keys[i]), n)
    tails, heads = network.tails, network.heads
    between = np.flatnonzero(
        ((tails == u) & (heads == v)) | ((tails == v) & (heads == u))
    ).tolist()
    values = [network.given[a] for a in between]
    if None not in values:
        return _Excess(u, v, sum(c for c in values if c is not None), None)
    # Exact, as given: the stand-in of the network is clipped.
    free, reach = network.free, network.reach
    leaving = np.flatnonzero(~free & reach[tails] & ~reach[heads]).tolist()
    stand_in = sum(c for a in leaving if (c := network.given[a]) is not None)
    finite = sum(c for c in values if c is not None)
    return _Excess(u, v, finite + values.count(None) * stand_in, stand_in)


def max_flow_refusal(network: FlowNetwork) -> str | None:
    """Why ``dinic_csgraph`` refuses the maximum flow ``network``, or
    ``None`` when it is in its domain.

    The domain: between two nodes, the capacities of the arcs in both
    directions sum to at most ``2**31 - 1``, the arcs without capacity
    standing for the capacity of the cut around the nodes they reach from
    the source. SciPy casts the capacities to 32-bit ints without a check,
    sums those of parallel arcs, and computes residual capacities in them:
    beyond, it returns a zero or a wrong flow, without error.
    """
    found = _excess(network)
    if found is None:
        return None
    u, v, total, stand_in = found
    standing = (
        ""
        if stand_in is None
        else f", the arcs without capacity standing for {stand_in}, the capacity "
        "of the cut around the nodes they reach from the source"
    )
    return (
        f"dinic_csgraph: the capacities of the arcs between nodes {u} and {v}, "
        f"both directions together, sum to {total}{standing}, {_BEYOND_INT32}"
    )


def feasibility_refusal(network: FlowNetwork, n: int) -> str | None:
    """Why ``dinic_csgraph`` refuses the feasibility ``network`` of a flow
    problem of ``n`` nodes, or ``None`` when it is in its domain.

    The network of :func:`max_flow_refusal`, built from the problem: lower
    bounds removed, a super-source ``n`` and a super-sink ``n + 1``. The
    domain, in the terms of the problem, once the lower bounds are removed:
    between two nodes, the upper minus lower bounds in both directions sum
    to at most ``2**31 - 1``, the arcs without upper bound standing for the
    total supply; and so do each supply and each demand.
    """
    found = _excess(network)
    if found is None:
        return None
    u, v, total, stand_in = found
    if u == n:
        what = f"node {v} has a supply of {total} once the lower bounds are removed"
    elif v == n + 1:
        what = f"node {u} has a demand of {total} once the lower bounds are removed"
    else:
        standing = (
            ""
            if stand_in is None
            else f", the arcs without upper bound standing for {stand_in}, the "
            "total supply once the lower bounds are removed"
        )
        what = (
            f"the upper minus lower bounds of the arcs between nodes {u} and {v}, "
            f"both directions together, sum to {total}{standing}"
        )
    return f"dinic_csgraph: {what}, {_BEYOND_INT32}"


def pair_matrix(network: FlowNetwork) -> csr_array[np.int32]:
    """The matrix of the capacities of the pairs of nodes, canonical (rows
    and columns sorted, no duplicate), in the 32-bit ints SciPy reads."""
    n, keys = network.n, network.keys
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(keys // n, minlength=n), dtype=np.int32, out=indptr[1:])
    data = network.pair_capacity.astype(np.int32)
    return csr_array((data, (keys % n).astype(np.int32), indptr), shape=(n, n))


def max_flow_arrays(network: FlowNetwork) -> MaxFlow:
    """A maximum flow by SciPy's Dinic, the flow of each arc and the source
    side of a minimum cut, checked against each other.

    Without checks: a network in the domain of :func:`max_flow_refusal`.

    1. SciPy solves the flow on the pairs of nodes; its flow ``F`` is net
       (``F[u, v] = -F[v, u]``): the pair ``u -> v`` carries ``max(F[u, v],
       0)``.
    2. protee shares it among the arcs of the pair by increasing index,
       each up to its capacity; a loop carries nothing.
    3. The source side is the set of the nodes reached from the source in
       the residual network of that flow, an arc without capacity being
       always open forward. It is the same for every maximum flow: the
       smallest source side of a minimum cut.
    4. The check: the flow is conserved and has SciPy's value, the target
       is not on the source side, and the arcs that leave it have
       capacities summing to the value. The flow is then maximum and the
       cut minimum (weak duality), whatever SciPy did.

    Counters: ``csgraph_calls`` (the maximum flow, the search of the
    source side, and that of the nodes that the arcs without capacity
    reach from the source when there are such arcs), ``node_pairs`` (the
    entries of the matrix of capacities given to SciPy: ordered pairs of
    distinct nodes joined by an arc) and ``reached_nodes`` (the nodes of
    the source side).

    Raises
    ------
    RuntimeError
        If the check fails: SciPy's flow is not a maximum flow (never
        expected in the domain).
    """
    n, s, t = network.n, network.source, network.target
    tails, heads, cap = network.tails, network.heads, network.capacity
    keys = network.keys
    found = maximum_flow(pair_matrix(network), s, t, method="dinic")
    value = int(found.flow_value)
    net = found.flow
    entries = np.repeat(np.arange(n, dtype=np.int64), np.diff(net.indptr)) * n
    entries += net.indices
    # The entries of SciPy's flow on a pair of the network; the others are
    # the reverse of a pair, at minus its flow. Its matrix is canonical: a
    # duplicate entry would break the conservation checked below.
    at = np.searchsorted(keys, entries)
    known = at < len(keys)
    known[known] = keys[at[known]] == entries[known]
    pair_flow = np.zeros(len(keys), dtype=np.int64)
    pair_flow[at[known]] = net.data[known]
    arcs = network.arcs
    room = np.maximum(pair_flow, 0)[network.group] - network.before
    flow = np.zeros(len(tails), dtype=np.int64)
    flow[arcs] = np.clip(room, 0, cap[arcs])
    balance = np.zeros(n, dtype=np.int64)
    np.add.at(balance, tails, flow)
    np.subtract.at(balance, heads, flow)
    expected = np.zeros(n, dtype=np.int64)
    expected[s], expected[t] = value, -value
    open_ahead = network.free | (flow < cap)
    open_back = flow > 0
    side = _reached(
        n,
        np.concatenate((tails[open_ahead], heads[open_back])),
        np.concatenate((heads[open_ahead], tails[open_back])),
        s,
    )
    cut = int(np.sum(cap[side[tails] & ~side[heads]], dtype=np.int64))
    conserved = bool(np.array_equal(balance, expected))
    if not (conserved and not side[t] and cut == value):
        raise RuntimeError(
            f"SciPy's maximum flow is not consistent: value {value}, flow out of "
            f"the source {int(balance[s])}, conserved {conserved}, target on the "
            f"source side {bool(side[t])}, cut {cut}"
        )
    counters = {
        "csgraph_calls": network.searches + 2,
        "node_pairs": len(keys),
        "reached_nodes": int(np.count_nonzero(side)),
    }
    return MaxFlow(
        value, flow.tolist(), frozenset(np.flatnonzero(side).tolist()), counters
    )


# --- minimum cost flow -------------------------------------------------------

#: Flows, capacities and supplies below it, and the sums of two of them,
#: stay within 64-bit ints.
_INT62 = 2**62

#: SciPy indexes the edges of a residual network in 32-bit ints.
_EDGES = 2**31


class Residual(NamedTuple):
    """The residual network of a minimum cost flow in standard form (lower
    bounds 0, finite capacities), in arrays: edge ``2a`` goes along arc
    ``a``, edge ``2a + 1`` against it. Built once by
    :func:`residual_network`, solved for many costs by
    :func:`successive_shortest_paths`.

    Attributes
    ----------
    n : int
    tails, heads : ndarray of int64
        The arcs.
    capacity : ndarray of int64
        One per arc.
    supply : ndarray of int64
        One per node.
    edges : ArrayView
        The ``2 m`` edges, in the order of the compressed rows: by tail,
        then by increasing edge index.
    """

    n: int
    tails: NDArray[np.int64]
    heads: NDArray[np.int64]
    capacity: NDArray[np.int64]
    supply: NDArray[np.int64]
    edges: ArrayView


def residual_refusal(
    m: int, capacity: Sequence[int], supply: Sequence[int], big: int | None
) -> str | None:
    """Why ``successive_shortest_paths_csgraph`` refuses a minimum cost
    flow in standard form, or ``None`` when its structure is in the domain.

    The domain: fewer than ``2**30`` arcs (SciPy indexes the ``2 m`` edges
    of the residual network in 32-bit ints); the capacities and the
    absolute supplies summing below ``2**62``, so that every flow, every
    supply left to send and the sum of two of them stay within 64-bit ints.

    Parameters
    ----------
    m : int
        The arcs.
    capacity, supply : sequence of int
        Those of the standard form: upper minus lower bounds, ``big`` for an
        arc without upper bound; the supplies once the lower bounds are
        removed.
    big : int or None
        The capacity of the arcs without upper bound, ``None`` when there
        is none: named by the refusal.
    """
    if 2 * m >= _EDGES:
        return (
            f"successive_shortest_paths_csgraph: the residual network of {m} arcs "
            f"has {2 * m} edges, beyond 2**31 - 1, the 32-bit indices of SciPy; "
            "use successive_shortest_paths"
        )
    total = sum(capacity) + sum(map(abs, supply))
    if total < _INT62:
        return None
    standing = (
        "" if big is None else f" (an arc without upper bound counting for {big})"
    )
    return (
        "successive_shortest_paths_csgraph computes the flow in 64-bit ints: the "
        f"capacities and the absolute supplies, lower bounds removed{standing}, "
        f"sum to {total}, at least 2**62; use successive_shortest_paths, exact on "
        "ints of any size"
    )


def float_ints_refusal(
    method: str, fallback: str, cost: Sequence[object]
) -> str | None:
    """Why ``method``, which reads costs that hold a float as floats,
    refuses an int among them, or ``None``: an int beyond ``2**53`` in
    absolute value, which a float may not hold, wherever it is in the
    list.
    ``fallback`` names the method in pure Python that reads it as given."""
    for a, c in enumerate(cost):
        if isinstance(c, int) and abs(c) > _EXACT:
            return (
                f"{method} reads costs that hold a float as floats, and the int "
                f"cost of arc {a}, {c}, is beyond 2**53 in absolute value, where "
                f"floats do not hold every int; use {fallback}, which reads the "
                "costs as given"
            )
    return None


def costs_refusal(cost: Sequence[int | float]) -> str | None:
    """Why ``successive_shortest_paths_csgraph`` refuses the costs, as
    given (the refusal names them; those of the minimization form have the
    same absolute values), or ``None`` when they are in its domain.

    The domain: ints whose absolute sum ``S`` is below ``2**53 / 3``; or
    costs that hold a float, read as floats, every int among them at most
    ``2**53`` in absolute value, which a float holds
    (:func:`float_ints_refusal`). On ints, every potential stays within
    ``[-S, 0]`` (those of the nodes that still receive flow all equal minus
    the distance of the last target, the cost of a simple path), so that a
    reduced cost ``c - pi[tail] + pi[head]`` stays within ``3 S``, and so
    does every sum SciPy computes along a path: all are exact.
    """
    if not all(isinstance(c, int) for c in cost):
        return float_ints_refusal(
            "successive_shortest_paths_csgraph", "successive_shortest_paths", cost
        )
    total = sum(map(abs, cost))
    if 3 * total < _EXACT:
        return None
    return (
        "successive_shortest_paths_csgraph computes in floats: the int costs sum "
        f"to {total} in absolute value, and 3 times that reaches 2**53; use "
        "successive_shortest_paths, exact on ints of any size"
    )


def residual_network(
    n: int,
    tails: NDArray[np.int64],
    heads: NDArray[np.int64],
    capacity: Sequence[int],
    supply: Sequence[int],
) -> Residual:
    """The residual network of a minimum cost flow in standard form.

    Without checks: a structure in the domain of :func:`residual_refusal`.
    """
    m = len(tails)
    edge_tails = np.empty(2 * m, dtype=np.int64)
    edge_heads = np.empty(2 * m, dtype=np.int64)
    edge_tails[0::2], edge_tails[1::2] = tails, heads
    edge_heads[0::2], edge_heads[1::2] = heads, tails
    order = np.argsort(edge_tails, kind="stable")  # by tail, then by index
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(edge_tails, minlength=n), dtype=np.int32, out=indptr[1:])
    edges = ArrayView(
        tails=edge_tails,
        heads=edge_heads,
        order=order,
        indptr=indptr,
        indices=edge_heads[order].astype(np.int32),
        tails_csr=edge_tails[order],
    )
    return Residual(
        n=n,
        tails=tails,
        heads=heads,
        capacity=np.array(capacity, dtype=np.int64),
        supply=np.array(supply, dtype=np.int64),
        edges=edges,
    )


def check_optimal(
    network: Residual,
    c: NDArray[Any],
    y: NDArray[np.int64],
    pot: NDArray[Any],
    tolerance: float,
) -> None:
    """The flow ``y`` is feasible, and the potentials ``pot`` prove it
    optimal for the costs ``c`` (complementary slackness): exactly on ints,
    within ``tolerance`` on floats.

    Raises
    ------
    RuntimeError
        If not: SciPy's distances did not give an optimal flow (never
        expected in the domain).
    """
    tails, heads, cap = network.tails, network.heads, network.capacity
    balance = np.zeros(network.n, dtype=np.int64)
    np.add.at(balance, tails, y)
    np.subtract.at(balance, heads, y)
    if (v := _first(balance != network.supply)) is not None:
        raise RuntimeError(
            f"SciPy's distances did not give a feasible flow: node {v} sends "
            f"{int(balance[v])} for a supply of {int(network.supply[v])}"
        )
    rc = c - pot[tails] + pot[heads]
    wrong = (y < 0) | (y > cap) | ((y < cap) & (rc < -tolerance))
    wrong |= (y > 0) & (rc > tolerance)
    if (a := _first(wrong)) is not None:
        raise RuntimeError(
            f"SciPy's distances did not give an optimal flow: arc {a} carries "
            f"{int(y[a])} of {int(cap[a])} at the reduced cost {rc[a].item()}"
        )


def successive_shortest_paths(
    network: Residual,
    cost: Sequence[int | float],
    tolerance: float,
    counters: dict[str, int],
) -> tuple[list[int], list[int | float]] | None:
    """Successive shortest paths whose Dijkstra runs are SciPy's.

    The algorithm of ``successive_shortest_paths`` in pure Python (Edmonds
    and Karp, 1972; Tomizawa, 1971), in arrays. The arcs of negative cost
    start saturated, the potentials at zero. Then, while a node has supply
    left to send:

    1. SciPy's Dijkstra from every such node, on the residual edges, each
       at its reduced cost (``c - pi[tail] + pi[head]`` along an arc,
       ``-c - pi[head] + pi[tail]`` against it, raised to 0 if below);
       its distances checked minimal (:func:`_check_minimal`);
    2. the target is the node of demand left of least distance, then of
       least index; when none is reached, the problem is infeasible;
    3. each potential decreases by its distance, at most that of the
       target, as in pure Python;
    4. the path to the target is that of the canonical shortest path tree
       of :func:`shortest_paths` (tight edges, breadth first, smallest edge
       index); it carries the largest flow that its edges, its source and
       its target admit.

    The distances are unique: the flow and the potentials depend on the
    inputs only, not on how SciPy breaks ties. At the end, the flow and the
    potentials are checked against each other (:func:`check_optimal`).

    Without checks: a structure in the domain of :func:`residual_refusal`,
    costs in that of :func:`costs_refusal`.

    Parameters
    ----------
    network : Residual
    cost : sequence of int or float
        The costs of the minimization form, one per arc.
    tolerance : float
        Of the final check, on float costs.
    counters : dict of str to int
        ``augmentations`` and ``csgraph_calls`` (two per augmentation: the
        distances, then the depths of the tree; one more when no target is
        reached), increased in place.

    Returns
    -------
    tuple of list or None
        The optimal flow and potentials, ``None`` when the supplies cannot
        be routed.

    Raises
    ------
    RuntimeError
        If SciPy's distances are not minimal, do not close on the reduced
        costs, or do not give an optimal flow (never expected in the
        domain).
    """
    tails, heads, cap = network.tails, network.heads, network.capacity
    edges = network.edges
    ints = all(isinstance(x, int) for x in cost)
    c = np.array(cost, dtype=np.int64 if ints else np.float64)
    negative = np.flatnonzero(c < 0)
    y = np.zeros(len(tails), dtype=np.int64)
    y[negative] = cap[negative]
    rest = network.supply.copy()  # supply left to send (negative: to receive)
    np.subtract.at(rest, tails[negative], cap[negative])
    np.add.at(rest, heads[negative], cap[negative])
    pot = np.zeros(network.n, dtype=c.dtype)
    w = np.empty(len(edges.tails), dtype=np.float64)
    skip = np.empty(len(edges.tails), dtype=np.bool_)
    while (roots := np.flatnonzero(rest > 0).astype(np.int32)).size:
        # In the order of the pure Python, for the same floats.
        np.maximum(c - pot[tails] + pot[heads], 0, out=w[0::2])
        np.maximum(-c - pot[heads] + pot[tails], 0, out=w[1::2])
        np.greater_equal(y, cap, out=skip[0::2])
        np.less_equal(y, 0, out=skip[1::2])
        d = _distances(edges, w, skip, roots)
        counters["csgraph_calls"] += 1
        _check_minimal(edges, w, skip, roots, d, "edge")
        found = np.flatnonzero((rest < 0) & np.isfinite(d))
        if not found.size:
            return None
        target = int(found[np.argmin(d[found])])
        _, pred = _canonical(edges, w, skip, roots, d)
        counters["csgraph_calls"] += 1
        step = np.minimum(d, d[target])
        pot -= step.astype(np.int64) if ints else step
        path = []
        v = target
        while (e := int(pred[v])) != -1:
            path.append(e)
            v = int(edges.tails[e])
        along = np.array(path, dtype=np.int64)
        arcs = along >> 1
        back = (along & 1).astype(np.bool_)
        room = np.where(back, y[arcs], cap[arcs] - y[arcs])
        delta = min(int(room.min()), int(rest[v]), -int(rest[target]))
        y[arcs] += np.where(back, -delta, delta)
        rest[v] -= delta
        rest[target] += delta
        counters["augmentations"] += 1
    check_optimal(network, c, y, pot, tolerance)
    return y.tolist(), pot.tolist()
