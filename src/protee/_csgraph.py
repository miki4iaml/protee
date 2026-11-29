# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Kernels of the named methods that call ``scipy.sparse.csgraph``.

SciPy computes in 64-bit floats, and works on pairs of nodes: its
``dijkstra`` keeps the cheapest of parallel arcs, and its predecessors
are nodes, whose choice between ties may change with its version. The
kernels check the domain of their method, call SciPy, and rebuild from
its answer what protee returns, independently of SciPy's choices: here,
the canonical shortest path tree of :func:`shortest_paths`.

Every compressed sparse row matrix is built from ``(data, indices,
indptr)``, never from ``(data, (rows, cols))``, which sums the entries of
parallel arcs.

This module imports NumPy and SciPy: the methods import it in their body,
so that ``import protee.paths`` stays light.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Collection, Sequence
from typing import Any, NamedTuple

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from protee._arrays import ArrayView
from protee._fingerprint import freeze
from protee._numbers import python_number

#: The engine of the methods of this module, recorded in their results.
ENGINE = f"scipy {scipy.__version__}"

#: Ints below it are floats exactly, and so are their sums below it.
_EXACT = 2**53


class CsgraphDomainError(ValueError):
    """Numbers outside the domain of a method that calls SciPy.

    SciPy computes in 64-bit floats: the method refuses the numbers it
    would round (a fraction, a decimal, ints whose sums reach ``2**53``),
    and a method in pure Python, exact on them, stays available: of the
    same algorithm (``dijkstra`` for ``dijkstra_csgraph``), or of another
    (``network_simplex`` for the assignment by ``jonker_volgenant``). A
    ``ValueError``, so that a caller may fall back on that method
    explicitly.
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


def weight_array(weight: object, m: int) -> NDArray[Any]:
    """The weights as an array of one dimension, one per arc.

    An array of objects (NumPy numbers, Python ints and floats) is read
    again from the list of its items, as a list of the same values would
    be; an array of objects remains when an item has no NumPy type (a
    fraction, a decimal, an int beyond 64 bits).

    Raises
    ------
    ValueError
        If the weights do not have one dimension, or not ``m`` values.
    """
    w = np.asarray(weight)
    if w.dtype.kind == "O":
        w = np.asarray(w.tolist())
    if w.ndim != 1:
        raise ValueError(
            f"expected {m} weights in one dimension, got an array of shape {w.shape}"
        )
    if len(w) != m:
        raise ValueError(f"expected {m} weights, got {len(w)}")
    return w


def as_given(weight: Sequence[object] | NDArray[Any]) -> object:
    """A copy of the weights as given, for the fingerprint of the inputs: a
    NumPy array, frozen; a sequence, as a tuple. Both fingerprint as the
    list of their values."""
    if isinstance(weight, np.ndarray):
        return freeze(weight)
    return tuple(weight)


def _floats_hold(x: object) -> bool:
    """Whether a float holds ``x`` exactly as a weight: a float, or an int
    below ``2**53`` in absolute value (NumPy's numbers as Python's)."""
    x = python_number(x)
    return type(x) is float or (isinstance(x, int) and abs(x) < _EXACT)


def _outside(w: NDArray[Any]) -> str:
    """The refusal of the first weight of ``w``, an array of objects or of
    numbers that are neither ints nor floats, that no float holds."""
    a, x = next((a, x) for a, x in enumerate(w) if not _floats_hold(x))
    x = python_number(x)
    if isinstance(x, int):
        return (
            f"dijkstra_csgraph computes in floats: the weight of arc {a} is {x}, "
            "beyond 2**53; use dijkstra, exact on ints of any size"
        )
    return (
        f"dijkstra_csgraph computes in floats: the weight of arc {a} is a "
        f"{type(x).__name__}; use dijkstra, exact on ints, fractions and decimals"
    )


def _first(flags: NDArray[np.bool_]) -> int | None:
    found = np.flatnonzero(flags)
    return int(found[0]) if found.size else None


def dijkstra_refusal(w: NDArray[Any], skip: NDArray[np.bool_]) -> str | None:
    """Why ``dijkstra_csgraph`` refuses the weights ``w``, or ``None`` when
    they are in its domain.

    The domain: ints (booleans included) whose sum over the arcs not
    excluded stays below ``2**53``, so that every sum SciPy computes along
    a path is exact; or floats (``float64`` and narrower). Refused: an int
    beyond it, an int beyond 64 bits, a fraction, a decimal, a
    ``longdouble``, any other number.

    Parameters
    ----------
    w : ndarray
        The weights, from :func:`weight_array`.
    skip : ndarray of bool
        The excluded arcs, from :func:`excluded_mask`.

    Raises
    ------
    ValueError
        For weights that ``dijkstra`` refuses as well: a weight not finite
        or negative, or floats whose absolute sum over the arcs not
        excluded is beyond the float range.
    """
    kind = w.dtype.kind
    if kind not in "biuf" or w.dtype.char == "g":
        return _outside(w)
    if kind == "f" and (a := _first(~np.isfinite(w))) is not None:
        raise ValueError(f"the weight of arc {a} is not finite: {w[a].item()}")
    if (a := _first(w < 0)) is not None:
        raise ValueError(
            f"the weight of arc {a} is negative ({w[a].item()}): use bellman_ford"
        )
    used = w[~skip]
    if kind == "f":
        # Every value computed along a path is at most this sum.
        with np.errstate(over="ignore"):
            bound = float(np.sum(used, dtype=np.float64))
        if not math.isfinite(bound):
            raise ValueError(
                "the absolute weights sum beyond the float range: "
                "the sum along a path could overflow"
            )
        return None
    # A value computed along a path, d[u] + w[a], sums a simple path to u
    # and an arc that leaves u, not on it: at most the sum of the weights.
    # Summed exactly, by halves of 32 bits (m < 2**31: no half overflows).
    u = used.astype(np.uint64)
    high = int(np.sum(u >> 32, dtype=np.uint64))
    low = int(np.sum(u & 0xFFFFFFFF, dtype=np.uint64))
    total = (high << 32) + low
    if total >= _EXACT:
        return (
            "dijkstra_csgraph computes in floats: the int weights of the arcs not "
            f"excluded sum to {total}, at least 2**53; use dijkstra, exact on ints "
            "of any size"
        )
    return None


def _rows(
    view: ArrayView, keep: NDArray[np.bool_]
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """``indptr`` and ``indices`` of the arcs that ``keep`` flags, in the
    order of the compressed rows."""
    count = np.zeros(len(keep) + 1, dtype=np.int32)
    np.cumsum(keep, dtype=np.int32, out=count[1:])
    return count[view.indptr], view.indices[keep]


def shortest_paths(
    view: ArrayView,
    w: NDArray[Any],
    skip: NDArray[np.bool_],
    sources: Sequence[int],
) -> Paths:
    """Distances by SciPy's Dijkstra, and the canonical shortest path tree.

    Without checks: weights in the domain of :func:`dijkstra_refusal`,
    existing sources. An arc ``a = (u, v)`` not excluded is tight when
    ``d[u]`` is finite and ``d[u] + w[a] == d[v]`` in floats (exact for
    ints in the domain); the depth ``h[v]`` of a node is the least number
    of tight arcs from a source to it. The predecessor of a node reached
    that is not a source is the tight arc ``(u, v)`` of smallest index such
    that ``h[u] = h[v] - 1``; ``-1`` for a source and an unreached node.

    The distances are unique (the least fixed point of the relaxation, for
    non-negative weights and a rounding that never decreases a sum): the
    tree depends on the inputs only, not on how SciPy breaks ties. Each arc
    of it is tight, so that the weights of a path, summed from left to
    right, give the distance of its end; the depth increases by one along
    it, so it has no cycle, even through cycles of weight zero.

    Counters: ``csgraph_calls`` (2: the distances, then the depths),
    ``csr_arcs`` (the arcs given to SciPy, those not excluded),
    ``reached_nodes`` (at a finite distance, the sources included) and
    ``tight_arcs``.

    Raises
    ------
    RuntimeError
        If a node at a finite distance has no tight path from a source:
        SciPy's distances do not close on the weights (never expected).
    """
    n = len(view.indptr) - 1
    m = len(view.tails)
    # Without weights, the sources are at the int 0, as for dijkstra.
    ints = w.dtype.kind != "f" or m == 0
    w64 = w.astype(np.float64)
    roots = np.array(sorted(sources), dtype=np.int32)
    data = w64[view.order]
    if skip.any():
        keep = ~skip[view.order]
        indptr, indices = _rows(view, keep)
        data = data[keep]
    else:
        indptr, indices = view.indptr, view.indices
    weighted = csr_array((data, indices, indptr), shape=(n, n))
    d = dijkstra(weighted, directed=True, indices=roots, min_only=True)
    reached = np.isfinite(d)
    du = d[view.tails]
    with np.errstate(over="ignore"):  # an excluded arc may overflow
        tight = ~skip & np.isfinite(du) & (du + w64 == d[view.heads])
    indptr, indices = _rows(view, tight[view.order])
    ones = np.ones(len(indices), dtype=np.float64)
    hops = csr_array((ones, indices, indptr), shape=(n, n))
    h = dijkstra(hops, directed=True, indices=roots, min_only=True, unweighted=True)
    if (v := _first(reached & ~np.isfinite(h))) is not None:
        raise RuntimeError(
            "SciPy's distances do not close on the weights: "
            f"node {v} has no tight path from a source"
        )
    # A tight arc into a source never qualifies: h is 0 there, at least 1
    # at its tail.
    candidates = np.flatnonzero(tight & (h[view.tails] + 1 == h[view.heads]))
    pred = np.full(n, m, dtype=np.int64)
    np.minimum.at(pred, view.heads[candidates], candidates)
    pred[pred == m] = -1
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
