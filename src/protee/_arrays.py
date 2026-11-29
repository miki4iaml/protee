# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only arrays of a :class:`~protee.graph.Digraph`.

The methods that call SciPy read the graph as NumPy arrays: the view is
built on first demand and kept in the graph, as its fingerprint is (two
threads that build it write equal values). It lives and dies with the
graph: no global cache, and pickling or copying a graph leaves it behind.

This module imports NumPy: the methods import it in their body, so that
``import protee.graph`` and ``import protee.paths`` stay light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from protee.graph import Digraph

#: The arrays index nodes and arcs with 32-bit integers, the index type of
#: ``scipy.sparse.csgraph``, so that no call copies them.
_LIMIT = 2**31


@dataclass(frozen=True, slots=True, eq=False)
class ArrayView:
    """Read-only arrays of a graph, for the methods that call SciPy.

    Attributes
    ----------
    tails, heads : ndarray of int64
        The endpoints of each arc, in arc order.
    order : ndarray of int64
        The arcs in the order of the compressed rows: by tail, then by
        increasing arc index.
    indptr : ndarray of int32
        ``n + 1`` entries: the arcs leaving node ``v`` are
        ``order[indptr[v]:indptr[v + 1]]``.
    indices : ndarray of int32
        ``heads[order]``: the column indices of the compressed rows.
    tails_csr : ndarray of int64
        ``tails[order]``.
    """

    tails: NDArray[np.int64]
    heads: NDArray[np.int64]
    order: NDArray[np.int64]
    indptr: NDArray[np.int32]
    indices: NDArray[np.int32]
    tails_csr: NDArray[np.int64]


def _frozen[T: np.generic](values: NDArray[T]) -> NDArray[T]:
    values.flags.writeable = False
    return values


def _build(graph: Digraph) -> ArrayView:
    n, m = graph.n, graph.m
    if n >= _LIMIT or m >= _LIMIT:
        raise ValueError(
            f"the array view holds fewer than 2**31 nodes and arcs, "
            f"got {n} nodes and {m} arcs"
        )
    tails = np.fromiter(graph.tails, dtype=np.int64, count=m)
    heads = np.fromiter(graph.heads, dtype=np.int64, count=m)
    order = np.fromiter(graph._out, dtype=np.int64, count=m)
    indptr = np.fromiter(graph._out_start, dtype=np.int32, count=n + 1)
    return ArrayView(
        tails=_frozen(tails),
        heads=_frozen(heads),
        order=_frozen(order),
        indptr=_frozen(indptr),
        indices=_frozen(heads[order].astype(np.int32)),
        tails_csr=_frozen(tails[order]),
    )


def array_view(graph: Digraph) -> ArrayView:
    """The array view of ``graph``, built on first demand and kept in it.

    Raises
    ------
    ValueError
        If the graph has ``2**31`` nodes or arcs, or more.
    """
    found = graph._arrays
    if found is None:
        found = _build(graph)
        object.__setattr__(graph, "_arrays", found)
    return found
