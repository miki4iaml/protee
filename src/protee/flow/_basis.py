# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Reduced costs of many cost vectors on one spanning tree, with NumPy.

The kernel of :func:`protee.flow.diagnostics.basis_optimality`, imported by
it on demand: ``import protee.flow.diagnostics`` stays without NumPy.

The potentials of a tree follow the rule of the network simplex
(:mod:`protee.flow._simplex`): the root at 0, each node at the potential
of its parent plus or minus the cost of the arc that joins them, the
artificial arcs at the big-M cost ``(C + 1) (n + 1)`` of their vector. They
are computed for all the vectors at once, one array operation per level of
the tree; then the reduced costs ``c[a] - pi[tail] + pi[head]`` of the real
arcs out of the tree, one array operation for all.

Int costs stay exact: ``int64`` arrays when every potential and reduced
cost fits (below), arrays of Python ints beyond, slower; float costs are
``float64`` arrays, compared with the tolerance of the network simplex.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from protee.flow._normal import tolerance_for
from protee.flow._simplex import TREE, Basis

type Number = int | float


class Priced(NamedTuple):
    """What :func:`price` finds, one entry per cost vector."""

    breaking: tuple[tuple[int, ...], ...]
    potentials: tuple[tuple[Number, ...], ...]
    levels: int
    priced_arcs: int


type _Index = npt.NDArray[np.intp]
type _Mask = npt.NDArray[np.bool_]


class _Tree(NamedTuple):
    parent: _Index  # the parent of each real node
    column: _Index  # the cost column of the arc to its parent; m: artificial
    up: _Mask  # whether that arc points from the node to its parent
    steps: list[_Index]  # the real nodes, level by level from the root
    out: _Index  # the real arcs out of the tree, increasing
    tails: _Index  # their tails
    heads: _Index  # their heads
    below: _Mask  # whether their flow is below its upper bound
    above: _Mask  # whether their flow is above its lower bound


def fits_int64(largest: int, n: int) -> bool:
    """Whether every potential and reduced cost fits in ``int64``.

    With ``C`` the largest absolute cost, a potential sums the artificial
    cost ``(C + 1) (n + 1)`` (only the first arc from the root can be
    artificial) and at most ``n - 1`` real costs; a reduced cost adds a
    cost and two potentials: ``3 ((C + 1) (n + 1) + n C)`` bounds them.
    """
    return 3 * ((largest + 1) * (n + 1) + n * largest) < 2**63


def price(
    basis: Basis,
    tails: Sequence[int],
    heads: Sequence[int],
    below: Sequence[bool],
    above: Sequence[bool],
    vectors: Sequence[Sequence[Number]],
) -> Priced:
    """The arcs that break the basis, and the potentials, of each vector.

    Parameters
    ----------
    basis : Basis
        The optimal spanning tree, of ``n`` real nodes and a root.
    tails, heads : sequence of int
        The ``m`` real arcs.
    below, above : sequence of bool
        For each real arc, whether the flow of the basis is below its
        upper bound, and above its lower bound.
    vectors : sequence of sequence of int or float
        Costs of the minimization form, checked, ``m`` per vector.

    Returns
    -------
    Priced
        ``breaking``: for each vector, the real arcs out of the tree whose
        reduced cost is negative (beyond the tolerance) while their flow
        is below its upper bound, or positive while it is above its lower
        bound; ``potentials``: the potentials of the real nodes;
        ``levels``: the depth of the tree, the number of array steps;
        ``priced_arcs``: the reduced costs computed, ``K`` times the real
        arcs out of the tree.
    """
    n, m = len(basis.parent) - 1, len(tails)
    depth = np.array(basis.depth[:n], dtype=np.intp)
    levels = int(depth.max()) if n else 0
    order = np.argsort(depth, kind="stable")
    cuts = np.searchsorted(depth[order], np.arange(1, levels + 2))
    out = np.flatnonzero(np.array(basis.state[:m], dtype=np.intp) != TREE)
    tree = _Tree(
        parent=np.array(basis.parent[:n], dtype=np.intp),
        column=np.minimum(np.array(basis.pred[:n], dtype=np.intp), m),
        up=np.array(basis.up[:n], dtype=bool),
        steps=[order[cuts[d] : cuts[d + 1]] for d in range(levels)],
        out=out,
        tails=np.array(tails, dtype=np.intp)[out],
        heads=np.array(heads, dtype=np.intp)[out],
        below=np.array(below, dtype=bool)[out],
        above=np.array(above, dtype=bool)[out],
    )
    breaking: list[tuple[int, ...]] = [()] * len(vectors)
    potentials: list[tuple[Number, ...]] = [()] * len(vectors)
    floats = [any(isinstance(x, float) for x in costs) for costs in vectors]
    for kind in (False, True):
        group = [k for k, f in enumerate(floats) if f is kind]
        if not group:
            continue
        rows = [vectors[k] for k in group]
        found = _price_group(tree, n, m, rows, kind)
        for k, broken, pi in zip(group, *found, strict=True):
            breaking[k] = broken
            potentials[k] = pi
    return Priced(
        tuple(breaking), tuple(potentials), levels, len(vectors) * len(tree.out)
    )


def _price_group(
    tree: _Tree, n: int, m: int, rows: list[Sequence[Number]], floats: bool
) -> tuple[list[tuple[int, ...]], list[tuple[Number, ...]]]:
    """:func:`price` for vectors of one kind: all of int costs, or all with
    a float."""
    tol: Any
    if floats:
        dtype: Any = np.float64
        tol = np.array([[tolerance_for(costs)] for costs in rows])
    else:
        largest = max((abs(int(x)) for costs in rows for x in costs), default=0)
        dtype = np.int64 if fits_int64(largest, n) else object
        tol = 0
    cost = np.array(rows, dtype=dtype).reshape(len(rows), m)
    biggest = np.abs(cost).max(axis=1) if m else np.zeros(len(rows), dtype=dtype)
    artificial = (biggest + 1) * (n + 1)
    full = np.concatenate([cost, artificial[:, None]], axis=1)
    pi = np.zeros((len(rows), n + 1), dtype=dtype)
    for nodes in tree.steps:
        step = full[:, tree.column[nodes]]
        pi[:, nodes] = pi[:, tree.parent[nodes]] + np.where(tree.up[nodes], step, -step)
    reduced = cost[:, tree.out] - pi[:, tree.tails] + pi[:, tree.heads]
    broken = (tree.below & (reduced < -tol)) | (tree.above & (reduced > tol))
    return (
        [tuple(tree.out[row].tolist()) for row in broken],
        [tuple(values) for values in pi[:, :n].tolist()],
    )
