# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Kernel of the assignment method ``jonker_volgenant``, by SciPy.

``scipy.optimize.linear_sum_assignment`` (Crouse's variant of the shortest
augmenting path algorithm of Jonker and Volgenant, compiled) computes in
64-bit floats, on a matrix where each column is repeated by its capacity.
It returns no dual values, and, given more rows than columns, assigns
some rows only, without a word: protee never gives it such a matrix, and
recovers the dual values from the residual network of the assignment.

This module imports NumPy and SciPy: the method imports it in its body,
so that ``import protee.flow`` stays light.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from protee.flow._normal import tolerance_for

type Number = int | float

#: The message of SciPy when the rows cannot all be assigned.
_INFEASIBLE = "cost matrix is infeasible"


class Duals(NamedTuple):
    """Dual values of an optimal assignment, and the passes that found
    them."""

    rows: list[Number]
    columns: list[Number]
    passes: int


def repeated_columns(capacity: Sequence[int], r: int) -> list[int]:
    """The column of origin of each column of the repeated matrix: column
    ``j`` appears ``min(capacity[j], r)`` times (beyond ``r``, a place
    never serves)."""
    return [j for j, k in enumerate(capacity) for _ in range(min(k, r))]


def assign(
    rows: Sequence[Sequence[Number]], owner: Sequence[int], capacity: Sequence[int]
) -> list[int] | None:
    """The column of each row in an optimal assignment, by SciPy; ``None``
    when the rows cannot all be assigned.

    Without checks: at least as many repeated columns as rows, and costs in
    the domain of the method. ``math.inf`` marks a forbidden pair. SciPy's
    answer is checked to be an assignment: each row once, no forbidden
    pair, no column beyond its capacity; :func:`dual_values` then proves
    it optimal.

    Raises
    ------
    RuntimeError
        If SciPy does not assign each row once, assigns a forbidden pair,
        or puts more rows in a column than its capacity (never expected).
    """
    r = len(rows)
    cost = np.array(rows, dtype=np.float64).reshape(r, -1)[:, owner]
    try:
        found_rows, found_columns = linear_sum_assignment(cost)
    except ValueError as error:
        if str(error) == _INFEASIBLE:
            return None
        raise
    if not np.array_equal(found_rows, np.arange(r)):
        raise RuntimeError(
            "SciPy's assignment does not assign each row once: it returns the "
            f"rows {np.asarray(found_rows).tolist()}, for {r} rows"
        )
    if not np.isfinite(cost[found_rows, found_columns]).all():
        raise RuntimeError("SciPy's assignment takes a forbidden pair")
    columns = np.asarray(owner, dtype=np.intp)[found_columns]
    load = np.bincount(columns, minlength=len(capacity))
    # At most r rows in a column: a capacity beyond r is read as r.
    places = np.array([min(k, r) for k in capacity], dtype=np.int64)
    over = np.flatnonzero(load > places)
    if over.size:
        j = int(over[0])
        raise RuntimeError(
            f"SciPy's assignment puts {int(load[j])} rows in column {j}, of "
            f"capacity {capacity[j]}"
        )
    return [int(j) for j in columns]


def _network(
    rows: Sequence[Sequence[Number]],
    capacity: Sequence[int],
    target: Sequence[int],
    floats: bool,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[Any]]:
    """The residual network of an assignment: rows ``0..r-1``, columns
    ``r..r+c-1`` and the sink ``r + c``. An arc from row ``i`` to column
    ``j`` for each admitted pair, of cost ``c[i][j]`` (its capacity is
    unbounded); back from ``j`` to ``i`` for an assigned pair, of cost
    ``-c[i][j]``; from a column that is not full to the sink, and from the
    sink to a column that holds a row, of cost 0."""
    r, c = len(rows), len(capacity)
    tails: list[int] = []
    heads: list[int] = []
    weights: list[Number] = []
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            if x != math.inf:
                tails.append(i)
                heads.append(r + j)
                weights.append(x)
    load = [0] * c
    for i, j in enumerate(target):
        load[j] += 1
        tails.append(r + j)
        heads.append(i)
        weights.append(-rows[i][j])
    for j in range(c):
        if load[j] < capacity[j]:
            tails.append(r + j)
            heads.append(r + c)
            weights.append(0)
        if load[j]:
            tails.append(r + c)
            heads.append(r + j)
            weights.append(0)
    dtype = np.float64 if floats else np.int64
    return (
        np.array(tails, dtype=np.intp),
        np.array(heads, dtype=np.intp),
        np.array(weights, dtype=dtype),
    )


def dual_values(
    rows: Sequence[Sequence[Number]],
    capacity: Sequence[int],
    target: Sequence[int],
    floats: bool,
) -> Duals:
    """Dual values of an optimal assignment ``target``: ``u[i] + v[j] <=
    c[i][j]`` on each admitted pair, with equality on the assigned pairs,
    ``v[j] <= 0``, zero for a column that is not full.

    The distances ``phi`` in the residual network (see :func:`_network`)
    from a virtual root, at 0 to every node, by Bellman-Ford in passes over
    every arc at once, until a pass improves nothing (beyond the tolerance
    of the flow methods, 0 for int costs). With ``pi = -phi``, every arc
    has a non-negative reduced cost: ``u[i] = pi[i] - pi[t]`` and ``v[j] =
    min(0, pi[t] - pi[r + j])``. Ints for int costs, in ``int64``: within
    the domain of the method, no sum overflows.

    Raises
    ------
    RuntimeError
        If a pass still improves after ``r + c + 2`` passes: a cycle of
        negative cost in the residual network, so SciPy's assignment is
        not optimal (never expected).
    """
    r, c = len(rows), len(capacity)
    tails, heads, weights = _network(rows, capacity, target, floats)
    tolerance = tolerance_for(weights.tolist()) if floats else 0
    phi = np.zeros(r + c + 1, dtype=weights.dtype)
    passes = 0
    while True:
        passes += 1
        best = phi.copy()
        np.minimum.at(best, heads, phi[tails] + weights)
        improved = best < phi - tolerance
        if not improved.any():
            break
        if passes == r + c + 2:
            raise RuntimeError(
                "SciPy's assignment is not optimal: the residual network has a "
                "cycle of negative cost"
            )
        phi = np.where(improved, best, phi)
    pi = -phi
    sink = pi[r + c]
    u = pi[:r] - sink
    v = np.minimum(0, sink - pi[r : r + c])
    return Duals(u.tolist(), v.tolist(), passes)
