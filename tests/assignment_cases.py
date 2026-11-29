# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Instances and independent oracles for the assignment problem.

- :func:`matrices`: a Hypothesis strategy of small cost matrices, with
  forbidden pairs (``math.inf``), closed columns and capacities;
- :func:`enumeration`: the optimal cost, by every assignment of a small
  matrix; :func:`networkx_value`, by NetworkX's network simplex on the
  bipartite network;
- :func:`check_assignment`, :func:`check_duals` and
  :func:`check_hall_set`: a result recomputed from the matrix,
  independently of the method that found it.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import networkx as nx
from hypothesis import strategies as st

from protee.flow import Assignment
from protee.results import HallSet

type Number = int | float
type Matrix = list[list[Number]]

inf = math.inf


def places(capacity: Sequence[int] | None, width: int) -> list[int]:
    """The capacities, one place per column by default."""
    return [1] * width if capacity is None else list(capacity)


def width_of(rows: Matrix, capacity: Sequence[int] | None) -> int:
    if rows:
        return len(rows[0])
    return 0 if capacity is None else len(capacity)


@st.composite
def matrices(
    draw: st.DrawFn,
    max_rows: int = 5,
    max_columns: int = 4,
    float_costs: bool = False,
) -> tuple[Matrix, list[int] | None]:
    """A small cost matrix, about one pair in four forbidden, and its
    capacities (``None``: one place per column)."""
    r = draw(st.integers(0, max_rows))
    c = draw(st.integers(0, max_columns))
    number: st.SearchStrategy[Number] = (
        st.floats(-4, 9, allow_nan=False, width=32)
        if float_costs
        else st.integers(-4, 9)
    )
    rows: Matrix = [
        [
            inf if draw(st.booleans()) and draw(st.booleans()) else draw(number)
            for _ in range(c)
        ]
        for _ in range(r)
    ]
    capacity = (
        None if draw(st.booleans()) else [draw(st.integers(0, 3)) for _ in range(c)]
    )
    return rows, capacity


def enumeration(rows: Matrix, capacity: Sequence[int] | None) -> Number | None:
    """The least cost of a complete assignment, by enumeration; ``None``
    when there is none. Float costs are summed by ``math.fsum``."""
    cap = places(capacity, width_of(rows, capacity))
    floats = any(isinstance(x, float) and x != inf for row in rows for x in row)
    best: Number | None = None
    admitted = [[j for j, x in enumerate(row) if x != inf] for row in rows]
    for target in itertools.product(*admitted):
        load = Counter(target)
        if any(load[j] > cap[j] for j in load):
            continue
        values = [rows[i][j] for i, j in enumerate(target)]
        value = math.fsum(values) if floats else sum(values)
        if best is None or value < best:
            best = value
    return best


def networkx_value(rows: Matrix, capacity: Sequence[int] | None) -> int | None:
    """The least cost by ``networkx.network_simplex`` on the network of the
    rows (supply 1), the columns and a sink; ``None`` if infeasible. Int
    costs only: NetworkX's network simplex is not meant for floats."""
    width = width_of(rows, capacity)
    cap = places(capacity, width)
    graph: Any = nx.DiGraph()
    graph.add_node("sink", demand=len(rows))
    for j in range(width):
        graph.add_node(("column", j), demand=0)
        graph.add_edge(("column", j), "sink", capacity=cap[j], weight=0)
    for i, row in enumerate(rows):
        graph.add_node(("row", i), demand=-1)
        for j, x in enumerate(row):
            if x != inf:
                assert isinstance(x, int)
                graph.add_edge(("row", i), ("column", j), weight=x)
    try:
        value, _ = nx.network_simplex(graph)
    except nx.NetworkXUnfeasible:
        return None
    return int(value)


def check_assignment(
    rows: Matrix, capacity: Sequence[int] | None, result: Assignment
) -> None:
    """Every row takes one admitted column, no column beyond its places,
    and the cost is the sum of the costs taken."""
    target = result.target
    assert target is not None
    assert len(target) == len(rows)
    cap = places(capacity, width_of(rows, capacity))
    assert all(rows[i][j] != inf for i, j in enumerate(target))
    load = Counter(target)
    assert all(load[j] <= cap[j] for j in load)
    values = [rows[i][j] for i, j in enumerate(target)]
    floats = any(isinstance(x, float) and x != inf for row in rows for x in row)
    assert result.cost == (math.fsum(values) if floats else sum(values))


def close(a: Number, b: Number) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def check_duals(
    rows: Matrix, capacity: Sequence[int] | None, result: Assignment
) -> None:
    """The three properties of optimal dual values (see ``Assignment``):
    exactly for ints, up to a tolerance for floats."""
    assert result.target is not None
    assert result.cost is not None
    u, v = result.row_duals, result.column_duals
    assert u is not None
    assert v is not None
    width = width_of(rows, capacity)
    cap = places(capacity, width)
    assert (len(u), len(v)) == (len(rows), width)
    floats = any(isinstance(x, float) and x != inf for row in rows for x in row)
    if not floats:
        assert all(type(x) is int for x in (*u, *v))
    load = Counter(result.target)
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            if x == inf:
                continue
            reduced = x - u[i] - v[j]
            if result.target[i] == j:
                assert reduced == 0 or (floats and close(reduced, 0))
            else:
                assert reduced >= 0 or (floats and close(reduced, 0))
    for j in range(width):
        assert v[j] <= 0
        if load[j] < cap[j]:
            assert v[j] == 0
    value = sum(u) + sum(k * x for k, x in zip(cap, v, strict=True))
    assert value == result.cost or (floats and close(value, result.cost))


def check_hall_set(rows: Matrix, capacity: Sequence[int] | None, found: object) -> None:
    """A Hall set recomputed from the matrix: its columns are every column
    one of its rows admits, its capacity their places, fewer than its
    rows."""
    assert isinstance(found, HallSet)
    cap = places(capacity, width_of(rows, capacity))
    assert found.rows
    assert list(found.rows) == sorted(set(found.rows))
    assert all(0 <= i < len(rows) for i in found.rows)
    admitted = {j for i in found.rows for j, x in enumerate(rows[i]) if x != inf}
    assert found.columns == tuple(sorted(admitted))
    assert found.capacity == sum(cap[j] for j in found.columns)
    assert found.excess == len(found.rows) - found.capacity > 0
