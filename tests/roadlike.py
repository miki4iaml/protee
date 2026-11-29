# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""A road-like digraph of exact size, drawn from a fixed seed.

The tests at scale, the reduced test of the CI and ``measure_scale.py``
share it: a grid of ``side x side`` intersections, Manhattan-like, whose
streets are cut by shape points (nodes of degree 2), with exactly the
requested numbers of nodes and arcs. The reference size is that of a road
network of the routing application: 404,188 nodes and 577,019 arcs
(``side=380``).

- One-way streets alternate: even rows go east, odd rows west; even
  columns go north, odd columns south. The border is then a circuit, and
  the grid is strongly connected.
- The four streets around the source, intersection ``(side/4, side/4)``,
  and the four around the target, ``(3 side/4, 3 side/4)``, are two-way,
  so that three disjoint paths join them; other two-way streets are drawn
  without replacement, and the shape points with replacement.
- Each street has a length drawn uniformly in [5, 200] m, shared between
  its arcs and rounded to the decimetre.
- Numbering: the intersection of row ``r`` and column ``c`` is
  ``r * side + c``, then the shape points street after street. The arcs
  follow the streets (rows, then columns), each in its direction; the
  arcs back along the two-way streets come after them.

The draws come from ``numpy.random.default_rng(seed)``, whose stream may
change with the version of NumPy: tests compare methods with each other,
never with a value of the graph.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from protee.graph import Digraph

#: The seed of the reference graph and of the reduced one (docs/scale.md).
SEED = 20261129


class RoadLike(NamedTuple):
    """A generated graph and its lengths.

    Attributes
    ----------
    graph : Digraph
    length : tuple of float
        In metres, rounded to the decimetre.
    length_dm : tuple of int
        The same lengths in whole decimetres: ints, exact for the methods
        that compute in floats.
    source, target : int
        Two intersections joined by at least three disjoint paths, by arcs
        and by nodes.
    """

    graph: Digraph
    length: tuple[float, ...]
    length_dm: tuple[int, ...]
    source: int
    target: int


def road_like(nodes: int, arcs: int, *, side: int, seed: int) -> RoadLike:
    """A road-like graph of exactly ``nodes`` nodes and ``arcs`` arcs.

    Raises
    ------
    ValueError
        If ``side`` is odd or below 8, the grid has more intersections than
        ``nodes``, or the counts leave too few or too many two-way streets
        (at least the 8 around the source and the target, and shape points
        on one-way streets only when one remains).
    """
    if side % 2 or side < 8:
        raise ValueError(f"side must be even and at least 8, got {side}")
    crossings = side * side
    streets = 2 * side * (side - 1)
    points = nodes - crossings  # shape points
    two_way_units = (arcs - nodes) - streets + crossings
    if points < 0:
        raise ValueError(f"{nodes} nodes are fewer than the {crossings} intersections")
    if two_way_units < 8:
        raise ValueError(f"{arcs} arcs leave fewer than 8 two-way streets")
    two_way_streets = min(streets, two_way_units)
    two_way_points = two_way_units - two_way_streets
    one_way_points = points - two_way_points
    if one_way_points < 0 or (one_way_points and two_way_streets == streets):
        raise ValueError(f"{arcs} arcs are too many for {nodes} nodes")
    rng = np.random.default_rng(seed)

    # Streets: rows (r, c) - (r, c + 1), then columns (r, c) - (r + 1, c),
    # each from its tail to its head in its one-way direction.
    grid = np.arange(crossings, dtype=np.int64).reshape(side, side)
    row = np.repeat(np.arange(side), side - 1)
    east = row % 2 == 0
    west_end, east_end = grid[:, :-1].ravel(), grid[:, 1:].ravel()
    column = np.tile(np.arange(side), side - 1)
    north = column % 2 == 0  # rows are numbered from north to south
    north_end, south_end = grid[:-1, :].ravel(), grid[1:, :].ravel()
    tail = np.concatenate(
        [np.where(east, west_end, east_end), np.where(north, south_end, north_end)]
    )
    head = np.concatenate(
        [np.where(east, east_end, west_end), np.where(north, north_end, south_end)]
    )

    # Two-way streets: the 8 around the source and the target, then a draw.
    rows = side * (side - 1)
    forced = []
    for r, c in ((side // 4, side // 4), (3 * side // 4, 3 * side // 4)):
        forced += [
            r * (side - 1) + c - 1,  # row street from the west
            r * (side - 1) + c,  # row street to the east
            rows + (r - 1) * side + c,  # column street from the north
            rows + r * side + c,  # column street to the south
        ]
    two_way = np.zeros(streets, dtype=np.bool_)
    two_way[forced] = True
    others = np.flatnonzero(~two_way)
    two_way[rng.choice(others, size=two_way_streets - 8, replace=False)] = True

    # Shape points: on two-way streets for the arcs back, the others on
    # one-way streets.
    shape = np.zeros(streets, dtype=np.int64)
    for chosen, count in ((two_way, two_way_points), (~two_way, one_way_points)):
        if count:
            drawn = rng.choice(np.flatnonzero(chosen), size=count)
            shape += np.bincount(drawn, minlength=streets)

    # Each street becomes a chain tail -> p1 -> ... -> pk -> head.
    per_street = shape + 1
    street = np.repeat(np.arange(streets), per_street)
    position = np.arange(len(street)) - np.repeat(
        np.cumsum(per_street) - per_street, per_street
    )
    first = crossings + np.cumsum(shape) - shape
    start = first[street]
    t = np.where(position == 0, tail[street], start + position - 1)
    h = np.where(position == shape[street], head[street], start + position)
    back = two_way[street]
    tails = np.concatenate([t, h[back]])
    heads = np.concatenate([h, t[back]])
    metres = rng.uniform(5.0, 200.0, size=streets) / per_street
    decimetres = np.rint(metres * 10).astype(np.int64)[street]
    length_dm = np.concatenate([decimetres, decimetres[back]])
    assert len(tails) == arcs
    assert int(max(tails.max(), heads.max())) == nodes - 1
    graph = Digraph(nodes, tuple(tails.tolist()), tuple(heads.tolist()))
    return RoadLike(
        graph=graph,
        length=tuple((length_dm / 10).tolist()),
        length_dm=tuple(length_dm.tolist()),
        source=int(grid[side // 4, side // 4]),
        target=int(grid[3 * side // 4, 3 * side // 4]),
    )
