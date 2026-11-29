# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Internal standard form shared by the minimum cost flow methods.

``x = lower + y`` turns the problem into a minimum cost flow in ``y`` with
lower bounds 0, finite capacities and integer supplies. Arcs without an
upper bound get a capacity ``big`` that no optimal flow needs to reach,
once cycles of negative cost and unbounded capacity are ruled out.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass

from protee.flow._problem import FlowProblem
from protee.graph import Digraph
from protee.paths import _bellman_ford
from protee.results import NegativeCycle

type Number = int | float


def tolerance_for(costs: Sequence[Number]) -> float:
    """Zero for integer costs (exact), relative tolerance for float costs."""
    if all(isinstance(c, int) for c in costs):
        return 0.0
    return 1e-9 * max(1.0, max((abs(c) for c in costs), default=0.0))


def check_float_costs(problem: FlowProblem) -> None:
    """Refuse float costs too large for the float sums of the methods.

    The rule of the minimum cost flow methods, and of the check of an
    optimal flow by :func:`protee.constraints.verify_flow`. With ``C`` the
    largest absolute cost, they sum costs along walks of the networks they
    build, of at most ``n + 1`` nodes and ``2 (m + n)`` arcs: Bellman-Ford,
    on the arcs without upper bound and on the residual network, sums walks
    of up to ``2 n m`` arcs; the network
    simplex gives its ``n`` artificial arcs the cost ``(C + 1) (n + 1)``
    and its potentials and reduced costs are sums of at most ``n`` such
    costs; the potentials of successive shortest paths stay within ``n**2
    C``. ``16 (n + 1) (m + n) C`` bounds every such sum: within the float
    range, no sum overflows. A sum that overflowed would hide a negative
    cycle (a distance at ``-inf`` improves no more) or turn reduced costs
    into NaN, and give a wrong status or flow. Int costs sum exactly,
    whatever their size: they are not checked.

    Raises
    ------
    ValueError
        If the costs hold a float and ``16 (n + 1) (m + n)`` times the
        largest absolute cost is beyond the float range.
    """
    check_float_bound(problem.cost, problem.graph.n, problem.graph.m)


def check_float_bound(cost: Sequence[Number], n: int, m: int) -> None:
    """:func:`check_float_costs` of the costs ``cost`` of a network of
    ``n`` nodes and ``m`` arcs, before it is built: the refusal of the
    network simplex of an assignment, which
    :func:`~protee.flow._assignment.jonker_volgenant_refusal` applies before
    it points to that method.

    Raises
    ------
    ValueError
        If the costs hold a float and ``16 (n + 1) (m + n)`` times the
        largest absolute cost is beyond the float range.
    """
    if all(isinstance(c, int) for c in cost):
        return
    largest = max(abs(c) for c in cost)
    if 16 * (n + 1) * (m + n) * largest > sys.float_info.max:
        raise ValueError(
            "the float costs are too large for the flow computations: "
            f"16 (n + 1) (m + n) times the largest absolute cost, {largest!r}, "
            f"is beyond the float range (n = {n} nodes, m = {m} arcs), and a "
            "float sum could overflow; int costs are exact, whatever their size"
        )


@dataclass(slots=True)
class Normal:
    """Minimum cost flow with lower bounds 0 and finite capacities."""

    n: int
    tails: tuple[int, ...]
    heads: tuple[int, ...]
    cap: list[int]
    cost: list[Number]
    supply: list[int]
    lower: tuple[int, ...]
    uncapacitated: tuple[bool, ...]
    big: int
    sign: int
    tolerance: float

    @property
    def m(self) -> int:
        return len(self.tails)

    def flow(self, y: Sequence[int]) -> tuple[int, ...]:
        """Flow of the original problem: ``lower + y``."""
        return tuple(lo + v for lo, v in zip(self.lower, y, strict=True))


def signed_costs(problem: FlowProblem) -> list[Number]:
    """Costs of the minimization form."""
    return list(problem.cost) if problem.sense == "min" else [-c for c in problem.cost]


def shifted_supply(problem: FlowProblem) -> list[int]:
    """Supplies of ``y`` once ``x = lower + y`` is substituted."""
    g = problem.graph
    supply = list(problem.supply)
    for a, (t, h) in enumerate(g.arcs()):
        supply[t] -= problem.lower[a]
        supply[h] += problem.lower[a]
    return supply


def normalize(problem: FlowProblem) -> Normal:
    """Standard form of ``problem`` (see the module docstring)."""
    g = problem.graph
    lower = tuple(problem.lower)
    supply = shifted_supply(problem)
    finite = [
        hi - lo for lo, hi in zip(lower, problem.upper, strict=True) if hi is not None
    ]
    big = sum(b for b in supply if b > 0) + sum(finite) + 1
    cap = [
        big if hi is None else hi - lo
        for lo, hi in zip(lower, problem.upper, strict=True)
    ]
    cost = signed_costs(problem)
    return Normal(
        n=g.n,
        tails=g.tails,
        heads=g.heads,
        cap=cap,
        cost=cost,
        supply=supply,
        lower=lower,
        uncapacitated=tuple(hi is None for hi in problem.upper),
        big=big,
        sign=1 if problem.sense == "min" else -1,
        tolerance=tolerance_for(cost),
    )


class UnboundedCheck:
    """Cycles of arcs without upper bound, for successive cost vectors.

    When the problem is feasible, a cycle of such arcs whose cost improves
    the objective makes it unbounded; without one, an optimum exists. The
    subgraph of these arcs is built once; each cost vector costs one
    Bellman-Ford.
    """

    def __init__(self, problem: FlowProblem) -> None:
        g = problem.graph
        self.keep = [a for a in range(g.m) if problem.upper[a] is None]
        self.graph = Digraph(
            g.n,
            tuple(g.tails[a] for a in self.keep),
            tuple(g.heads[a] for a in self.keep),
        )

    def cycle(self, cost: Sequence[Number]) -> NegativeCycle | None:
        """An improving cycle for ``cost`` (minimization form), or ``None``.

        The costs are those of a problem that :func:`check_float_costs`
        accepts: no float sum of Bellman-Ford overflows.
        """
        if not self.keep:
            return None
        weight = [cost[a] for a in self.keep]
        found = _bellman_ford(self.graph, weight, None, tolerance_for(weight)).cycle
        if found is None:
            return None
        return NegativeCycle(tuple(self.keep[a] for a in found.arcs), found.weight)
