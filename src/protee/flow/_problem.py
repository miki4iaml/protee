# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Flow problem: bounds, costs and supplies on a directed multigraph."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from protee._numbers import python_numbers
from protee.graph import Digraph

type Number = int | float
type Sense = Literal["min", "max"]


class _Omitted(tuple[Any, ...]):
    """The default of the sequences of :class:`FlowProblem`: an empty tuple
    that no caller passes, so that an omitted argument takes its default
    while a sequence given, even empty, is checked."""

    __slots__ = ()


_OMITTED: Any = _Omitted()


def _given[T](values: Sequence[T] | None, default: Sequence[T]) -> Sequence[T]:
    """``default`` for an omitted argument (or ``None``); otherwise
    ``values``, NumPy numbers read as the Python numbers of the same
    values."""
    if values is _OMITTED or values is None:
        return default
    return python_numbers(values)


def _check_sense(sense: object) -> None:
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_cost(x: object) -> bool:
    """A cost is an int or a finite float."""
    return (
        isinstance(x, int | float)
        and not isinstance(x, bool)
        and not (isinstance(x, float) and not math.isfinite(x))
    )


def _check_cost(i: int, x: object) -> None:
    if not _is_cost(x):
        raise TypeError(f"cost[{i}] must be a finite number, got {x!r}")


def _integers(name: str, values: Sequence[int], size: int) -> tuple[int, ...]:
    if len(values) != size:
        raise ValueError(f"{name}: expected {size} values, got {len(values)}")
    for i, x in enumerate(values):
        if not _is_int(x):
            raise TypeError(f"{name}[{i}] must be an integer, got {x!r}")
    return tuple(values)


def _uppers(values: Sequence[int | float | None], size: int) -> tuple[int | None, ...]:
    if len(values) != size:
        raise ValueError(f"upper: expected {size} values, got {len(values)}")
    out: list[int | None] = []
    for i, x in enumerate(values):
        if x is None or (isinstance(x, float) and x == math.inf):
            out.append(None)
        elif isinstance(x, int) and _is_int(x):
            out.append(x)
        else:
            raise TypeError(
                f"upper[{i}] must be an integer, None or math.inf, got {x!r}"
            )
    return tuple(out)


def _costs(values: Sequence[Number], size: int) -> tuple[Number, ...]:
    """Check the costs. Ints alone sum exactly, whatever their size; with a
    float among them, the costs sum as floats, and their absolute sum must
    stay in the float range, so that the cost of no path or cycle
    overflows."""
    if len(values) != size:
        raise ValueError(f"cost: expected {size} values, got {len(values)}")
    for i, x in enumerate(values):
        _check_cost(i, x)
    if any(isinstance(x, float) for x in values):
        total = 0.0
        for i, x in enumerate(values):
            try:
                total += abs(float(x))
            except OverflowError:
                raise ValueError(
                    f"cost[{i}] is an int beyond the float range, among float costs"
                ) from None
        if not math.isfinite(total):
            raise ValueError(
                "the absolute costs sum beyond the float range: "
                "the cost of a path or a cycle could overflow"
            )
    return tuple(values)


@dataclass(frozen=True, slots=True)
class FlowProblem:
    """Minimum or maximum cost flow with bounds and supplies.

    A flow ``x`` is feasible when ``lower[a] <= x[a] <= upper[a]`` on every
    arc and, at every node ``v``, outflow minus inflow equals
    ``supply[v]``. With all supplies at zero, the problem is a
    circulation. The objective is ``sum(cost[a] * x[a])``, minimized or
    maximized according to ``sense``.

    Parameters
    ----------
    graph : Digraph
    lower : sequence of int, optional
        Lower bounds, 0 by default.
    upper : sequence of int or None, optional
        Upper bounds; ``None`` (or ``math.inf``) means no bound, the
        default.
    cost : sequence of int or float, optional
        Arc costs, 0 by default. Integer costs give exact computations,
        whatever their size; float costs are compared with a tolerance.
    supply : sequence of int, optional
        Net supply of each node (positive: source, negative: demand), 0 by
        default. Supplies must sum to zero.
    sense : {"min", "max"}, optional
        Minimize (default) or maximize the cost.

    Raises
    ------
    ValueError
        If a size is wrong (a sequence given has one value per arc, or per
        node for the supplies: an empty one is refused unless the graph
        has no arc, or no node), a lower bound exceeds its upper bound,
        the supplies do not sum to zero, or, when a cost is a float, an int
        cost is beyond the float range or the absolute costs sum beyond
        it (the float cost of a path or a cycle could overflow).
    TypeError
        If a bound or a supply is not an integer, or a cost not a finite
        number.

    Notes
    -----
    Integer bounds and supplies guarantee an integer optimal flow (the
    constraint matrix is totally unimodular); every method of
    :mod:`protee.flow` returns one.

    An omitted argument, or ``None``, takes its default; a sequence given,
    even empty, has one value per arc (per node for the supplies). NumPy
    arrays, and NumPy numbers in a sequence, are read as the Python
    numbers of the same values: a NumPy integer as an int, exactly, a
    NumPy float as a float (``math.inf`` or ``numpy.inf`` for no upper
    bound). The problem keeps tuples of Python numbers.

    Provisional API (until version 1.0).
    """

    graph: Digraph
    lower: Sequence[int] = field(default=_OMITTED, kw_only=True)
    upper: Sequence[int | None] = field(default=_OMITTED, kw_only=True)
    cost: Sequence[Number] = field(default=_OMITTED, kw_only=True)
    supply: Sequence[int] = field(default=_OMITTED, kw_only=True)
    sense: Sense = field(default="min", kw_only=True)

    def __post_init__(self) -> None:
        g = self.graph
        lower = _integers("lower", _given(self.lower, (0,) * g.m), g.m)
        upper = _uppers(_given(self.upper, (None,) * g.m), g.m)
        cost = _costs(_given(self.cost, (0,) * g.m), g.m)
        supply = _integers("supply", _given(self.supply, (0,) * g.n), g.n)
        for a, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
            if hi is not None and lo > hi:
                raise ValueError(f"arc {a}: lower bound {lo} exceeds upper bound {hi}")
        if sum(supply) != 0:
            raise ValueError(f"the supplies must sum to zero, not {sum(supply)}")
        _check_sense(self.sense)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "cost", cost)
        object.__setattr__(self, "supply", supply)

    @property
    def is_circulation(self) -> bool:
        """True when every supply is zero."""
        return not any(self.supply)

    @property
    def integral_costs(self) -> bool:
        """True when every cost is an integer: computations are exact."""
        return all(isinstance(c, int) for c in self.cost)

    def with_cost(
        self, cost: Sequence[Number], sense: Sense | None = None
    ) -> FlowProblem:
        """Same graph, bounds and supplies, with other costs (and sense).

        Only the costs and the sense are checked, as the constructor
        checks them: the bounds and the supplies, already checked, are
        kept as they are, so that a problem prepared once is solved again
        for many cost vectors in time linear in the number of arcs.

        Parameters
        ----------
        cost : sequence of int or float
            One cost per arc (NumPy numbers read as Python numbers).
        sense : {"min", "max"}, optional
            The sense of the problem by default.

        Returns
        -------
        FlowProblem

        Raises
        ------
        ValueError
            If there is not one cost per arc (an empty sequence included,
            unless the graph has no arc), the sense is unknown, or, when a
            cost is a float, an int cost is beyond the float range or the
            absolute costs sum beyond it.
        TypeError
            If a cost is not a finite number.
        """
        sense = self.sense if sense is None else sense
        _check_sense(sense)
        checked = _costs(python_numbers(cost), self.graph.m)
        new = copy.copy(self)  # no __post_init__: nothing else to check
        object.__setattr__(new, "cost", checked)
        object.__setattr__(new, "sense", sense)
        return new

    def objective(self, flow: Sequence[int]) -> Number:
        """Value ``sum(cost[a] * flow[a])`` of a flow.

        Raises
        ------
        ValueError
            If, with a float cost, the value is beyond the float range;
            int costs give the exact value, whatever its size.
        """
        flow = python_numbers(flow)
        value = sum(c * x for c, x in zip(self.cost, flow, strict=True))
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                "the objective of the flow is beyond the float range: "
                "the float costs times the flow overflow"
            )
        return value

    def violations(self, flow: Sequence[int]) -> list[str]:
        """Describe every bound or conservation constraint a flow violates.

        Returns
        -------
        list of str
            Empty when the flow is feasible.
        """
        g = self.graph
        if len(flow) != g.m:
            return [f"expected {g.m} arc flows, got {len(flow)}"]
        flow = python_numbers(flow)
        found = []
        for a, x in enumerate(flow):
            hi = self.upper[a]
            if x < self.lower[a] or (hi is not None and x > hi):
                found.append(f"arc {a}: flow {x} outside [{self.lower[a]}, {hi}]")
        balance = [0] * g.n
        for a, x in enumerate(flow):
            balance[g.tails[a]] += x
            balance[g.heads[a]] -= x
        for v in range(g.n):
            if balance[v] != self.supply[v]:
                found.append(
                    f"node {v}: net outflow {balance[v]} instead of {self.supply[v]}"
                )
        return found
