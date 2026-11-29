# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Named minimum (or maximum) cost flow methods: solve, prepare.

The methods are those of the problem ``"min_cost_flow"`` in the registry
(:mod:`protee.flow._registry`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

from protee.flow._augmenting import cycle_canceling, successive_shortest_paths
from protee.flow._feasibility import Feasibility, check_feasibility
from protee.flow._normal import (
    Normal,
    UnboundedCheck,
    check_float_costs,
    normalize,
    signed_costs,
    tolerance_for,
)
from protee.flow._problem import FlowProblem, Sense
from protee.flow._registry import MIN_COST_FLOW as METHODS
from protee.flow._result import Certificate, FlowResult, Status
from protee.flow._simplex import NetworkSimplex, PivotRule
from protee.results import MethodInfo

type Number = int | float

#: The counters of each method, reported by every result of the method:
#: at zero for the work it did not do.
_COUNTERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "network_simplex": ("pivots", "degenerate_pivots", "bound_flips"),
        "cycle_canceling": ("cycles_canceled", "bellman_ford_runs"),
        "successive_shortest_paths": ("augmentations", "dijkstra_runs"),
    }
)

_DEFAULT_PIVOT_RULE: PivotRule = "block_search"

#: The parameters of each method called without options.
_DEFAULTS: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {"network_simplex": {"pivot_rule": _DEFAULT_PIVOT_RULE}}
)


def _zero_counters(method: str) -> dict[str, int]:
    """The counters of ``method``, all at zero."""
    return dict.fromkeys(_COUNTERS[method], 0)


def _unsolved(
    method: str, certificate: Certificate, sources: tuple[object, ...]
) -> FlowResult:
    """An infeasible result of ``method`` called without options, which did
    not run: no flow problem could be built (the bounds conflict)."""
    info = METHODS[method]
    return FlowResult(
        status=Status.INFEASIBLE,
        method=info.name,
        guarantee=info.guarantee,
        parameters=_DEFAULTS.get(method, {}),
        counters=_zero_counters(method),
        certificate=certificate,
        _sources=sources,
    )


class _Outcome(NamedTuple):
    """What one solve of a :class:`Prepared` found, before any result is
    built: the kernel of :meth:`Prepared.solve`, for the callers that solve
    many times and need neither the objective nor a result (the flow
    ranges)."""

    problem: FlowProblem
    status: Status
    flow: tuple[int, ...] | None
    potentials: list[Number] | None
    certificate: Certificate | None
    counters: dict[str, int]


class Prepared(ABC):
    """A flow problem prepared for one method, to be solved for many costs.

    The structure (graph, bounds, supplies) is fixed; :meth:`solve` takes
    new costs. Methods with ``warm_start`` resume from the previous
    solution; the others start again.

    A warm start does not change the status nor the optimal value, but
    when several optima exist, the flow, the potentials and the counters
    may depend on the costs solved before, which the fingerprint of the
    result (``inputs``) does not cover.
    """

    def __init__(
        self,
        problem: FlowProblem,
        method: MethodInfo,
        parameters: Mapping[str, object] | None = None,
    ) -> None:
        check_float_costs(problem)
        self.problem = problem
        self.method = method
        self.parameters: Mapping[str, object] = MappingProxyType(dict(parameters or {}))
        self._normal = normalize(problem)
        self._unbounded = UnboundedCheck(problem)
        self._feasibility: Feasibility | None = None
        #: What the last solve found, ``None`` before the first one; read
        #: by :func:`protee.flow.diagnostics.basis_optimality`.
        self._last: _Outcome | None = None

    def feasibility(self) -> Feasibility:
        """Feasibility of the prepared structure, computed once: it does not
        depend on the costs.

        It runs :func:`~protee.flow.check_feasibility` with
        ``method="dinic"``, the support computation of the minimum cost
        flow methods.
        """
        if self._feasibility is None:
            self._feasibility = check_feasibility(self.problem, method="dinic")
        return self._feasibility

    def solve(
        self, cost: Sequence[Number] | None = None, sense: Sense | None = None
    ) -> FlowResult:
        """Solve for ``cost`` (the prepared costs by default) and ``sense``.

        Returns
        -------
        FlowResult
            ``counters`` count the work of this call only, under the names
            of the method, whatever the outcome: at zero when the problem
            is found unbounded, or infeasible, before the method runs.

        Raises
        ------
        ValueError
            If the costs are refused (see
            :meth:`~protee.flow.FlowProblem.with_cost`), or hold a float
            and ``16 (n + 1) (m + n)`` times the largest absolute cost is
            beyond the float range, where a float sum of the method could
            overflow (int costs are exact, whatever their size); or if the
            optimal objective, with float costs, is beyond the float range.
        """
        found = self._solve(cost, sense)
        return self._result(
            found.problem,
            found.status,
            found.flow,
            found.potentials,
            found.certificate,
            found.counters,
        )

    def _solve(
        self, cost: Sequence[Number] | None = None, sense: Sense | None = None
    ) -> _Outcome:
        """The kernel of :meth:`solve`: the same work, the same flow,
        potentials and counters, without the objective nor a result. The
        outcome is kept as the last solve; refused costs change nothing."""
        found = self._find(cost, sense)
        self._last = found
        return found

    def _find(self, cost: Sequence[Number] | None, sense: Sense | None) -> _Outcome:
        problem = self.problem
        if cost is not None or sense is not None:
            problem = problem.with_cost(problem.cost if cost is None else cost, sense)
            check_float_costs(problem)
        counters = _zero_counters(self.method.name)
        cycle = self._unbounded.cycle(signed_costs(problem))
        if cycle is not None:
            feasibility = self.feasibility()
            if feasibility.feasible:
                return _Outcome(problem, Status.UNBOUNDED, None, None, cycle, counters)
            cut = feasibility.cut
            return _Outcome(problem, Status.INFEASIBLE, None, None, cut, counters)
        found = self._run(problem, counters)
        if found is None:
            cut = self.feasibility().cut
            return _Outcome(problem, Status.INFEASIBLE, None, None, cut, counters)
        y, potentials = found
        flow = self._normal.flow(y)
        return _Outcome(problem, Status.OPTIMAL, flow, potentials, None, counters)

    @abstractmethod
    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        """Optimal standard-form flow and potentials, ``None`` if infeasible."""

    def _result(
        self,
        problem: FlowProblem,
        status: Status,
        flow: tuple[int, ...] | None,
        potentials: Sequence[Number] | None,
        certificate: Certificate | None,
        counters: dict[str, int],
    ) -> FlowResult:
        return FlowResult(
            status=status,
            method=self.method.name,
            guarantee=self.method.guarantee,
            parameters=self.parameters,
            counters=counters,
            certificate=certificate,
            objective=None if flow is None else problem.objective(flow),
            flow=flow,
            potentials=None if potentials is None else tuple(potentials),
            _sources=(problem,),
        )


class _PreparedSimplex(Prepared):
    def __init__(
        self,
        problem: FlowProblem,
        method: MethodInfo,
        pivot_rule: PivotRule = _DEFAULT_PIVOT_RULE,
    ) -> None:
        super().__init__(problem, method, {"pivot_rule": pivot_rule})
        self._simplex = NetworkSimplex(self._normal, pivot_rule)

    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        simplex = self._simplex
        simplex.set_costs(signed_costs(problem))
        before = dict(simplex.counters)
        feasible = simplex.run()
        counters.update({k: simplex.counters[k] - before[k] for k in before})
        if not feasible:
            return None
        return simplex.solution()


class _PreparedCycleCanceling(Prepared):
    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        feasibility = self.feasibility()
        if feasibility.flow is None:
            return None
        normal = self._with_cost(signed_costs(problem))
        y = [x - lo for x, lo in zip(feasibility.flow, normal.lower, strict=True)]
        return y, cycle_canceling(normal, y, counters)

    def _with_cost(self, cost: list[Number]) -> Normal:
        return replace(self._normal, cost=cost, tolerance=tolerance_for(cost))


class _PreparedSuccessiveShortestPaths(_PreparedCycleCanceling):
    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        return successive_shortest_paths(
            self._with_cost(signed_costs(problem)), counters
        )


_FACTORIES: dict[str, Callable[..., Prepared]] = {
    "network_simplex": _PreparedSimplex,
    "cycle_canceling": _PreparedCycleCanceling,
    "successive_shortest_paths": _PreparedSuccessiveShortestPaths,
}


def prepare(problem: FlowProblem, *, method: str, **options: object) -> Prepared:
    """Prepare ``problem`` for a named method (see :func:`methods`).

    Parameters
    ----------
    problem : FlowProblem
    method : str
        A name from ``methods("min_cost_flow")``; there is no default: the
        choice of the method stays the caller's.
    **options
        Options of the method, such as ``pivot_rule`` (``"block_search"``
        or ``"dantzig"``) for ``network_simplex``.

    Returns
    -------
    Prepared

    Raises
    ------
    ValueError
        If the method is unknown, or if the costs hold a float and
        ``16 (n + 1) (m + n)`` times the largest absolute cost is beyond
        the float range: a float sum of the method could overflow, and
        hide an improving cycle (int costs are exact, whatever their size).
    TypeError
        If an option does not belong to the method.
    """
    if method not in METHODS:
        raise ValueError(
            f"unknown flow method {method!r}; choose among {sorted(METHODS)}"
        )
    info = METHODS[method]
    unknown = set(options) - set(info.options)
    if unknown:
        raise TypeError(f"method {method!r} takes no option {sorted(unknown)}")
    return _FACTORIES[method](problem, info, **options)


def solve(problem: FlowProblem, *, method: str, **options: object) -> FlowResult:
    """Solve a minimum or maximum cost flow problem with a named method.

    Parameters
    ----------
    problem : FlowProblem
    method : str
        ``"network_simplex"``, ``"cycle_canceling"`` or
        ``"successive_shortest_paths"`` (see ``methods("min_cost_flow")``).
    **options
        Options of the method (see :func:`prepare`).

    Returns
    -------
    FlowResult
        Optimal flow and potentials, or the certificate of infeasibility
        (a violated cut) or of unboundedness (an improving cycle of arcs
        without upper bound).

    Raises
    ------
    ValueError
        As :func:`prepare`; or if, with float costs, the optimal objective
        is beyond the float range.

    Examples
    --------
    >>> from protee.graph import Digraph
    >>> g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    >>> p = FlowProblem(g, upper=(2, 2, 1), cost=(1, 1, 3), supply=(3, 0, -3))
    >>> r = solve(p, method="network_simplex")
    >>> r.status, r.objective, r.flow
    (<Status.OPTIMAL: 'optimal'>, 7, (2, 2, 1))
    """
    return prepare(problem, method=method, **options).solve()
