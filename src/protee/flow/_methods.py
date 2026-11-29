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
from typing import TYPE_CHECKING, NamedTuple

from protee.flow._augmenting import cycle_canceling, successive_shortest_paths
from protee.flow._feasibility import Feasibility, check_feasibility
from protee.flow._maxflow import MaxFlowMethod, supported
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

if TYPE_CHECKING:
    from protee._csgraph import Residual

type Number = int | float

#: The counters of each method, reported by every result of the method:
#: at zero for the work it did not do.
_COUNTERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "network_simplex": ("pivots", "degenerate_pivots", "bound_flips"),
        "cycle_canceling": ("cycles_canceled", "bellman_ford_runs"),
        "successive_shortest_paths": ("augmentations", "dijkstra_runs"),
        "successive_shortest_paths_csgraph": ("augmentations", "csgraph_calls"),
        "highs": ("lp_solves", "lp_rows", "lp_columns", "lp_nonzeros"),
    }
)

#: The maximum flow that supports each method: it finds the violated cut
#: of an infeasible problem (:meth:`Prepared.feasibility`) and counts the
#: disjoint paths (:func:`~protee.flow.disjoint_paths`). It follows the
#: family of the method: ``dinic_csgraph`` for a method backed by SciPy,
#: with ``dinic`` as its declared fallback beyond its domain
#: (:func:`~protee.flow._maxflow.supported`); ``dinic`` for a method in
#: pure Python. The methods supported by ``dinic_csgraph`` are those whose
#: results record SciPy as their engine (:func:`engine`).
SUPPORT: Mapping[str, MaxFlowMethod] = MappingProxyType(
    {
        "network_simplex": "dinic",
        "cycle_canceling": "dinic",
        "successive_shortest_paths": "dinic",
        "successive_shortest_paths_csgraph": "dinic_csgraph",
        "highs": "dinic_csgraph",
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


def engine(method: str) -> str | None:
    """The external engine of the minimum cost flow ``method``, its version,
    the operating system and the processor architecture: SciPy for a
    method backed by it, one that
    ``dinic_csgraph`` supports (:data:`SUPPORT`); ``None`` for a method in
    pure Python."""
    if SUPPORT[method] != "dinic_csgraph":
        return None
    from protee._csgraph import ENGINE

    return ENGINE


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
        engine=engine(method),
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
        self._admit(problem)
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

        It runs :func:`~protee.flow.check_feasibility` with the maximum flow
        that supports the method, which follows its family: ``"dinic"`` for
        a method in pure Python; ``"dinic_csgraph"`` for a method backed by
        SciPy, or ``"dinic"`` when the bounds or the supplies are outside
        its domain. The result names the method that ran.
        """
        if self._feasibility is None:
            problem = self.problem
            self._feasibility = supported(
                lambda method: check_feasibility(problem, method=method),
                SUPPORT[self.method.name],
            )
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
            self._admit(problem)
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

    def _admit(self, problem: FlowProblem) -> None:
        """Refuse the costs of ``problem`` that the method cannot solve
        for, before any work: at :func:`prepare`, and for each new cost
        vector. Floats whose sums could overflow
        (:func:`~protee.flow._normal.check_float_costs`); a method that
        computes in floats may refuse more."""
        check_float_costs(problem)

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
            engine=engine(self.method.name),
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


class _PreparedSuccessiveShortestPathsCsgraph(Prepared):
    """Successive shortest paths whose Dijkstra runs are SciPy's
    (:func:`protee._csgraph.successive_shortest_paths`). The residual
    network, in arrays, is built at the first run and kept for the next
    ones; its domain is checked then, that of the costs at every run."""

    def __init__(self, problem: FlowProblem, method: MethodInfo) -> None:
        super().__init__(problem, method)
        self._residual: Residual | None = None

    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        from protee import _csgraph
        from protee._arrays import array_view

        normal = self._normal
        if self._residual is None:
            big = normal.big if any(normal.uncapacitated) else None
            refusal = _csgraph.residual_refusal(
                normal.m, normal.cap, normal.supply, big
            )
            if refusal is not None:
                raise _csgraph.CsgraphDomainError(refusal)
            view = array_view(problem.graph)
            self._residual = _csgraph.residual_network(
                normal.n, view.tails, view.heads, normal.cap, normal.supply
            )
        cost = signed_costs(problem)
        # The costs given, which the refusal names; the same absolute values.
        refusal = _csgraph.costs_refusal(problem.cost)
        if refusal is not None:
            raise _csgraph.CsgraphDomainError(refusal)
        tolerance = tolerance_for(cost) * (normal.n + 2)
        return _csgraph.successive_shortest_paths(
            self._residual, cost, tolerance, counters
        )


def _highs(problem: FlowProblem, method: MethodInfo) -> Prepared:
    """A problem prepared for ``highs``; NumPy and SciPy imported here."""
    from protee.flow._highs import PreparedHighs

    return PreparedHighs(problem, method)


_FACTORIES: dict[str, Callable[..., Prepared]] = {
    "network_simplex": _PreparedSimplex,
    "cycle_canceling": _PreparedCycleCanceling,
    "successive_shortest_paths": _PreparedSuccessiveShortestPaths,
    "successive_shortest_paths_csgraph": _PreparedSuccessiveShortestPathsCsgraph,
    "highs": _highs,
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
        The domain of ``successive_shortest_paths_csgraph`` is checked at
        its first solve (see :func:`solve`). For ``highs``, numbers outside
        its domain (see :func:`solve`), which ``network_simplex`` reads as
        given, are refused with a message that points to it, at
        :func:`prepare` for the bounds and the supplies, at each solve for
        the costs.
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
        ``"network_simplex"``, ``"cycle_canceling"``,
        ``"successive_shortest_paths"``,
        ``"successive_shortest_paths_csgraph"`` or ``"highs"`` (see
        ``methods("min_cost_flow")``, and Notes).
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
        is beyond the float range. For
        ``successive_shortest_paths_csgraph``, numbers outside its domain,
        which ``successive_shortest_paths`` reads as given, with a message
        that names the sum or the int beyond it and points to that method;
        likewise for ``highs``, pointing to ``network_simplex``.
    RuntimeError
        For ``highs``, if the answer of HiGHS fails protee's checks, or if
        HiGHS reports unbounded a problem with float costs where no cycle
        improves beyond the tolerance (see Notes): never a wrong result.

    Notes
    -----
    **successive_shortest_paths_csgraph.** The successive shortest paths,
    each Dijkstra run on the reduced costs by SciPy
    (``scipy.sparse.csgraph.dijkstra``, compiled): the arcs of negative
    cost start saturated; while a node has supply left to send, SciPy's
    Dijkstra runs from every such node on the residual network; the
    target is the node of demand left of least distance, then of least
    index; the path is that of the canonical shortest path tree of the
    distances (tight edges, breadth first, smallest edge index, as for
    :func:`~protee.paths.dijkstra_csgraph`), edge ``2a`` going along arc
    ``a``, ``2a + 1`` against it. The flow and the potentials are checked
    against each other at the end (complementary slackness, exactly on
    ints): a ``RuntimeError`` would report an inconsistent answer of
    SciPy, never a wrong result.

    *Domain.* Int costs whose absolute sum ``S`` keeps ``3 S`` below
    ``2**53``: the potentials stay within ``S`` and the reduced costs
    within ``3 S``, so that every sum SciPy computes is exact; or costs
    that hold a float, read as floats, every int among them at most
    ``2**53`` in absolute value, which a float holds. The capacities
    and the absolute supplies of the standard form (lower bounds removed,
    an arc without upper bound at the capacity ``big`` that no optimal
    flow reaches) sum below ``2**62``; fewer than ``2**30`` arcs. The
    domain of the costs is checked at each run, that of the structure at
    the first one; an unbounded problem is found before, exactly. The
    cut of an infeasible problem is that of ``dinic_csgraph``, or of
    ``dinic`` beyond its domain (:meth:`Prepared.feasibility`).

    *Determinism.* SciPy's distances are unique, and the tree, the target
    and the flow pushed depend on them only: every field of the result but
    ``engine`` is the same whatever the engine (its version, its build,
    the operating system, the processor architecture). The flow may differ
    from that of
    ``successive_shortest_paths`` when several optima exist (the two break
    ties between targets and paths differently), never the optimal value.

    **highs.** The linear program on the node-arc incidence matrix,
    solved by the dual simplex of HiGHS (``scipy.optimize.linprog``,
    ``method="highs-ds"``). Its basic flow is integral (the matrix is
    totally unimodular, bounds and supplies are ints); protee rounds it
    and checks every bound and every conservation constraint exactly. The
    potentials are the duals of the conservation constraints, in the
    convention of :class:`FlowResult`: rounded to ints for int costs and
    checked exactly by complementary slackness, checked with the tolerance
    of the diagnostics for float costs. The improving cycle is sought
    before HiGHS runs; the cut of an infeasible problem is that of
    ``dinic_csgraph``, or of ``dinic`` beyond its domain
    (:meth:`Prepared.feasibility`).

    *Domain.* HiGHS computes in floats: the absolute values of the bounds
    and the supplies must sum below ``2**53``, and so must those of int
    costs, so that every flow, potential and reduced cost of a basis is an
    int that a float holds. Costs that hold a float are read as floats,
    every int among them at most ``2**53`` in absolute value; they are
    divided by a power of two (exactly) to stay below 1, and HiGHS's dual
    tolerance is set below that of protee's float methods. A cycle of arcs
    without upper bound whose float cost is negative, but within that
    tolerance, is not improving for protee: HiGHS may still report the
    problem unbounded, and a ``RuntimeError`` then says so.

    *Determinism.* The status, the optimal value and the certificates
    depend on the inputs only. When several optima exist, the flow and the
    potentials are those of the basis where HiGHS stops: the same with
    the same installation of SciPy, they may change with its version, its
    build, the operating system or the processor architecture (``engine``,
    outside ``inputs``, names all but the build).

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
