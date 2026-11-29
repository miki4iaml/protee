# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Diagnostics of flow problems and of their optima.

- :func:`flow_ranges`: least and greatest flow of each arc, over the
  feasible flows or over the optimal ones;
- :func:`unattainable_bounds`: bounds that no feasible flow reaches;
- :func:`optimum_uniqueness`: whether an optimal flow is the only one,
  with an exact test (no perturbation), and a direction of alternative
  optima when it is not;
- :func:`basis_optimality`: for many cost vectors at once, whether the
  optimal basis of a prepared network simplex stays optimal, without a
  pivot.

Each diagnostic returns a result built on the common result model of
:mod:`protee.results`. A diagnostic is a method of its own, listed by
``protee.flow.methods`` under its name: the field ``method`` of its result
is the name of the diagnostic, and the minimum cost flow method it runs,
the ``method`` argument, is the parameter ``method``, so that
``flow_ranges(problem, **result.parameters)`` replays the call. The
counters add up the work of every inner solve, under the names of the
flow method, and count the solves. :func:`basis_optimality` runs no
method: it reads the basis of a problem prepared for ``network_simplex``.

Provisional API (until version 1.0).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from protee._numbers import python_vectors
from protee.flow._feasibility import _feasible_flow
from protee.flow._methods import (
    Prepared,
    _PreparedSimplex,
    _zero_counters,
    engine,
    prepare,
    solve,
)
from protee.flow._normal import check_float_costs, signed_costs, tolerance_for
from protee.flow._problem import FlowProblem, Sense, _check_sense, _is_cost
from protee.flow._registry import (
    BASIS_OPTIMALITY,
    FLOW_RANGES,
    OPTIMUM_UNIQUENESS,
    UNATTAINABLE_BOUNDS,
    min_cost_flow_method,
)
from protee.flow._result import FlowResult
from protee.graph import Digraph
from protee.results import Certificate, ResultCore, Status
from protee.structure import strong_components

__all__ = [
    "BasisOptimality",
    "FlowRanges",
    "UnattainableBounds",
    "Uniqueness",
    "basis_optimality",
    "flow_ranges",
    "optimum_uniqueness",
    "reduced_costs",
    "unattainable_bounds",
]

type Number = int | float


def reduced_costs(
    problem: FlowProblem, potentials: Sequence[Number]
) -> tuple[Number, ...]:
    """``c[a] - pi[tail] + pi[head]``, costs of the minimization form."""
    g = problem.graph
    cost = signed_costs(problem)
    return tuple(
        cost[a] - potentials[t] + potentials[h] for a, (t, h) in enumerate(g.arcs())
    )


def _tolerance(problem: FlowProblem) -> float:
    return tolerance_for(problem.cost) * (problem.graph.n + 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowRanges(ResultCore):
    """Outcome of :func:`flow_ranges`.

    On top of the fields of :class:`~protee.results.ResultCore`: the status
    is ``optimal`` when the ranges were computed; otherwise that of the
    problem, with its certificate: ``infeasible`` with a violated cut, or,
    for ranges at the optimum, ``unbounded`` with an improving cycle.
    ``method`` is ``"flow_ranges"``; ``parameters`` hold the keyword
    arguments of the call: ``method`` (the minimum cost flow method) and
    ``at_optimum``.

    Attributes
    ----------
    minimum : tuple of int or None
        Least flow of each arc; ``None`` unless optimal.
    maximum : tuple of int or None, or None
        Greatest flow of each arc, ``None`` for an arc whose flow has no
        upper limit; ``None`` unless optimal.

    Notes
    -----
    ``counters``, the same names whatever the outcome: ``solves``, the
    number of minimum cost flow solves (two per arc, one more at the
    optimum); the counters of the flow method summed over them (see
    :class:`~protee.flow.FlowResult`: ``pivots``, ``degenerate_pivots``
    and ``bound_flips``, or ``cycles_canceled`` and ``bellman_ford_runs``,
    or ``augmentations`` and ``dijkstra_runs``, or ``augmentations`` and
    ``csgraph_calls``, or ``lp_solves``, ``lp_rows``, ``lp_columns`` and
    ``lp_nonzeros``); and ``feasibility_augmentations`` and
    ``feasibility_phases`` of the feasibility check (Dinic) that comes
    first over the feasible flows, zero at the optimum. ``inputs`` covers
    the problem; ``engine`` is that of the flow method (SciPy, its
    version, the operating system and the processor architecture, for a
    method backed by SciPy), outside it.
    """

    minimum: tuple[int, ...] | None = None
    maximum: tuple[int | None, ...] | None = None


def _optimal_face(problem: FlowProblem, result: FlowResult) -> FlowProblem:
    """Fix the arcs whose reduced cost is not zero at their bound.

    By complementary slackness with the optimal potentials, the remaining
    feasible flows are exactly the optimal flows.
    """
    assert result.flow is not None
    assert result.potentials is not None
    tol = _tolerance(problem)
    lower = list(problem.lower)
    upper = list(problem.upper)
    for a, rc in enumerate(reduced_costs(problem, result.potentials)):
        if abs(rc) > tol:
            lower[a] = upper[a] = result.flow[a]
    return FlowProblem(problem.graph, lower=lower, upper=upper, supply=problem.supply)


def flow_ranges(problem: FlowProblem, *, method: str, at_optimum: bool) -> FlowRanges:
    """Least and greatest flow of each arc.

    Two linear programs per arc (minimize, then maximize its flow), solved
    by the named method on one prepared problem: the network simplex
    reuses its tree from one arc to the next.

    Parameters
    ----------
    problem : FlowProblem
    method : str
        A minimum cost flow method, from
        ``protee.flow.methods("min_cost_flow")``; the result records it as
        the parameter ``method``.
    at_optimum : bool
        ``False``: over all feasible flows (the maximum is then the
        greatest number of occurrences an arc can reach).
        ``True``: over the optimal flows only.

    Returns
    -------
    FlowRanges

    Raises
    ------
    ValueError
        If the method is unknown; at the optimum, as
        :func:`~protee.flow.solve` (float costs too large).

    Notes
    -----
    :math:`\\Theta(m)` solves, each at least linear in the size of the
    problem: the method is aimed at small and medium problems.
    """
    min_cost_flow_method(method)
    counters: dict[str, int] = {
        "solves": 0,
        **_zero_counters(method),
        "feasibility_augmentations": 0,
        "feasibility_phases": 0,
    }

    def add(work: Mapping[str, int]) -> None:
        counters["solves"] += 1
        for k, v in work.items():
            counters[k] = counters.get(k, 0) + v

    def ranges(
        status: Status,
        certificate: Certificate | None = None,
        minimum: tuple[int, ...] | None = None,
        maximum: tuple[int | None, ...] | None = None,
    ) -> FlowRanges:
        return FlowRanges(
            status=status,
            method=FLOW_RANGES.name,
            guarantee=FLOW_RANGES.guarantee,
            parameters={"method": method, "at_optimum": at_optimum},
            counters=counters,
            engine=engine(method),
            certificate=certificate,
            minimum=minimum,
            maximum=maximum,
            _sources=(problem,),
        )

    base = problem
    if at_optimum:
        optimum = solve(problem, method=method)
        add(optimum.counters)
        if not optimum.optimal:
            return ranges(optimum.status, optimum.certificate)
        base = _optimal_face(problem, optimum)
    else:
        _, cut, work = _feasible_flow(problem, "dinic")
        counters.update({f"feasibility_{k}": v for k, v in work.items()})
        if cut is not None:
            return ranges(Status.INFEASIBLE, cut)
    m = problem.graph.m
    prepared = prepare(base.with_cost((0,) * m, "min"), method=method)
    low: list[int] = []
    high: list[int | None] = []
    # The kernel of Prepared.solve: the same flows and counters, without
    # building the objective and a result for each of the 2m solves.
    for a in range(m):
        unit = [0] * m
        unit[a] = 1
        least = prepared._solve(unit, "min")
        add(least.counters)
        assert least.flow is not None  # the lower bound limits the minimum
        low.append(least.flow[a])
        most = prepared._solve(unit, "max")
        add(most.counters)
        high.append(None if most.flow is None else most.flow[a])
    return ranges(Status.OPTIMAL, None, tuple(low), tuple(high))


@dataclass(frozen=True, slots=True, kw_only=True)
class UnattainableBounds(ResultCore):
    """Outcome of :func:`unattainable_bounds`.

    On top of the fields of :class:`~protee.results.ResultCore`: the status
    is ``optimal`` when computed, ``infeasible`` otherwise, with a violated
    cut; ``method`` is ``"unattainable_bounds"``; ``parameters`` hold the
    keyword argument of the call, ``method`` (the minimum cost flow
    method).

    Attributes
    ----------
    upper : tuple of int
        Arcs with a finite upper bound that no feasible flow reaches.
    lower : tuple of int
        Arcs whose lower bound no feasible flow reaches.
    ranges : FlowRanges
        The ranges over the feasible flows.

    Notes
    -----
    ``counters`` are those of ``ranges`` (see :class:`FlowRanges`):
    ``solves``, the counters of the flow method (``pivots``,
    ``degenerate_pivots`` and ``bound_flips``, or ``cycles_canceled`` and
    ``bellman_ford_runs``, or ``augmentations`` and ``dijkstra_runs``, or
    ``augmentations`` and ``csgraph_calls``, or ``lp_solves``, ``lp_rows``,
    ``lp_columns`` and ``lp_nonzeros``), ``feasibility_augmentations`` and
    ``feasibility_phases``. ``inputs`` covers the problem; ``engine``
    is that of the flow method, outside it.
    """

    upper: tuple[int, ...] = ()
    lower: tuple[int, ...] = ()
    ranges: FlowRanges


def unattainable_bounds(problem: FlowProblem, *, method: str) -> UnattainableBounds:
    """Bounds that no feasible flow reaches.

    An unattainable upper bound is a maximum that the rest of the problem
    already prevents: the bound can be
    tightened to the greatest feasible flow without changing anything.

    Parameters
    ----------
    problem : FlowProblem
    method : str
        A minimum cost flow method, from
        ``protee.flow.methods("min_cost_flow")``; the result records it as
        the parameter ``method``.

    Returns
    -------
    UnattainableBounds

    Raises
    ------
    ValueError
        If the method is unknown.
    """
    ranges = flow_ranges(problem, method=method, at_optimum=False)
    upper: tuple[int, ...] = ()
    lower: tuple[int, ...] = ()
    if ranges.minimum is not None and ranges.maximum is not None:
        upper = tuple(
            a
            for a, (hi, top) in enumerate(
                zip(problem.upper, ranges.maximum, strict=True)
            )
            if hi is not None and top is not None and top < hi
        )
        lower = tuple(
            a
            for a, (lo, bottom) in enumerate(
                zip(problem.lower, ranges.minimum, strict=True)
            )
            if bottom > lo
        )
    return UnattainableBounds(
        status=ranges.status,
        method=UNATTAINABLE_BOUNDS.name,
        guarantee=UNATTAINABLE_BOUNDS.guarantee,
        parameters={"method": method},
        counters=ranges.counters,
        engine=ranges.engine,
        certificate=ranges.certificate,
        upper=upper,
        lower=lower,
        ranges=ranges,
        _sources=(problem,),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Uniqueness(ResultCore):
    """Outcome of :func:`optimum_uniqueness`.

    On top of the fields of :class:`~protee.results.ResultCore`: the status
    is ``optimal`` (the question is answered exactly); ``method`` is
    ``"optimum_uniqueness"``.

    Attributes
    ----------
    direction : tuple of (int, int) or None
        When the optimal flow is not the only one: a cycle of
        ``(arc, sign)`` pairs, ``sign`` being +1 to increase the arc's flow
        and -1 to decrease it. Pushing one unit along the cycle gives
        another optimal flow. ``None`` when the optimum is unique.

    Notes
    -----
    ``counters``: ``residual_edges``, the residual directions of zero
    reduced cost, and ``components``, their strongly connected components.
    ``inputs`` covers the problem, and the flow and potentials of the
    result tested.
    """

    direction: tuple[tuple[int, int], ...] | None = None

    @property
    def unique(self) -> bool:
        """True when the optimal flow is the only one."""
        return self.direction is None


def _residual_zero(
    problem: FlowProblem, result: FlowResult
) -> tuple[Digraph, list[tuple[int, int]]]:
    """Residual edges of zero reduced cost: directions keeping optimality."""
    assert result.flow is not None
    assert result.potentials is not None
    tol = _tolerance(problem)
    g = problem.graph
    tails: list[int] = []
    heads: list[int] = []
    edges: list[tuple[int, int]] = []
    for a, rc in enumerate(reduced_costs(problem, result.potentials)):
        if abs(rc) > tol:
            continue
        t, h = g.arc(a)
        x, hi = result.flow[a], problem.upper[a]
        if hi is None or x < hi:
            tails.append(t)
            heads.append(h)
            edges.append((a, 1))
        if x > problem.lower[a]:
            tails.append(h)
            heads.append(t)
            edges.append((a, -1))
    return Digraph(g.n, tuple(tails), tuple(heads)), edges


def _path(
    graph: Digraph,
    start: int,
    goal: int,
    allowed: set[int],
    banned_arc: int,
    edges: list[tuple[int, int]],
) -> list[int]:
    """Edges of a shortest path from ``start`` to ``goal`` inside ``allowed``."""
    pred = {start: -1}
    queue = deque((start,))
    while queue and goal not in pred:
        u = queue.popleft()
        for e in graph.out_arcs(u):
            v = graph.heads[e]
            if v in allowed and v not in pred and edges[e][0] != banned_arc:
                pred[v] = e
                queue.append(v)
    path = []
    v = goal
    while pred[v] != -1:
        e = pred[v]
        path.append(e)
        v = graph.tails[e]
    path.reverse()
    return path


def _find(parent: dict[int, int], v: int) -> int:
    """Root of ``v`` in a union-find forest, with path halving."""
    while parent[v] != v:
        parent[v] = parent[parent[v]]
        v = parent[v]
    return v


def optimum_uniqueness(problem: FlowProblem, result: FlowResult) -> Uniqueness:
    """Test whether an optimal flow is the only optimal flow.

    Another optimal flow differs by a circulation made of residual
    directions of zero reduced cost. The optimum is unique exactly when
    these directions contain no cycle other than going back and forth on
    one arc: in each strongly connected component, that means every arc
    is usable in both directions and the arcs form a tree. The test is
    exact for integer costs, whatever the degeneracy; it replaces the
    detection of multiple optima by cost perturbation.

    Parameters
    ----------
    problem : FlowProblem
    result : FlowResult
        An optimal result of ``problem``, with its potentials.

    Returns
    -------
    Uniqueness
        Status ``optimal``; ``direction`` is ``None`` when the optimum is
        unique.

    Raises
    ------
    ValueError
        If ``result`` is not optimal.
    """
    if not result.optimal:
        raise ValueError("the result is not optimal")
    graph, edges = _residual_zero(problem, result)
    comp = strong_components(graph)
    return Uniqueness(
        status=Status.OPTIMAL,
        method=OPTIMUM_UNIQUENESS.name,
        guarantee=OPTIMUM_UNIQUENESS.guarantee,
        counters={"residual_edges": graph.m, "components": len(set(comp))},
        direction=_direction(problem, graph, edges, comp),
        _sources=(problem, result.flow, result.potentials),
    )


def _direction(
    problem: FlowProblem,
    graph: Digraph,
    edges: list[tuple[int, int]],
    comp: Sequence[int],
) -> tuple[tuple[int, int], ...] | None:
    """A cycle of residual directions of zero reduced cost, other than
    going back and forth on one arc; ``None`` if there is none."""
    members: dict[int, set[int]] = {}
    for v, c in enumerate(comp):
        members.setdefault(c, set()).add(v)
    inside: dict[int, list[int]] = {}
    for e in range(graph.m):
        t, h = graph.arc(e)
        if comp[t] == comp[h]:
            inside.setdefault(comp[t], []).append(e)
    for c, es in inside.items():
        nodes = members[c]
        for e in es:
            if graph.tails[e] == graph.heads[e]:
                return (edges[e],)
        directions: dict[int, set[int]] = {}
        for e in es:
            directions.setdefault(edges[e][0], set()).add(edges[e][1])
        for e in es:
            a = edges[e][0]
            if len(directions[a]) == 1:
                back = _path(graph, graph.heads[e], graph.tails[e], nodes, a, edges)
                return (edges[e], *(edges[f] for f in back))
        if len(directions) >= len(nodes):
            # All arcs go both ways and close an undirected cycle: as many
            # arcs as nodes, or more, always hold one, so the loop returns.
            parent = {v: v for v in nodes}
            for a in sorted(directions):  # pragma: no branch
                t, h = problem.graph.arc(a)
                if _find(parent, t) == _find(parent, h):
                    forward = next(e for e in es if edges[e] == (a, 1))
                    back = _path(graph, h, t, nodes, a, edges)
                    return (edges[forward], *(edges[f] for f in back))
                parent[_find(parent, t)] = _find(parent, h)
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class BasisOptimality(ResultCore):
    """Outcome of :func:`basis_optimality`.

    On top of the fields of :class:`~protee.results.ResultCore`: the status
    is ``optimal`` (the question is answered exactly, for every vector);
    ``method`` is ``"basis_optimality"``; ``parameters`` is empty. Each
    field below but ``flow`` has one entry per cost vector, in the order
    of the vectors.

    Attributes
    ----------
    flow : tuple of int
        The flow of the basis, the optimal flow of the last solve of the
        prepared problem, the same for every vector.
    optimal : tuple of bool
        Whether the basis stays optimal for the vector: the potentials of
        its spanning tree prove ``flow`` optimal for these costs.
        ``False`` does not mean that ``flow`` is not optimal (see
        :func:`basis_optimality`).
    breaking : tuple of tuple of int
        The arcs that break the basis, in increasing order, empty when it
        stays optimal: arcs out of the tree whose reduced cost is negative
        while their flow is below its upper bound, or positive while it is
        above its lower bound.
    objective : tuple of int or float or None
        The value of ``flow`` for the vector, in the sense of the vectors,
        when the basis stays optimal (the optimal value); ``None``
        otherwise.
    potentials : tuple of tuple of int or float, or None
        The potentials of the spanning tree for the vector, of the
        minimization form, when the basis stays optimal: the certificate
        of optimality of ``flow``, in the convention of
        :class:`~protee.flow.FlowResult`; ``None`` otherwise.

    Notes
    -----
    ``counters``: ``vectors``, the number of cost vectors; ``tree_levels``,
    the depth of the spanning tree, the number of array steps that compute
    the potentials (zero without a vector); ``priced_arcs``, the reduced
    costs computed, the number of vectors times the arcs out of the tree.
    The work of a first solve of a prepared problem never solved is not
    counted (see :func:`basis_optimality`).

    ``inputs`` covers the problem of the last solve (graph, bounds, costs,
    supplies, sense), the pivot rule of the prepared problem, the cost
    vectors and their sense. Like the flow of a warm start, the basis may
    depend on the costs solved before when several optima exist, which the
    fingerprint does not cover (``docs/results.md``).
    """

    flow: tuple[int, ...]
    optimal: tuple[bool, ...]
    breaking: tuple[tuple[int, ...], ...]
    objective: tuple[Number | None, ...]
    potentials: tuple[tuple[Number, ...] | None, ...]


def _cost_problems(
    costs: Sequence[Sequence[Number]], problem: FlowProblem, sense: Sense
) -> list[FlowProblem]:
    """``problem`` with each cost vector, checked as
    :meth:`FlowProblem.with_cost` and :func:`~protee.flow.prepare` check
    costs."""
    try:
        rows = python_vectors(costs)
    except TypeError:
        raise TypeError(
            "costs must be a sequence of cost vectors, each with one cost per arc"
        ) from None
    m = problem.graph.m
    found = []
    for k, row in enumerate(rows):
        if len(row) != m:
            raise ValueError(f"cost vector {k}: expected {m} costs, got {len(row)}")
        for a, x in enumerate(row):
            if not _is_cost(x):
                raise TypeError(f"costs[{k}][{a}] must be a finite number, got {x!r}")
        try:
            vector = problem.with_cost(row, sense)
            check_float_costs(vector)
        except ValueError as error:
            raise ValueError(f"cost vector {k}: {error}") from None
        found.append(vector)
    return found


def basis_optimality(
    prepared: Prepared,
    costs: Sequence[Sequence[Number]],
    *,
    sense: Sense | None = None,
) -> BasisOptimality:
    """Whether the optimal basis of a prepared network simplex stays optimal
    for each of many cost vectors.

    The basis is the optimal spanning tree of the last solve of
    ``prepared``, with its flow. For each vector, the potentials of the
    tree and the reduced costs of the arcs out of it are computed for all
    the vectors at once, by array operations level by level of the tree
    (NumPy, imported on demand), without a pivot. The basis stays optimal
    when no arc breaks it: an arc whose reduced cost is negative while its
    flow is below its upper bound, or positive while it is above its lower
    bound. The bounds and the supplies are those of the prepared problem;
    only the costs change.

    The workflow of many weightings of one problem: prepare, solve once,
    test every vector here, then solve again, with a warm start, only the
    vectors that break the basis.

    **What the answer proves.** A basis that stays optimal proves its flow
    optimal for the vector, with the potentials of the tree as the
    certificate: the test is sufficient. It is not necessary: when the
    basis is degenerate (an arc of the tree at one of its bounds), a basis
    that breaks may still carry an optimal flow, which another basis of
    the same flow would prove; only a solve of the vector settles it.
    ``optimal[k] is False`` says that this basis breaks, not that the flow
    is not optimal. The answer also depends on the basis, hence on the
    warm state of ``prepared``: when several optimal bases exist, the
    costs solved before decide which one the last solve kept, and a vector
    may keep one and break another.

    Parameters
    ----------
    prepared : Prepared
        A problem prepared for ``network_simplex``
        (``prepare(problem, method="network_simplex")``), whose last solve
        is optimal. Never solved, it is solved first, for its prepared
        costs (that solve changes its state, as ``prepared.solve()``
        would).
    costs : sequence of sequence of int or float
        ``K`` cost vectors, one cost per arc in each: sequences, or a NumPy
        array of two dimensions (NumPy numbers read as Python numbers).
        ``K = 0`` is allowed. Int costs are exact, whatever their size;
        float costs are compared with the tolerance of the minimum cost
        flow methods.
    sense : {"min", "max"}, optional
        The sense of the vectors; that of the last solve by default.

    Returns
    -------
    BasisOptimality
        Status ``optimal``; per vector, whether the basis stays optimal,
        the arcs that break it, and, when it stays optimal, the objective
        and the potentials.

    Raises
    ------
    ValueError
        If ``prepared`` was prepared for another method; if its last solve
        is not optimal (infeasible or unbounded: there is no optimal
        basis); if a vector does not have one cost per arc, or is refused
        as :func:`~protee.flow.prepare` refuses float costs too large; if
        the sense is unknown; or if, with float costs, the objective of a
        vector that keeps the basis is beyond the float range.
    TypeError
        If ``prepared`` is not a prepared problem, ``costs`` not a sequence
        of vectors, or a cost not a finite number.

    Examples
    --------
    >>> from protee.flow import FlowProblem, prepare
    >>> from protee.graph import Digraph
    >>> g = Digraph.from_arcs(2, [(0, 1), (0, 1)])
    >>> p = FlowProblem(g, cost=(1, 2), supply=(1, -1))
    >>> prepared = prepare(p, method="network_simplex")
    >>> found = basis_optimality(prepared, [(1, 3), (2, 1)])
    >>> found.optimal, found.breaking, found.objective
    ((True, False), ((), (1,)), (1, None))
    """
    if not isinstance(prepared, Prepared):
        raise TypeError(f"basis_optimality reads a prepared problem, got {prepared!r}")
    if prepared.method.name != "network_simplex":
        raise ValueError(
            "basis_optimality reads the basis of network_simplex; prepare("
            f"problem, method='network_simplex'), not {prepared.method.name!r}"
        )
    assert isinstance(prepared, _PreparedSimplex)  # its only factory
    last = prepared._last
    if last is None:
        last = prepared._solve()
    if last.status is not Status.OPTIMAL:
        raise ValueError(
            "the last solve of the prepared problem is not optimal: "
            "there is no optimal basis"
        )
    assert last.flow is not None  # an optimal solve has a flow
    problem, flow = last.problem, last.flow
    sense = problem.sense if sense is None else sense
    _check_sense(sense)
    vectors = _cost_problems(costs, problem, sense)
    breaking: tuple[tuple[int, ...], ...] = ()
    potentials: tuple[tuple[Number, ...], ...] = ()
    counters = {"vectors": len(vectors), "tree_levels": 0, "priced_arcs": 0}
    if vectors:
        from protee.flow._basis import price

        found = price(
            prepared._simplex.basis(),
            problem.graph.tails,
            problem.graph.heads,
            [hi is None or x < hi for x, hi in zip(flow, problem.upper, strict=True)],
            [x > lo for x, lo in zip(flow, problem.lower, strict=True)],
            [signed_costs(vector) for vector in vectors],
        )
        breaking, potentials = found.breaking, found.potentials
        counters["tree_levels"] = found.levels
        counters["priced_arcs"] = found.priced_arcs
    kept = tuple(not arcs for arcs in breaking)
    return BasisOptimality(
        status=Status.OPTIMAL,
        method=BASIS_OPTIMALITY.name,
        guarantee=BASIS_OPTIMALITY.guarantee,
        counters=counters,
        flow=flow,
        optimal=kept,
        breaking=breaking,
        objective=tuple(
            v.objective(flow) if ok else None
            for v, ok in zip(vectors, kept, strict=True)
        ),
        potentials=tuple(
            pi if ok else None for pi, ok in zip(potentials, kept, strict=True)
        ),
        _sources=(
            problem,
            dict(prepared.parameters),
            tuple(vector.cost for vector in vectors),
            sense,
        ),
    )
