# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Registry of :mod:`protee.flow`: every problem, its methods and their
guarantees.

A problem solved by a choice of method lists the methods to choose from:
the minimum cost flow methods, the maximum flow methods, and, for the
problems that reduce to one of them (feasibility, disjoint paths), the
methods they run; the assignment methods, exact or a named heuristic. A diagnostic of :mod:`protee.flow.diagnostics` is a
method of its own, named after it: the minimum cost flow method it runs is
one of its parameters, ``method``, the keyword argument of the call.

The options of a method are the keyword arguments its function accepts,
and the names under which its results record them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from protee.results import Guarantee, GuaranteeKind, MethodInfo


def _by_name(*infos: MethodInfo) -> Mapping[str, MethodInfo]:
    return MappingProxyType({info.name: info for info in infos})


def _exact(statement: str) -> Guarantee:
    return Guarantee(GuaranteeKind.EXACT, statement)


_OPTIMAL_FLOW = _exact("optimal flow and optimal potentials")
_MAX_FLOW = _exact("maximum flow, with a minimum cut")
_FEASIBILITY = _exact("a feasible flow, or a violated cut (Gale, Hoffman)")
_DISJOINT = _exact(
    "k disjoint paths of minimum total cost, or a cut of capacity below k (Menger)"
)
_AMO = "Ahuja, Magnanti, Orlin, Network Flows (1993)"
_SCIPY = "(Virtanen et al., Nature Methods 17, 2020)"
_SSP = (
    "Edmonds, Karp (1972); Tomizawa (1971); Ahuja, Magnanti, Orlin (1993), section 9.7"
)
_SSP_CSGRAPH_DOMAIN = (
    "exact on int costs whose absolute sum, times 3, is below 2**53, or on "
    "costs that hold a float, read as floats, every int among them at most "
    "2**53; capacities and absolute supplies of the standard form summing "
    "below 2**62; larger ones refused"
)
_HIGHS = (
    "Huangfu, Hall, Parallelizing the dual revised simplex method, Mathematical "
    "Programming Computation 10(1) (2018); HiGHS (highs.dev); SciPy, "
    f"scipy.optimize.linprog {_SCIPY}"
)
#: The domain of highs, which computes in floats.
_HIGHS_DOMAIN = (
    "exact when the absolute bounds and supplies sum below 2**53, and so do "
    "the absolute int costs (or the costs hold a float, read as floats, every "
    "int among them at most 2**53); larger ones refused"
)

MIN_COST_FLOW: Mapping[str, MethodInfo] = _by_name(
    MethodInfo(
        name="network_simplex",
        problem="min_cost_flow",
        summary="Primal network simplex, strongly feasible trees (Cunningham), big-M start.",
        guarantee=_OPTIMAL_FLOW,
        complexity="finite (anti-cycling); pseudo-polynomial bounds in practice",
        reference=f"{_AMO}, ch. 11; Cunningham (1976)",
        warm_start=True,
        options=("pivot_rule",),
    ),
    MethodInfo(
        name="cycle_canceling",
        problem="min_cost_flow",
        summary="Feasible flow by maximum flow, then cancel negative residual cycles (Bellman-Ford).",
        guarantee=_OPTIMAL_FLOW,
        complexity="O(n m^2 C U)",
        reference="Klein (1967); Ahuja, Magnanti, Orlin (1993), section 9.6",
    ),
    MethodInfo(
        name="successive_shortest_paths",
        problem="min_cost_flow",
        summary="Augment along shortest paths with node potentials (Dijkstra on reduced costs).",
        guarantee=_OPTIMAL_FLOW,
        complexity=(
            "O(U (n + m) log n), U the total supply after saturation: at "
            "most U + 1 Dijkstra runs with a binary heap"
        ),
        reference=_SSP,
    ),
    MethodInfo(
        name="successive_shortest_paths_csgraph",
        problem="min_cost_flow",
        summary=(
            "Successive shortest paths, each Dijkstra run on the reduced costs "
            "by SciPy (scipy.sparse.csgraph.dijkstra, compiled); protee augments "
            "along the canonical shortest path tree of the distances (tight "
            "edges, breadth first, smallest edge index), and checks the flow "
            "against the potentials at the end. Infeasibility cut by "
            "dinic_csgraph, or dinic beyond its domain."
        ),
        guarantee=_exact(f"optimal flow and optimal potentials: {_SSP_CSGRAPH_DOMAIN}"),
        complexity=(
            "O(U (n + m) log n), U the total supply after saturation: at "
            "most U + 1 Dijkstra runs by SciPy, each with O(n + m) array "
            "operations around it"
        ),
        reference=f"{_SSP}; SciPy, scipy.sparse.csgraph.dijkstra {_SCIPY}",
    ),
    MethodInfo(
        name="highs",
        problem="min_cost_flow",
        summary=(
            "Linear program on the node-arc incidence matrix, solved by the dual "
            "simplex of HiGHS (scipy.optimize.linprog, highs-ds, compiled); protee "
            "rounds the basic flow and checks it exactly, and takes the potentials "
            "from the duals of the conservation constraints, rounded and checked "
            "exactly for int costs; float costs are divided by a power of two "
            "(exactly) and read with a dual tolerance of 1e-10. Infeasibility cut "
            "by dinic_csgraph, or dinic beyond its domain. A reference linear "
            "program, beside the network methods."
        ),
        guarantee=_exact(f"optimal flow and optimal potentials: {_HIGHS_DOMAIN}"),
        complexity=(
            "finite (dual simplex); no polynomial bound; slow on large networks"
        ),
        reference=_HIGHS,
    ),
)

_SCIPY_FLOW = f"SciPy, scipy.sparse.csgraph.maximum_flow {_SCIPY}"

MAX_FLOW: Mapping[str, MethodInfo] = _by_name(
    MethodInfo(
        name="dinic",
        problem="max_flow",
        summary="Blocking flows on the level graph of the residual network.",
        guarantee=_MAX_FLOW,
        complexity="O(n^2 m)",
        reference=f"Dinic (1970); {_AMO}, ch. 7",
    ),
    MethodInfo(
        name="dinic_csgraph",
        problem="max_flow",
        summary=(
            "Dinic's algorithm by SciPy (scipy.sparse.csgraph.maximum_flow, "
            "compiled), on the capacities summed by pair of nodes, in 32-bit ints; "
            "protee shares the flow of each pair among its arcs by increasing "
            "index, and recomputes the minimum cut on the residual network, "
            "checked against the value."
        ),
        guarantee=_exact(
            "maximum flow, with a minimum cut: exact when, between two nodes, the "
            "capacities in both directions sum to at most 2**31 - 1 (the arcs "
            "without capacity standing for the capacity of a cut); larger sums "
            "refused"
        ),
        complexity="O(n^2 m), plus O(m log m) to sum the capacities by pair",
        reference=f"Dinic (1970); {_SCIPY_FLOW}",
    ),
    MethodInfo(
        name="edmonds_karp",
        problem="max_flow",
        summary="Augment along shortest paths of the residual network (breadth-first search).",
        guarantee=_MAX_FLOW,
        complexity="O(n m^2)",
        reference=f"Edmonds, Karp (1972); {_AMO}, ch. 7",
    ),
)

FEASIBILITY: Mapping[str, MethodInfo] = _by_name(
    MethodInfo(
        name="dinic",
        problem="feasibility",
        summary=(
            "Lower bounds removed, supplies routed from a super-source to a "
            "super-sink by Dinic's maximum flow; the source side of a minimum "
            "cut is a violated cut."
        ),
        guarantee=_FEASIBILITY,
        complexity="O(n^2 m): one maximum flow on n + 2 nodes",
        reference=f"Gale (1957); Hoffman (1960); {_AMO}, ch. 6 (flows with lower bounds)",
    ),
    MethodInfo(
        name="dinic_csgraph",
        problem="feasibility",
        summary=(
            "Lower bounds removed, supplies routed from a super-source to a "
            "super-sink by Dinic's maximum flow by SciPy (dinic_csgraph of "
            "max_flow); the source side of a minimum cut is a violated cut."
        ),
        guarantee=_exact(
            "a feasible flow, or a violated cut (Gale, Hoffman): exact when, once "
            "the lower bounds are removed, each supply and each demand are at "
            "most 2**31 - 1, and so are, between two nodes, the upper minus lower "
            "bounds in both directions summed (the arcs without upper bound "
            "standing for the total supply); larger ones refused"
        ),
        complexity=(
            "O(n^2 m): one maximum flow on n + 2 nodes, plus O(m log m) to sum "
            "the capacities by pair"
        ),
        reference=(
            f"Gale (1957); Hoffman (1960); {_AMO}, ch. 6 (flows with lower "
            f"bounds); {_SCIPY_FLOW}"
        ),
    ),
    MethodInfo(
        name="edmonds_karp",
        problem="feasibility",
        summary=(
            "Lower bounds removed, supplies routed from a super-source to a "
            "super-sink by Edmonds-Karp's maximum flow; the source side of a "
            "minimum cut is a violated cut."
        ),
        guarantee=_FEASIBILITY,
        complexity="O(n m^2): one maximum flow on n + 2 nodes",
        reference=f"Gale (1957); Hoffman (1960); {_AMO}, ch. 6 (flows with lower bounds)",
    ),
)

_SUURBALLE = "Suurballe (1974); Suurballe, Tarjan (1984); Menger (1927)"


def _disjoint_summary(solver: str, counter: str = "Dinic's maximum flow") -> str:
    """The summary of a method of the disjoint paths: the minimum cost flow
    ``solver``, and the maximum flow ``counter`` that counts the paths."""
    return (
        "Minimum cost flow of value k with unit capacities, nodes split for "
        f"node-disjoint paths (Suurballe's problem), solved by {solver}; "
        f"{counter} counts the disjoint paths (Menger)."
    )


DISJOINT_PATHS: Mapping[str, MethodInfo] = _by_name(
    MethodInfo(
        name="network_simplex",
        problem="disjoint_paths",
        summary=_disjoint_summary("the network simplex"),
        guarantee=_DISJOINT,
        complexity=(
            "that of network_simplex on n nodes and m arcs "
            "(2n and m + n for node-disjoint paths), plus O(n^2 m)"
        ),
        reference=_SUURBALLE,
        options=("disjoint",),
    ),
    MethodInfo(
        name="cycle_canceling",
        problem="disjoint_paths",
        summary=_disjoint_summary("cycle canceling"),
        guarantee=_DISJOINT,
        complexity="O(n m^2 C) with unit capacities, plus O(n^2 m)",
        reference=_SUURBALLE,
        options=("disjoint",),
    ),
    MethodInfo(
        name="successive_shortest_paths",
        problem="disjoint_paths",
        summary=_disjoint_summary("successive shortest paths"),
        guarantee=_DISJOINT,
        complexity=(
            "O(k (n + m) log n): k augmentations of one unit, each a Dijkstra "
            "run with a binary heap, plus O(n^2 m)"
        ),
        reference=_SUURBALLE,
        options=("disjoint",),
    ),
    MethodInfo(
        name="successive_shortest_paths_csgraph",
        problem="disjoint_paths",
        summary=_disjoint_summary(
            "successive shortest paths whose Dijkstra runs are SciPy's",
            "SciPy's Dinic (dinic_csgraph)",
        ),
        guarantee=_exact(
            "k disjoint paths of minimum total cost, or a cut of capacity below "
            "k (Menger): exact on int costs whose sum, times 3, is below 2**53, "
            "or on costs that hold a float, read as floats, every int among "
            "them at most 2**53; larger ints refused"
        ),
        complexity=(
            "O(k (n + m) log n): k augmentations of one unit, each a Dijkstra "
            "run by SciPy, plus O(n^2 m) for the count by SciPy's Dinic"
        ),
        reference=f"{_SUURBALLE}; {_SSP}; SciPy, scipy.sparse.csgraph {_SCIPY}",
        options=("disjoint",),
    ),
    MethodInfo(
        name="highs",
        problem="disjoint_paths",
        summary=_disjoint_summary(
            "the dual simplex of HiGHS (the linear program of highs)",
            "SciPy's Dinic (dinic_csgraph)",
        ),
        guarantee=_exact(
            "k disjoint paths of minimum total cost, or a cut of capacity below k "
            "(Menger): exact when the absolute int costs sum below 2**53 (or the "
            "costs hold a float, read as floats, every int among them at most "
            "2**53); larger ones refused"
        ),
        complexity=(
            "that of highs on n nodes and m arcs (2n and m + n for node-disjoint "
            "paths), plus O(n^2 m) for the count by SciPy's Dinic"
        ),
        reference=f"{_SUURBALLE}; {_HIGHS}; SciPy, scipy.sparse.csgraph.maximum_flow",
        options=("disjoint",),
    ),
)

_ASSIGNED = _exact("optimal assignment and dual values, or a Hall set")
_HALL = "Hall (1935)"

ASSIGNMENT: Mapping[str, MethodInfo] = _by_name(
    MethodInfo(
        name="jonker_volgenant",
        problem="assignment",
        summary=(
            "Shortest augmenting paths on the dense cost matrix by SciPy "
            "(scipy.optimize.linear_sum_assignment, compiled), each column "
            "repeated by its capacity; dual values recovered by protee from the "
            "residual network (Bellman-Ford by passes). Domain: int costs with "
            "2 (r + c') max|c| below 2**53 (exact), or floats, every int among "
            "them at most 2**53; larger ints refused."
        ),
        guarantee=_exact(
            "optimal assignment and dual values, or a Hall set: exact on int "
            "costs with 2 (r + c') max|c| below 2**53, r rows and c' columns "
            "after repetition, or on costs that hold a float, read as floats, "
            "every int among them at most 2**53; larger ints refused"
        ),
        complexity=(
            "O(r^2 c') for r rows and c' columns after repetition (c' at most "
            "c r), plus O(p r c) for the dual values, p <= r + c + 2 passes; "
            "O(r^2 c) for a Hall set"
        ),
        reference=(
            "Jonker, Volgenant, Computing 38 (1987); Crouse, IEEE Transactions "
            "on Aerospace and Electronic Systems 52(4) (2016); SciPy, "
            "scipy.optimize.linear_sum_assignment (Virtanen et al., Nature "
            f"Methods 17, 2020); {_HALL}"
        ),
    ),
    MethodInfo(
        name="network_simplex",
        problem="assignment",
        summary=(
            "Minimum cost flow from the rows to a sink through the columns, by "
            "the network simplex of protee; exact on ints of any size; warm "
            "start for new costs."
        ),
        guarantee=_ASSIGNED,
        complexity=(
            "that of network_simplex on r + c + 1 nodes and the admitted pairs "
            "plus c arcs; O(r^2 c) for a Hall set"
        ),
        reference=f"{_AMO}, ch. 11 and ch. 12 (assignments); {_HALL}",
        warm_start=True,
    ),
    MethodInfo(
        name="greedy",
        problem="assignment",
        summary=(
            "Rows in the order given, each takes its cheapest admitted column "
            "with a place left; a row left without one is placed by an "
            "augmenting path, regardless of costs. Lower bound: the row minima, "
            "or the column minima when the rows fill every place."
        ),
        guarantee=Guarantee(
            GuaranteeKind.BOUNDED,
            "a complete assignment whenever one exists, with a lower bound and "
            "its gap; or a Hall set",
        ),
        complexity="O(r c) for the rule, O(r^2 c) with repairs",
        reference=(
            "Avis, A survey of heuristics for the weighted matching problem, "
            f"Networks 13(4) (1983); {_HALL}"
        ),
    ),
)

FLOW_RANGES = MethodInfo(
    name="flow_ranges",
    problem="flow_ranges",
    summary=(
        "Least and greatest flow of each arc: two linear programs per arc on "
        "one prepared problem, solved by the minimum cost flow method given "
        "as method; at the optimum, over the optimal face given by "
        "complementary slackness."
    ),
    guarantee=_exact(
        "least and greatest flow of each arc, over the feasible or the optimal flows"
    ),
    complexity=(
        "Theta(m) solves: 2m of the minimum cost flow method (2m + 1 at the "
        "optimum), each at least linear in n + m, with a warm start for the network "
        "simplex; aimed at small and medium problems"
    ),
    reference=f"{_AMO}, ch. 9 (optimality conditions)",
    options=("method", "at_optimum"),
)

UNATTAINABLE_BOUNDS = MethodInfo(
    name="unattainable_bounds",
    problem="unattainable_bounds",
    summary=(
        "Bounds that no feasible flow reaches, read from the flow ranges over "
        "the feasible flows."
    ),
    guarantee=_exact("every lower or upper bound that no feasible flow reaches"),
    complexity=(
        "that of flow_ranges over the feasible flows: Theta(m) solves, 2m of "
        "the minimum cost flow method; aimed at small and medium problems"
    ),
    reference=f"{_AMO}, ch. 9 (optimality conditions)",
    options=("method",),
)

OPTIMUM_UNIQUENESS = MethodInfo(
    name="optimum_uniqueness",
    problem="optimum_uniqueness",
    summary=(
        "Residual directions of zero reduced cost: the optimum is unique when, "
        "in each strongly connected component, every arc goes both ways and "
        "the arcs form a tree."
    ),
    guarantee=_exact(
        "whether the optimal flow is unique, and a direction towards another "
        "optimal flow when it is not (exact for integer costs)"
    ),
    complexity="O(n + m log m)",
    reference=f"{_AMO}, ch. 9 (reduced cost optimality); Tarjan (1972)",
)

BASIS_OPTIMALITY = MethodInfo(
    name="basis_optimality",
    problem="basis_optimality",
    summary=(
        "Reduced costs of many cost vectors at once, by array operations level "
        "by level of the optimal spanning tree of a network simplex prepared "
        "and solved: for each vector, whether the potentials of the tree still "
        "prove the flow of the basis optimal, and the arcs that break it; no "
        "pivot."
    ),
    guarantee=_exact(
        "for each cost vector, whether the optimal basis stays optimal (exact "
        "for int costs); a basis that stays optimal proves its flow optimal, a "
        "basis that breaks may still carry an optimal flow (degeneracy)"
    ),
    complexity=(
        "O(K (n + m)) array operations for K cost vectors, in d steps for a "
        "tree of depth d, plus O(K m) to check the vectors"
    ),
    reference=(
        f"{_AMO}, ch. 9 (reduced cost optimality) and ch. 11 (network simplex); "
        "Dantzig, Linear Programming and Extensions (1963)"
    ),
)

_REGISTRY: tuple[MethodInfo, ...] = (
    *MIN_COST_FLOW.values(),
    *MAX_FLOW.values(),
    *FEASIBILITY.values(),
    *DISJOINT_PATHS.values(),
    *ASSIGNMENT.values(),
    FLOW_RANGES,
    UNATTAINABLE_BOUNDS,
    OPTIMUM_UNIQUENESS,
    BASIS_OPTIMALITY,
)

PROBLEMS: tuple[str, ...] = tuple(dict.fromkeys(info.problem for info in _REGISTRY))


def methods(problem: str | None = None) -> tuple[MethodInfo, ...]:
    """The methods of :mod:`protee.flow`, in a fixed order.

    Parameters
    ----------
    problem : str, optional
        Only the methods of this problem: ``"min_cost_flow"`` (:func:`solve`
        and :func:`prepare`), ``"max_flow"`` (:func:`max_flow`),
        ``"feasibility"`` (:func:`check_feasibility`), ``"disjoint_paths"``
        (:func:`disjoint_paths`), ``"assignment"`` (:func:`assignment` and
        :func:`prepare_assignment`), or a diagnostic of
        :mod:`protee.flow.diagnostics`: ``"flow_ranges"``,
        ``"unattainable_bounds"``, ``"optimum_uniqueness"``,
        ``"basis_optimality"``. Every method of every problem by default.

    Returns
    -------
    tuple of MethodInfo
        Each with its problem and its guarantee; the minimum cost flow
        methods come first.

    Raises
    ------
    ValueError
        If the problem is unknown.

    Examples
    --------
    >>> [info.name for info in methods("max_flow")]
    ['dinic', 'dinic_csgraph', 'edmonds_karp']
    """
    if problem is None:
        return _REGISTRY
    if problem not in PROBLEMS:
        raise ValueError(
            f"unknown flow problem {problem!r}; choose among {list(PROBLEMS)}"
        )
    return tuple(info for info in _REGISTRY if info.problem == problem)


def min_cost_flow_method(name: str) -> MethodInfo:
    """The minimum cost flow method ``name``.

    Raises
    ------
    ValueError
        If the method is unknown.
    """
    if name not in MIN_COST_FLOW:
        raise ValueError(
            f"unknown flow method {name!r}; choose among {sorted(MIN_COST_FLOW)}"
        )
    return MIN_COST_FLOW[name]
