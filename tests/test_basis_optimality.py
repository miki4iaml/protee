# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""One optimal basis, many cost vectors: ``basis_optimality`` against
solving each vector again, by the network simplex and by NetworkX (HiGHS
for float costs)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from oracles import highs_oracle, networkx_oracle, problems, same_value

from protee.flow import FlowProblem, Status, prepare, solve
from protee.flow._basis import fits_int64
from protee.flow._normal import tolerance_for
from protee.flow._problem import Sense
from protee.flow._simplex import TREE
from protee.flow.diagnostics import BasisOptimality, basis_optimality, reduced_costs
from protee.graph import Digraph

type Number = int | float

TWO = Digraph.from_arcs(2, [(0, 1), (0, 1)])
# The example of docs/results.md: situations 0 storage, 1 transport,
# 2 operation, 3 maintenance; the transitions between them.
SITUATIONS = Digraph.from_arcs(
    4, [(0, 1), (1, 2), (2, 3), (3, 2), (2, 1), (1, 0), (3, 0)]
)
PROFILE = FlowProblem(
    SITUATIONS,
    lower=(1, 0, 1, 0, 0, 0, 0),
    upper=(4, None, 3, None, None, None, 2),
    cost=(2, 1, 3, 1, 1, 2, 4),
)
DAY = (2, 1, 3, 1, 2, 2, 5)
NIGHT = (3, 1, 2, 1, 1, 2, 1)


def check_proof(
    problem: FlowProblem, flow: Sequence[int], potentials: Sequence[Number]
) -> None:
    """The potentials prove ``flow`` optimal for ``problem``: complementary
    slackness, recomputed from the problem (tolerance for float costs)."""
    assert not problem.violations(flow)
    tol = tolerance_for(problem.cost) * (problem.graph.n + 2)
    for a, rc in enumerate(reduced_costs(problem, potentials)):
        hi = problem.upper[a]
        if hi is None or flow[a] < hi:
            assert rc >= -tol, (a, rc)
        if flow[a] > problem.lower[a]:
            assert rc <= tol, (a, rc)


def breaking_arcs(
    prepared: object, problem: FlowProblem, flow: Sequence[int], cost: Sequence[Number]
) -> tuple[int, ...]:
    """The real arcs out of the tree of the basis of ``prepared`` that break
    it for ``cost`` (minimization form), recomputed one by one in pure
    Python: the potentials give every arc of the tree a zero reduced cost,
    the root at 0, an artificial arc at the big-M cost ``(C + 1) (n + 1)``
    of the vector; an arc out of the tree breaks the basis when its reduced
    cost is negative while its flow is below its upper bound, or positive
    while it is above its lower bound (beyond the tolerance)."""
    basis = prepared._simplex.basis()  # type: ignore[attr-defined]
    g = problem.graph
    n, m = g.n, g.m
    if any(isinstance(c, float) for c in cost):
        cost = [float(c) for c in cost]
    big = (max(map(abs, cost), default=0) + 1) * (n + 1)
    pi: dict[int, Number] = {n: 0}
    for v in sorted(range(n), key=lambda v: basis.depth[v]):
        a, parent = basis.pred[v], basis.parent[v]
        c = cost[a] if a < m else big
        # Zero reduced cost: c - pi[tail] + pi[head] == 0 on the arc.
        pi[v] = pi[parent] + c if basis.up[v] else pi[parent] - c
    tol = tolerance_for(cost)
    found = []
    for a in range(m):
        if basis.state[a] == TREE:
            continue
        reduced = cost[a] - pi[g.tails[a]] + pi[g.heads[a]]
        hi = problem.upper[a]
        below = hi is None or flow[a] < hi
        above = flow[a] > problem.lower[a]
        if (below and reduced < -tol) or (above and reduced > tol):
            found.append(a)
    return tuple(found)


def non_degenerate(problem: FlowProblem, flow: Sequence[int], prepared: object) -> bool:
    """The root has one child, so that no cycle of a pivot crosses an
    artificial arc, and every real arc of the tree is strictly between its
    bounds: a pivot on any arc that breaks the basis moves the flow, and
    strictly improves it."""
    basis = prepared._simplex.basis()  # type: ignore[attr-defined]
    n, m = problem.graph.n, problem.graph.m
    tree = [basis.pred[v] for v in range(n)]
    return sum(a >= m for a in tree) == 1 and all(
        problem.lower[a] < flow[a]
        and (problem.upper[a] is None or flow[a] < cast(int, problem.upper[a]))
        for a in tree
        if a < m
    )


@st.composite
def interior_problems(draw: st.DrawFn) -> FlowProblem:
    """Connected problems whose supplies come from a flow strictly inside
    the bounds of a spanning tree: their optimal bases are often
    non-degenerate."""
    n = draw(st.integers(2, 6))
    arcs: list[tuple[int, int]] = []
    flow: list[int] = []
    for v in range(1, n):
        u = draw(st.integers(0, v - 1))
        arcs.append((u, v) if draw(st.booleans()) else (v, u))
        flow.append(draw(st.integers(1, 3)))
    for _ in range(draw(st.integers(0, 5))):
        arcs.append((draw(st.integers(0, n - 1)), draw(st.integers(0, n - 1))))
        flow.append(0)
    supply = [0] * n
    for (t, h), x in zip(arcs, flow, strict=True):
        supply[t] += x
        supply[h] -= x
    upper = [
        None if draw(st.integers(0, 2)) == 0 else x + draw(st.integers(1, 3))
        for x in flow
    ]
    return FlowProblem(
        Digraph.from_arcs(n, arcs),
        upper=upper,
        cost=[draw(st.integers(0, 6)) for _ in arcs],
        supply=supply,
        sense=draw(st.sampled_from(["min", "max"])),
    )


def better(value: Number, than: Number, sense: Sense) -> bool:
    return value < than if sense == "min" else value > than


@st.composite
def cost_vectors(
    draw: st.DrawFn, m: int, count: int = 5, floats: bool = False
) -> list[list[Number]]:
    number: st.SearchStrategy[Number] = (
        st.floats(-4, 6, allow_nan=False, width=32) if floats else st.integers(-4, 6)
    )
    return [draw(st.lists(number, min_size=m, max_size=m)) for _ in range(count)]


@given(
    problem=problems(),
    data=st.data(),
    sense=st.sampled_from([None, "min", "max"]),
)
@example(problem=PROFILE, data=None, sense=None)
@settings(max_examples=150)
def test_a_kept_basis_agrees_with_solving_each_vector(
    problem: FlowProblem, data: st.DataObject | None, sense: Sense | None
) -> None:
    prepared = prepare(problem, method="network_simplex")
    base = prepared.solve()
    if not base.optimal:
        return
    assert base.flow is not None
    m = problem.graph.m
    drawn = [DAY, NIGHT] if data is None else data.draw(cost_vectors(m))
    vectors = [problem.cost, *drawn]
    found = basis_optimality(prepared, vectors, sense=sense)
    assert found.status is Status.OPTIMAL
    assert found.flow == base.flow
    effective = problem.sense if sense is None else sense
    if effective == problem.sense:
        # The vector the basis was solved for keeps it, with the same
        # potentials and value.
        assert found.optimal[0]
        assert found.potentials[0] == base.potentials
        assert found.objective[0] == base.objective
    for k, cost in enumerate(vectors):
        vector = problem.with_cost(cost, effective)
        signed = cost if effective == "min" else [-c for c in cost]
        assert found.breaking[k] == breaking_arcs(prepared, problem, found.flow, signed)
        cold = solve(vector, method="network_simplex")
        oracle = networkx_oracle(vector)
        if found.optimal[k]:
            assert found.breaking[k] == ()
            pi = found.potentials[k]
            assert pi is not None
            check_proof(vector, found.flow, pi)
            assert found.objective[k] == vector.objective(found.flow)
            assert cold.status is Status.OPTIMAL
            assert cold.objective == found.objective[k]
            assert oracle == ("optimal", found.objective[k])
        else:
            assert found.breaking[k]
            assert (found.objective[k], found.potentials[k]) == (None, None)
            assert oracle[0] == cold.status.value


@given(problem=interior_problems(), data=st.data())
@settings(max_examples=100)
def test_a_non_degenerate_basis_that_breaks_has_a_better_optimum(
    problem: FlowProblem, data: st.DataObject
) -> None:
    prepared = prepare(problem, method="network_simplex")
    base = prepared.solve()
    if not base.optimal:
        return
    assert base.flow is not None
    if not non_degenerate(problem, base.flow, prepared):
        return
    vectors = data.draw(cost_vectors(problem.graph.m))
    found = basis_optimality(prepared, vectors)
    for k, cost in enumerate(vectors):
        if found.optimal[k]:
            continue
        # The flow of the basis is not optimal: a strictly better optimum
        # exists, or none (unbounded).
        vector = problem.with_cost(cost)
        cold = solve(vector, method="network_simplex")
        status, value = networkx_oracle(vector)
        assert status == cold.status.value
        assert cold.status in (Status.OPTIMAL, Status.UNBOUNDED)
        if value is not None:
            assert cold.objective == value
            assert better(value, vector.objective(found.flow), problem.sense)


@given(problem=problems(), data=st.data())
@settings(max_examples=80)
def test_float_costs_agree_with_highs(
    problem: FlowProblem, data: st.DataObject
) -> None:
    prepared = prepare(problem, method="network_simplex")
    if not prepared.solve().optimal:
        return
    vectors = data.draw(cost_vectors(problem.graph.m, floats=True))
    found = basis_optimality(prepared, vectors)
    for k, cost in enumerate(vectors):
        signed = cost if problem.sense == "min" else [-c for c in cost]
        assert found.breaking[k] == breaking_arcs(prepared, problem, found.flow, signed)
        if not found.optimal[k]:
            continue
        vector = problem.with_cost(cost)
        pi = found.potentials[k]
        assert pi is not None
        check_proof(vector, found.flow, pi)
        status, value = highs_oracle(vector)
        assert status == "optimal"
        assert same_value(found.objective[k], value)
        cold = solve(vector, method="network_simplex")
        assert same_value(cold.objective, found.objective[k])


def test_documented_example() -> None:
    # docs/results.md: the day weighting keeps the profile, the night one
    # breaks the basis on arc 6 (maintenance to storage), and a warm solve
    # finds the new profile.
    prepared = prepare(PROFILE, method="network_simplex")
    reference = prepared.solve()
    found = basis_optimality(prepared, [DAY, NIGHT])
    assert reference.flow == found.flow == (1, 0, 1, 1, 0, 1, 0)
    assert found.optimal == (True, False)
    assert found.breaking == ((), (6,))
    assert found.objective == (8, None)
    assert dict(found.counters) == {"vectors": 2, "tree_levels": 4, "priced_arcs": 8}
    night = prepared.solve(NIGHT)
    assert (night.flow, night.objective) == ((1, 1, 1, 0, 0, 0, 1), 7)
    assert solve(PROFILE.with_cost(NIGHT), method="network_simplex").objective == 7
    # The night basis, now the last solve, keeps the night weighting.
    assert basis_optimality(prepared, [NIGHT]).optimal == (True,)


def test_several_arcs_break_the_basis_in_increasing_order() -> None:
    # On the reference basis of the profile, the tree holds arcs 1, 3 and
    # 5; the potentials of this vector are 0, 2, 7 and 8 up to a constant,
    # and the reduced costs of the arcs out of it 5, 3, -10 and -7 (arcs 0,
    # 2, 4 and 6), all four below their upper bound: arcs 4 and 6 break it.
    prepared = prepare(PROFILE, method="network_simplex")
    prepared.solve()
    vector = (3, -5, 2, 1, -5, 2, 1)
    found = basis_optimality(prepared, [DAY, NIGHT, vector])
    assert found.breaking == ((), (6,), (4, 6))
    assert found.optimal == (True, False, False)
    assert breaking_arcs(prepared, PROFILE, found.flow, vector) == (4, 6)


def life_cycle_profile(seed: int, n: int = 30, m: int = 80) -> FlowProblem:
    """A bounded circulation of situations: each situation occurs at least
    once (a cycle through all of them, lower bounds 1), the other
    transitions are optional, every number of occurrences is bounded; the
    profile maximizes the severity of the transitions."""
    rng = random.Random(seed)
    arcs = [(v, (v + 1) % n) for v in range(n)]
    arcs += [
        cast(tuple[int, int], tuple(rng.sample(range(n), 2))) for _ in range(m - n)
    ]
    lower = [1] * n + [0] * (m - n)
    return FlowProblem(
        Digraph.from_arcs(n, arcs),
        lower=lower,
        upper=[lo + rng.randint(0, 3) for lo in lower],
        cost=[rng.randint(0, 9) for _ in range(m)],
        sense="max",
    )


def test_which_weightings_keep_the_optimal_profile() -> None:
    profile = life_cycle_profile(2026)
    rng = random.Random(512)
    weightings = [
        [
            rng.randint(1, 3) * c + (rng.randint(-6, 6) if rng.random() < 0.1 else 0)
            for c in profile.cost
        ]
        for _ in range(512)
    ]
    prepared = prepare(profile, method="network_simplex")
    reference = prepared.solve()
    assert reference.optimal
    found = basis_optimality(prepared, weightings)
    state = prepared._simplex.basis().state[: profile.graph.m]  # type: ignore[attr-defined]
    out = sum(1 for s in state if s != TREE)
    assert dict(found.counters)["priced_arcs"] == 512 * out
    same = broken_same = broken_other = 0
    for k, weights in enumerate(weightings):
        vector = profile.with_cost(weights)
        cold = solve(vector, method="network_simplex")
        assert cold.optimal
        if found.optimal[k]:
            same += 1
            assert cold.objective == found.objective[k]
            assert networkx_oracle(vector) == ("optimal", found.objective[k])
        elif cold.objective == vector.objective(found.flow):
            broken_same += 1  # degenerate: the profile stays optimal
        else:
            broken_other += 1
    # Every kind of answer occurs: kept, broken by degeneracy alone, broken
    # with a better profile.
    assert min(same, broken_same, broken_other) > 0
    assert same + broken_same + broken_other == 512


def test_a_degenerate_basis_may_break_while_its_flow_stays_optimal() -> None:
    # Both arcs full: (1, 1) is the only feasible flow, optimal for every
    # cost vector. The tree holds one arc at its upper bound (degenerate);
    # the other arc, out of the tree, breaks the basis for (3, 0).
    problem = FlowProblem(TWO, upper=(1, 1), cost=(0, 0), supply=(2, -2))
    prepared = prepare(problem, method="network_simplex")
    found = basis_optimality(prepared, [(3, 0), (0, 3)])
    assert found.flow == (1, 1)
    assert found.optimal == (False, True)
    assert found.breaking == ((0,), ())
    for cost in [(3, 0), (0, 3)]:
        vector = problem.with_cost(cost)
        assert solve(vector, method="network_simplex").objective == 3


def test_a_fixed_arc_never_breaks_the_basis() -> None:
    # Arc 0 is fixed at 1: whatever its cost, no flow can move it. The
    # network simplex would still price it (a bound flip); the diagnostic
    # does not count it.
    problem = FlowProblem(TWO, lower=(1, 0), upper=(1, None), supply=(2, -2))
    prepared = prepare(problem, method="network_simplex")
    found = basis_optimality(prepared, [(-100, 0), (100, 0), (0, -1)])
    assert found.flow == (1, 1)
    assert found.optimal == (True, True, True)
    assert found.objective == (-100, 100, -1)


def test_float_tolerance_is_that_of_the_flow_methods() -> None:
    problem = FlowProblem(TWO, cost=(1000.0, 1000.5), supply=(1, -1))
    prepared = prepare(problem, method="network_simplex")
    tol = tolerance_for((1000.0, 1000.0))
    found = basis_optimality(
        prepared, [(1000.0, 1000.0 - tol / 2), (1000.0, 1000.0 - 2 * tol)]
    )
    assert found.flow == (1, 0)
    assert found.optimal == (True, False)
    assert found.breaking == ((), (1,))
    # An int vector among float ones stays exact, apart from them.
    mixed = basis_optimality(prepared, [(1000.0, 999.9999995), (3, 2)])
    assert mixed.optimal == (True, False)
    exact = basis_optimality(prepared, [(2, 3), (2.0, 3.0)])
    assert exact.potentials[0] is not None
    assert exact.potentials[1] is not None
    assert all(isinstance(x, int) for x in exact.potentials[0])
    assert all(isinstance(x, float) for x in exact.potentials[1])


@pytest.mark.parametrize("big", [2**58, 2**70])
def test_int_costs_are_exact_whatever_their_size(big: int) -> None:
    # int64 arrays for 2**58 on two nodes, Python ints for 2**70: a
    # difference of one is seen either way, where float64 would miss it.
    assert fits_int64(big, 2) == (big == 2**58)
    problem = FlowProblem(TWO, cost=(big, big + 1), supply=(1, -1))
    prepared = prepare(problem, method="network_simplex")
    reference = prepared.solve()
    found = basis_optimality(prepared, [(big, big + 1), (big + 1, big), (big, big + 5)])
    assert found.optimal == (True, False, True)
    assert found.breaking[1] == (1,)
    assert found.objective == (big, None, big)
    assert found.potentials[0] == reference.potentials
    pi = found.potentials[2]
    assert pi is not None
    assert all(type(x) is int for x in pi)
    check_proof(problem.with_cost((big, big + 5)), found.flow, pi)


def test_int64_bound() -> None:
    # 3 ((C + 1) (n + 1) + n C) < 2**63: the largest such cost C, for 1
    # and 1000 nodes, keeps int64 arrays; one more does not.
    for n in (1, 1000):
        largest = ((2**63 - 1) // 3 - n - 1) // (2 * n + 1)
        assert fits_int64(largest, n)
        assert not fits_int64(largest + 1, n)


def test_the_basis_is_that_of_the_last_solve() -> None:
    problem = FlowProblem(TWO, upper=(1, 1), cost=(1, 2), supply=(1, -1))
    prepared = prepare(problem, method="network_simplex")
    # Never solved: it is solved first, for its prepared costs.
    first = basis_optimality(prepared, [(1, 3)])
    assert first.flow == (1, 0)
    # Solved already: a solve for the same costs needs no pivot, where a
    # cold one needs one.
    assert prepared.solve().counters["pivots"] == 0
    assert solve(problem, method="network_simplex").counters["pivots"] == 1
    prepared.solve((5, 1))
    second = basis_optimality(prepared, [(1, 3)])
    assert second.flow == (0, 1)
    assert second.optimal == (False,)
    # Refused costs leave the last solve as it was.
    with pytest.raises(TypeError):
        prepared.solve((1, "2"))  # type: ignore[arg-type]
    assert basis_optimality(prepared, [(1, 3)]) == second
    # The sense of the vectors is that of the last solve by default.
    prepared.solve((1, 2), "max")
    assert basis_optimality(prepared, [(1, 2)]).flow == (0, 1)
    assert basis_optimality(prepared, [(1, 2)]).optimal == (True,)
    assert basis_optimality(prepared, [(1, 2)], sense="min").optimal == (False,)
    assert basis_optimality(prepared, [(2, 1)], sense="min").objective == (1,)


def test_the_answer_depends_on_the_warm_state() -> None:
    # Two optimal flows for (1, 1): solved cold, the basis keeps arc 0;
    # after (5, 1), the warm-started basis keeps arc 1. The same call then
    # gives two answers under the same fingerprint (docs/results.md).
    problem = FlowProblem(TWO, upper=(1, 1), cost=(1, 1), supply=(1, -1))
    cold = prepare(problem, method="network_simplex")
    cold.solve()
    warm = prepare(problem, method="network_simplex")
    warm.solve((5, 1))
    warm.solve()
    vectors = [(1, 2)]
    first, second = basis_optimality(cold, vectors), basis_optimality(warm, vectors)
    assert (first.optimal, second.optimal) == ((True,), (False,))
    assert first.inputs == second.inputs


def test_numpy_vectors_are_read_as_python_numbers() -> None:
    prepared = prepare(PROFILE, method="network_simplex")
    lists = basis_optimality(prepared, [DAY, NIGHT])
    for costs in (
        np.array([DAY, NIGHT]),
        np.array([DAY, NIGHT], dtype=np.int8),
        [np.array(DAY), np.array(NIGHT, dtype=np.int16)],
        [list(map(np.int64, DAY)), NIGHT],
    ):
        found = basis_optimality(prepared, costs)  # type: ignore[arg-type]
        assert found == lists
        assert found.inputs == lists.inputs
        assert all(type(x) is int for x in found.objective if x is not None)
    single = np.array([DAY, NIGHT], dtype=np.float32)
    floats = basis_optimality(prepared, single)  # type: ignore[arg-type]
    assert floats.optimal == lists.optimal
    assert floats.objective == (8.0, None)
    assert type(floats.objective[0]) is float
    huge = np.array([[c * 2**70 for c in DAY]], dtype=object)
    assert basis_optimality(prepared, huge).objective == (8 * 2**70,)  # type: ignore[arg-type]


def test_no_vector() -> None:
    prepared = prepare(PROFILE, method="network_simplex")
    empty: tuple[Sequence[Sequence[int]], ...] = ([], (), np.empty((0, 7)))  # type: ignore[assignment]
    for costs in empty:
        found = basis_optimality(prepared, costs)
        assert (found.optimal, found.breaking, found.objective, found.potentials) == (
            (),
            (),
            (),
            (),
        )
        assert dict(found.counters) == {
            "vectors": 0,
            "tree_levels": 0,
            "priced_arcs": 0,
        }
        assert found.flow == (1, 0, 1, 1, 0, 1, 0)


def test_graphs_without_arcs_or_nodes() -> None:
    for n in (0, 3):
        problem = FlowProblem(Digraph(n, (), ()))
        prepared = prepare(problem, method="network_simplex")
        found = basis_optimality(prepared, [(), ()])
        assert found.optimal == (True, True)
        reference = prepared.solve().potentials
        assert found.potentials == (reference, reference)
        assert found.objective == (0, 0)
        assert dict(found.counters) == {
            "vectors": 2,
            "tree_levels": min(n, 1),
            "priced_arcs": 0,
        }


def test_refusals() -> None:
    for method in ("cycle_canceling", "successive_shortest_paths"):
        other = prepare(PROFILE, method=method)
        other.solve()
        with pytest.raises(
            ValueError,
            match=(
                rf"reads the basis of network_simplex; prepare\(problem, "
                rf"method='network_simplex'\), not '{method}'"
            ),
        ):
            basis_optimality(other, [DAY])
    with pytest.raises(TypeError, match="reads a prepared problem, got FlowProblem"):
        basis_optimality(PROFILE, [DAY])  # type: ignore[arg-type]
    prepared = prepare(PROFILE, method="network_simplex")
    with pytest.raises(ValueError, match="cost vector 1: expected 7 costs, got 6"):
        basis_optimality(prepared, [DAY, NIGHT[:6]])
    for bad in (True, math.nan, math.inf, "1", None, [1]):
        with pytest.raises(
            TypeError, match=r"costs\[1\]\[2\] must be a finite number, got"
        ):
            basis_optimality(prepared, [DAY, (3, 1, bad, 1, 1, 2, 1)])  # type: ignore[list-item]
    for flat in (DAY, np.array(DAY)):
        with pytest.raises(TypeError, match="costs must be a sequence of cost vectors"):
            basis_optimality(prepared, flat)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match="cost vector 0: the float costs are too large"
    ):
        basis_optimality(prepared, [(1e306, 0.0, 0, 0, 0, 0, 0)])
    with pytest.raises(
        ValueError, match=r"cost vector 0: cost\[0\] is an int beyond the float range"
    ):
        basis_optimality(prepared, [(2**1100, 0.5, 0, 0, 0, 0, 0)])
    with pytest.raises(ValueError, match="sense must be 'min' or 'max', got 'maximum'"):
        basis_optimality(prepared, [DAY], sense="maximum")  # type: ignore[arg-type]


def test_a_last_solve_that_is_not_optimal_is_refused() -> None:
    message = "the last solve of the prepared problem is not optimal"
    infeasible = FlowProblem(TWO, upper=(1, 1), supply=(3, -3))
    with pytest.raises(ValueError, match=message):
        basis_optimality(prepare(infeasible, method="network_simplex"), [(0, 0)])
    cycle = FlowProblem(Digraph.from_arcs(2, [(0, 1), (1, 0)]), cost=(1, 1))
    prepared = prepare(cycle, method="network_simplex")
    prepared.solve()
    assert basis_optimality(prepared, [(1, 1)]).optimal == (True,)
    assert prepared.solve((-1, 0)).status is Status.UNBOUNDED
    with pytest.raises(ValueError, match=message):
        basis_optimality(prepared, [(1, 1)])
    prepared.solve()
    assert basis_optimality(prepared, [(-1, 0)]).optimal == (False,)


def test_an_objective_beyond_the_float_range_is_refused() -> None:
    # As Prepared.solve refuses it.
    one = FlowProblem(Digraph.from_arcs(2, [(0, 1)]), supply=(1000, -1000))
    prepared = prepare(one, method="network_simplex")
    with pytest.raises(ValueError, match="beyond the float range"):
        prepared.solve((1e306,))
    with pytest.raises(ValueError, match="beyond the float range"):
        basis_optimality(prepared, [(1e306,)])
    assert basis_optimality(prepared, [(1e300,)]).objective == (1e300 * 1000,)


def test_result_type() -> None:
    found = basis_optimality(prepare(PROFILE, method="network_simplex"), [DAY])
    assert isinstance(found, BasisOptimality)
    assert found.method == "basis_optimality"
    assert dict(found.parameters) == {}
    assert found.certificate is None
