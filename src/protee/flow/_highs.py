# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The minimum cost flow method ``highs``: the linear program on the
node-arc incidence matrix, solved by the dual simplex of HiGHS through
``scipy.optimize.linprog`` (``method="highs-ds"``).

HiGHS computes in 64-bit floats, with tolerances. protee checks its answer
exactly before returning it: the flow, rounded to ints, must satisfy every
bound and every conservation constraint; the potentials, the duals of the
conservation constraints (rounded to ints for int costs), must satisfy
complementary slackness with it. Any other answer raises a
``RuntimeError``, never a wrong result. The orchestration of
:class:`~protee.flow.Prepared` keeps the improving cycle, sought before
HiGHS runs, and the violated cut of an infeasible problem.

Float costs are divided by a power of two, exactly, so that the largest
is below 1 in absolute value, and HiGHS reads them with a dual
feasibility tolerance of ``1e-10``: at most a fifth of the tolerance of
the float methods of protee (``1e-9`` times the largest absolute cost, or
``1e-9`` when it is below 1), so that an optimum of HiGHS passes the check
of the potentials (that tolerance times ``n + 2``). With its default
tolerance, ``1e-7`` whatever the costs, HiGHS could stop on costs that
differ by ``1e-8``, which protee tells apart. Int costs are given as they
are: their reduced costs are ints.

This module imports NumPy and SciPy: the factory of
:func:`~protee.flow.prepare` imports it in its body, so that ``import
protee.flow`` stays light.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import csc_array

from protee._arrays import array_view
from protee._csgraph import CsgraphDomainError, float_ints_refusal
from protee.flow._methods import Prepared
from protee.flow._normal import signed_costs, tolerance_for
from protee.flow._problem import FlowProblem
from protee.results import MethodInfo

type Number = int | float

#: Ints below it are floats exactly, and so are their sums below it.
_EXACT = 2**53

#: The dual feasibility tolerance of HiGHS for float costs, scaled below 1.
_DUAL_TOLERANCE = 1e-10

#: The largest distance of a flow of HiGHS to an int, relative to it.
_INTEGRAL = 1e-6


def structure_refusal(problem: FlowProblem) -> str | None:
    """Why ``highs`` refuses the bounds and the supplies of ``problem``, or
    ``None`` when they are in its domain.

    The domain: the absolute values of the lower bounds, of the finite
    upper bounds and of the supplies sum below ``2**53``. Every basic flow
    then has an int below ``2**53`` on each arc (the flow of an arc of the
    basis is the supply of a subtree, plus flows of arcs at one of their
    bounds), which a float holds exactly.
    """
    total = (
        sum(abs(x) for x in problem.lower)
        + sum(abs(x) for x in problem.upper if x is not None)
        + sum(abs(b) for b in problem.supply)
    )
    if total >= _EXACT:
        return (
            "highs computes in floats: the absolute bounds and supplies sum to "
            f"{total}, at least 2**53; use network_simplex, exact on ints of any size"
        )
    return None


def cost_refusal(cost: Sequence[Number]) -> str | None:
    """Why ``highs`` refuses the costs ``cost``, or ``None`` when they are in
    its domain.

    The domain: ints whose absolute values sum below ``2**53``, so that
    every potential of a basis, and every reduced cost, is an int that a
    float holds exactly (each is a sum of costs of distinct arcs); or costs
    with a float, which every minimum cost flow method bounds
    (:func:`~protee.flow._normal.check_float_costs`), read as floats, every
    int among them at most ``2**53`` in absolute value, which a float holds
    (:func:`~protee._csgraph.float_ints_refusal`).
    """
    if not all(isinstance(c, int) for c in cost):
        return float_ints_refusal("highs", "network_simplex", cost)
    total = sum(abs(c) for c in cost)
    if total >= _EXACT:
        return (
            "highs computes in floats: the absolute int costs sum to "
            f"{total}, at least 2**53; use network_simplex, exact on ints of any size"
        )
    return None


class _Linprog(Protocol):
    """The call of ``scipy.optimize.linprog`` made here. SciPy reads a
    sparse ``A_eq`` with the HiGHS methods (``_linprog_highs.py``), and the
    bounds as an array of two columns; the stubs of SciPy type neither. Its
    answer: ``status``, ``message``, ``x`` and ``eqlin.marginals``."""

    def __call__(
        self,
        c: NDArray[np.float64],
        *,
        A_eq: csc_array,
        b_eq: NDArray[np.float64],
        bounds: NDArray[np.float64],
        method: str,
        options: Mapping[str, float],
    ) -> Any: ...


class _Program(NamedTuple):
    """The linear program of a flow problem, but its costs: what HiGHS
    reads, and what protee checks its answer against."""

    matrix: csc_array
    supply: NDArray[np.float64]
    bounds: NDArray[np.float64]
    tails: NDArray[np.int64]
    heads: NDArray[np.int64]
    lower: NDArray[np.int64]
    upper: NDArray[np.int64]
    free: NDArray[np.bool_]


def _program(problem: FlowProblem) -> _Program:
    """The node-arc incidence matrix (``+1`` at the tail of an arc, ``-1``
    at its head, an empty column for a loop), canonical: rows sorted in
    each column, built from ``(data, indices, indptr)``."""
    g = problem.graph
    n, m = g.n, g.m
    view = array_view(g)
    tails, heads = view.tails, view.heads
    inner = tails != heads
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(np.where(inner, 2, 0), out=indptr[1:])
    t, h = tails[inner], heads[inner]
    rows = np.empty(2 * len(t), dtype=np.int64)
    rows[0::2] = np.minimum(t, h)
    rows[1::2] = np.maximum(t, h)
    data = np.empty(2 * len(t), dtype=np.float64)
    data[0::2] = np.where(t < h, 1.0, -1.0)
    data[1::2] = -data[0::2]
    free = np.array([hi is None for hi in problem.upper], dtype=np.bool_)
    lower = np.array(problem.lower, dtype=np.int64)
    upper = np.array([0 if hi is None else hi for hi in problem.upper], dtype=np.int64)
    bounds = np.column_stack(
        (lower.astype(np.float64), np.where(free, np.inf, upper.astype(np.float64)))
    )
    return _Program(
        matrix=csc_array((data, rows, indptr), shape=(n, m)),
        supply=np.array(problem.supply, dtype=np.float64),
        bounds=bounds,
        tails=tails,
        heads=heads,
        lower=lower,
        upper=upper,
        free=free,
    )


def _first(flags: NDArray[np.bool_]) -> int:
    return int(np.flatnonzero(flags)[0])


def _flow(problem: FlowProblem, x: NDArray[np.float64]) -> list[int]:
    """The flow of HiGHS, rounded to ints and checked exactly."""
    whole = np.rint(x)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(x) | (np.abs(whole) >= _EXACT)
        bad |= np.abs(x - whole) > _INTEGRAL * np.maximum(1.0, np.abs(x))
    if bad.any():
        a = _first(bad)
        raise RuntimeError(
            f"HiGHS returned a flow of {x[a].item()!r} on arc {a}, not an int "
            "below 2**53"
        )
    flow: list[int] = whole.astype(np.int64).tolist()
    wrong = problem.violations(flow)
    if wrong:
        raise RuntimeError(
            f"HiGHS returned a flow that violates the problem: {wrong[0]}"
        )
    return flow


def _potentials(
    program: _Program,
    cost: Sequence[Number],
    flow: Sequence[int],
    duals: NDArray[np.float64],
) -> list[Number]:
    """The potentials of HiGHS, rounded to ints for int costs, checked
    against ``flow`` by complementary slackness: exactly for int costs,
    with the tolerance of the diagnostics for float costs."""
    ints = all(isinstance(c, int) for c in cost)
    n = len(duals)
    bad_duals = ~np.isfinite(duals)
    if ints:
        bad_duals |= np.abs(duals) >= _EXACT
    if bad_duals.any():
        v = _first(bad_duals)
        raise RuntimeError(
            f"HiGHS duals do not certify the optimum: node {v} has the dual "
            f"{duals[v].item()!r}"
        )
    tolerance: float
    if ints:
        # Below 2**53 each: the reduced costs stay within 64 bits.
        pi: NDArray[np.int64] | NDArray[np.float64] = np.rint(duals).astype(np.int64)
        c: NDArray[np.int64] | NDArray[np.float64] = np.array(cost, dtype=np.int64)
        tolerance = 0.0
    else:
        pi = duals + 0.0  # no negative zero
        c = np.array(cost, dtype=np.float64)
        tolerance = tolerance_for(cost) * (n + 2)
    reduced = c - pi[program.tails] + pi[program.heads]
    x = np.array(flow, dtype=np.int64)
    below = program.free | (x < program.upper)
    above = x > program.lower
    bad = (below & (reduced < -tolerance)) | (above & (reduced > tolerance))
    if bad.any():
        a = _first(bad)
        raise RuntimeError(
            f"HiGHS duals do not certify the optimum: arc {a}, of flow {flow[a]}, "
            f"has the reduced cost {reduced[a].item()!r}"
        )
    found: list[Number] = pi.tolist()
    return found


class PreparedHighs(Prepared):
    """A flow problem prepared for ``highs``.

    The bounds and the supplies are checked at once (:func:`structure_refusal`),
    the costs of each solve before it (:func:`cost_refusal`); the linear
    program is built at the first solve, and kept.

    Raises
    ------
    ValueError
        If the bounds, the supplies or the costs are outside the domain of
        ``highs``.
    """

    def __init__(self, problem: FlowProblem, method: MethodInfo) -> None:
        refusal = structure_refusal(problem)
        if refusal is not None:
            raise CsgraphDomainError(refusal)
        super().__init__(problem, method)
        self._program: _Program | None = None

    def _admit(self, problem: FlowProblem) -> None:
        super()._admit(problem)
        refusal = cost_refusal(problem.cost)
        if refusal is not None:
            raise CsgraphDomainError(refusal)

    def _run(
        self, problem: FlowProblem, counters: dict[str, int]
    ) -> tuple[list[int], list[Number]] | None:
        g = problem.graph
        if g.m == 0:  # SciPy refuses a program without variable
            return None if any(problem.supply) else ([], [0] * g.n)
        if self._program is None:
            self._program = _program(self.problem)
        program = self._program
        cost = signed_costs(problem)
        c = np.array(cost, dtype=np.float64)
        exponent = 0
        options: dict[str, float] = {}
        if not all(isinstance(x, int) for x in cost):
            largest = float(np.max(np.abs(c)))
            if largest > 1.0:
                exponent = math.frexp(largest)[1]
                c = np.ldexp(c, -exponent)
            options["dual_feasibility_tolerance"] = _DUAL_TOLERANCE
        found = cast(_Linprog, linprog)(
            c,
            A_eq=program.matrix,
            b_eq=program.supply,
            bounds=program.bounds,
            method="highs-ds",
            options=options,
        )
        counters.update(
            lp_solves=1,
            lp_rows=g.n,
            lp_columns=g.m,
            lp_nonzeros=int(program.matrix.nnz),
        )
        status, message = int(found.status), str(found.message)
        if status == 2:
            if self.feasibility().feasible:
                raise RuntimeError(
                    "HiGHS reports an infeasible problem, but a feasible flow "
                    f"exists: {message}"
                )
            return None
        if status == 3:
            raise RuntimeError(
                "HiGHS reports an unbounded problem, but no cycle of arcs without "
                "upper bound improves the objective beyond the tolerance of the "
                f"costs: {message}"
            )
        if status != 0:
            raise RuntimeError(f"HiGHS did not solve the problem: {message}")
        flow = _flow(problem, np.asarray(found.x, dtype=np.float64))
        duals = np.ldexp(np.asarray(found.eqlin.marginals, dtype=np.float64), exponent)
        potentials = _potentials(program, cost, flow, duals)
        y = [x - lo for x, lo in zip(flow, problem.lower, strict=True)]
        return y, potentials
