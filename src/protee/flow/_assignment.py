# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The assignment problem: each row to one column, under column capacities.

The methods are those of the problem ``"assignment"`` in the registry
(:mod:`protee.flow._registry`). ``jonker_volgenant`` calls SciPy through
:mod:`protee.flow._assignment_lsa`, imported in its branch only: this
module imports neither NumPy nor SciPy.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, cast

from protee._numbers import python_numbers
from protee.flow._methods import Prepared, prepare
from protee.flow._normal import check_float_bound
from protee.flow._problem import FlowProblem, _integers
from protee.flow._registry import ASSIGNMENT as METHODS
from protee.graph import Digraph
from protee.results import GuaranteeKind, HallSet, MethodInfo, ResultCore, Status

type Number = int | float
type AssignmentMethod = Literal["jonker_volgenant", "network_simplex", "greedy"]

#: Ints below it are floats exactly, and so are their sums below it.
_EXACT = 2**53

#: The counters of each method, reported by every result of the method:
#: at zero for the work it did not do.
_COUNTERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "jonker_volgenant": (
            "lsa_calls",
            "matrix_columns",
            "dual_passes",
            "hall_searches",
        ),
        "network_simplex": (
            "pivots",
            "degenerate_pivots",
            "bound_flips",
            "hall_searches",
        ),
        "greedy": ("greedy_choices", "repairs", "hall_searches"),
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Assignment(ResultCore):
    """Result of an assignment method: each row to one column.

    On top of the fields of :class:`~protee.results.ResultCore` (status,
    method, guarantee, parameters, counters, version, engine, bound, gap,
    certificate and the fingerprint of the inputs):

    Attributes
    ----------
    target : tuple of int or None
        The column of each row; ``None`` when infeasible.
    cost : int or float or None
        The cost of the assignment, summed exactly: ints for int costs, the
        correctly rounded sum (``math.fsum``) when a cost is a float;
        ``None`` when infeasible.
    row_duals, column_duals : tuple of int or float or None
        Optimal dual values ``u`` (one per row) and ``v`` (one per column)
        of the linear program ``min sum c[i][j] x[i][j]``, ``sum_j x[i][j]
        = 1`` for each row, ``sum_i x[i][j] <= capacity[j]`` for each
        column: ``u[i] + v[j] <= c[i][j]`` on every admitted pair, with
        equality on the assigned pairs; ``v[j] <= 0``, and ``v[j] == 0`` for
        a column that is not full; ``sum(u) + sum(capacity[j] * v[j]) ==
        cost``. They prove the assignment optimal. Ints for int costs; for
        float costs, within the tolerance of the flow methods. ``None``
        unless the status is ``optimal``: the exact methods only.

    Notes
    -----
    Statuses: ``optimal`` for the exact methods (``jonker_volgenant``,
    ``network_simplex``); ``feasible`` for ``greedy``, always, with
    ``bound`` (a lower bound on the optimal cost) and ``gap = cost -
    bound``: a zero gap proves the assignment optimal; ``infeasible`` for
    every method, with a :class:`~protee.results.HallSet` as
    ``certificate``: rows whose admitted columns hold fewer places than
    they are. The Hall set depends on the matrix and the capacities only,
    not on the method.

    ``counters``, the same names whatever the outcome (zero for the work a
    method did not do): ``hall_searches`` for every method, the augmenting
    paths searched in pure Python, for a Hall set (or, for ``greedy``, for
    its repairs); for ``jonker_volgenant``, ``lsa_calls`` (calls to SciPy:
    0 or 1), ``matrix_columns`` (the columns of the matrix given to SciPy,
    each column repeated by its capacity) and ``dual_passes`` (the passes
    of Bellman-Ford that recover the dual values), which count protee's
    work around SciPy; for ``network_simplex``, ``pivots``,
    ``degenerate_pivots`` and ``bound_flips`` (see
    :class:`~protee.flow.FlowResult`); for ``greedy``, ``greedy_choices``
    (rows placed by the rule) and ``repairs`` (rows placed by an augmenting
    path).

    ``inputs`` covers the cost matrix (as rows of Python numbers: a NumPy
    array and the lists of the same values share it) and the capacities;
    ``engine`` (SciPy, its version, the operating system and the processor
    architecture, for ``jonker_volgenant``) is outside it.
    """

    target: tuple[int, ...] | None = None
    cost: Number | None = None
    row_duals: tuple[Number, ...] | None = None
    column_duals: tuple[Number, ...] | None = None


@dataclass(frozen=True, slots=True)
class _Matrix:
    """A checked cost matrix and its capacities.

    ``rows`` hold Python numbers, ``math.inf`` for a forbidden pair;
    ``admitted[i]`` lists the columns of finite cost of row ``i``, in
    increasing order; ``floats`` tells whether a finite cost is a float.
    """

    rows: tuple[tuple[Number, ...], ...]
    width: int
    capacity: tuple[int, ...]
    admitted: tuple[tuple[int, ...], ...]
    floats: bool

    def total(self, values: Sequence[Number]) -> Number:
        """``values`` summed exactly: an int sum for int costs, the
        correctly rounded sum when a cost is a float."""
        return math.fsum(values) if self.floats else sum(values)


def _rows(cost: object) -> tuple[list[tuple[Number, ...]], int | None]:
    """The rows of ``cost`` as tuples of Python numbers, and the number of
    columns of a NumPy array (``None`` for a sequence)."""
    np = sys.modules.get("numpy")
    width: int | None = None
    if np is not None and isinstance(cost, np.ndarray):
        if cost.ndim != 2:
            raise ValueError(
                "cost: expected a matrix of two dimensions, got an array of "
                f"shape {cost.shape}"
            )
        width = int(cost.shape[1])
    try:
        rows: list[Any] = list(python_numbers(cast("Sequence[Any]", cost)))
    except TypeError:
        raise TypeError(
            "cost must be a matrix: a sequence of rows, or a NumPy array of two "
            f"dimensions, got {cost!r}"
        ) from None
    out: list[tuple[Number, ...]] = []
    for i, row in enumerate(rows):
        try:
            out.append(tuple(python_numbers(row)))
        except TypeError:
            raise TypeError(f"cost[{i}] must be a row of costs, got {row!r}") from None
    return out, width


def _check_costs(rows: Sequence[tuple[Number, ...]], width: int) -> bool:
    """Check every cost; whether a finite cost is a float."""
    floats = False
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"row {i} has {len(row)} costs, row 0 has {width}")
        for j, x in enumerate(row):
            if isinstance(x, bool) or not isinstance(x, int | float):
                raise TypeError(
                    f"cost[{i}][{j}] must be a number or math.inf, got {x!r}"
                )
            if isinstance(x, float) and x != math.inf:
                if not math.isfinite(x):
                    raise ValueError(
                        f"cost[{i}][{j}] is {x}: a cost is finite, or math.inf "
                        "for a forbidden pair"
                    )
                floats = True
    if floats:
        total = 0.0
        for i, row in enumerate(rows):
            for j, x in enumerate(row):
                if x == math.inf:
                    continue
                try:
                    total += abs(float(x))
                except OverflowError:
                    raise ValueError(
                        f"cost[{i}][{j}] is an int beyond the float range, "
                        "among float costs"
                    ) from None
        if not math.isfinite(total):
            raise ValueError(
                "the absolute costs sum beyond the float range: the cost of an "
                "assignment could overflow"
            )
    return floats


def _matrix(cost: object, capacity: Sequence[int] | None) -> _Matrix:
    """The checked matrix of ``cost`` and ``capacity`` (one place per
    column by default)."""
    rows, width = _rows(cost)
    if rows:
        width = len(rows[0])
    elif width is None:
        width = 0 if capacity is None else len(capacity)
    floats = _check_costs(rows, width)
    if capacity is None:
        places: tuple[int, ...] = (1,) * width
    else:
        places = _integers("capacity", python_numbers(capacity), width)
        for j, k in enumerate(places):
            if k < 0:
                raise ValueError(f"capacity[{j}] is negative: {k}")
    admitted = tuple(
        tuple(j for j, x in enumerate(row) if x != math.inf) for row in rows
    )
    return _Matrix(tuple(rows), width, places, admitted, floats)


def _same_pattern(prepared: _Matrix, cost: object) -> _Matrix:
    """The checked matrix of ``cost``, with the capacities of ``prepared``,
    whose shape and forbidden pairs it must share."""
    rows, width = _rows(cost)
    r, c = len(prepared.rows), prepared.width
    found = len(rows[0]) if rows else (c if width is None else width)
    if (len(rows), found) != (r, c):
        raise ValueError(
            f"cost: a matrix of {r} rows and {c} columns was prepared, got "
            f"{len(rows)} rows and {found} columns"
        )
    floats = _check_costs(rows, c)
    for i, (row, old) in enumerate(zip(rows, prepared.rows, strict=True)):
        for j, (x, y) in enumerate(zip(row, old, strict=True)):
            if (x == math.inf) != (y == math.inf):
                raise ValueError(
                    f"cost[{i}][{j}]: the forbidden pairs differ from those prepared"
                )
    return _Matrix(tuple(rows), c, prepared.capacity, prepared.admitted, floats)


def _network_simplex_bound(matrix: _Matrix) -> None:
    """Refuse, as ``network_simplex`` refuses them, float costs too large
    for its flow network: ``r + c + 1`` nodes, an arc per admitted pair and
    one per column (:class:`_Network`), checked by
    :func:`~protee.flow._normal.check_float_bound`."""
    r, c = len(matrix.rows), matrix.width
    pairs = sum(len(admitted) for admitted in matrix.admitted)
    finite = [x for row in matrix.rows for x in row if x != math.inf]
    check_float_bound(finite, r + c + 1, pairs + c)


def jonker_volgenant_refusal(matrix: _Matrix) -> str | None:
    """Why ``jonker_volgenant`` refuses the costs of ``matrix``, or ``None``
    when they are in its domain.

    SciPy computes in 64-bit floats, on ``r`` rows and ``c'`` columns, each
    column repeated ``min(capacity, r)`` times. The domain: int costs with
    ``2 (r + c') max|c| < 2**53``, so that every sum is exact; or costs
    that hold a float, read as floats, every int among them at most
    ``2**53`` in absolute value, which a float holds. Refused: larger ints,
    which ``network_simplex`` reads as given, exactly.

    Raises
    ------
    ValueError
        For float costs such that ``2 (r + c') max|c|`` is beyond the float
        range, where a float sum could overflow; and, before an int beyond
        ``2**53`` among floats is refused with a pointer to
        ``network_simplex``, for float costs too large for that method, with
        its own message.
    """
    r = len(matrix.rows)
    columns = sum(min(k, r) for k in matrix.capacity)
    largest = max(
        (abs(x) for row in matrix.rows for x in row if x != math.inf), default=0
    )
    if matrix.floats:
        if not math.isfinite(2 * (r + columns) * float(largest)):
            raise ValueError(
                "jonker_volgenant computes in floats: 2 (r + c') times the "
                f"largest absolute cost, {largest!r}, is beyond the float range "
                f"(r = {r} rows, c' = {columns} columns after repetition), and a "
                "float sum could overflow"
            )
        for i, row in enumerate(matrix.rows):
            for j, x in enumerate(row):
                if isinstance(x, int) and abs(x) > _EXACT:
                    # Never a pointer to network_simplex when it refuses
                    # the same costs: its ValueError instead.
                    _network_simplex_bound(matrix)
                    return (
                        "jonker_volgenant reads costs that hold a float as floats, "
                        f"and the int cost[{i}][{j}], {x}, is beyond 2**53 in "
                        "absolute value, where floats do not hold every int; use "
                        "network_simplex, which reads the costs as given"
                    )
        return None
    if 2 * (r + columns) * largest >= _EXACT:
        return (
            "jonker_volgenant computes in floats: 2 (r + c') times the largest "
            f"absolute cost, {largest}, is at least 2**53 (r = {r} rows, c' = "
            f"{columns} columns after repetition); use network_simplex, exact on "
            "ints of any size"
        )
    return None


class _Outcome(NamedTuple):
    """What a method found, before the result is built."""

    target: list[int] | None
    row_duals: list[Number] | None
    column_duals: list[Number] | None
    certificate: HallSet | None
    counters: dict[str, int]


class _Placement:
    """A partial assignment, completed row by row by augmenting paths.

    The search for a path is breadth first: from the row to place, the
    columns it admits in increasing order; a column with a place left ends
    the path; a full column leads to the rows it holds, in increasing
    order. When no path exists, the rows and the columns reached form a
    Hall set: every column reached is full of rows reached, so the rows
    reached outnumber the places of their admitted columns by one.
    """

    def __init__(self, matrix: _Matrix) -> None:
        self.matrix = matrix
        self.target = [-1] * len(matrix.rows)
        self.load = [0] * matrix.width
        self.members: list[set[int]] = [set() for _ in range(matrix.width)]
        self.searches = 0

    def place(self, i: int, j: int) -> None:
        """Put row ``i`` in column ``j``, moving it out of its column."""
        old = self.target[i]
        if old != -1:
            self.load[old] -= 1
            self.members[old].discard(i)
        self.target[i] = j
        self.load[j] += 1
        self.members[j].add(i)

    def augment(self, i: int) -> HallSet | None:
        """Place row ``i``, not yet placed, by an augmenting path; or return
        the Hall set that proves no path exists."""
        self.searches += 1
        admitted, capacity = self.matrix.admitted, self.matrix.capacity
        via: dict[int, int] = {}  # column -> the row that reached it
        reached = {i}
        queue = deque((i,))
        while queue:
            row = queue.popleft()
            for j in admitted[row]:
                if j in via:
                    continue
                via[j] = row
                if self.load[j] < capacity[j]:
                    self._shift(via, j)
                    return None
                # A row holds one column, visited once: its rows are new.
                members = sorted(self.members[j])
                reached.update(members)
                queue.extend(members)
        columns = tuple(sorted(via))
        return HallSet(
            rows=tuple(sorted(reached)),
            columns=columns,
            capacity=sum(capacity[j] for j in columns),
        )

    def _shift(self, via: dict[int, int], j: int) -> None:
        """Move the rows of the path that ends at column ``j`` one column
        along it."""
        while True:
            row = via[j]
            old = self.target[row]
            self.place(row, j)
            if old == -1:
                return
            j = old


def _hall_set(matrix: _Matrix, counters: dict[str, int]) -> _Outcome:
    """The Hall set of an infeasible problem, found in pure Python: rows
    placed by augmenting paths in increasing order, from an empty
    assignment; the first row that no path places gives it.

    Raises
    ------
    RuntimeError
        If every row is placed: the method found an infeasible problem
        that is not (never expected).
    """
    placement = _Placement(matrix)
    try:
        for i in range(len(matrix.rows)):
            found = placement.augment(i)
            if found is not None:
                return _Outcome(None, None, None, found, counters)
    finally:
        counters["hall_searches"] = placement.searches
    raise RuntimeError(
        "the method found the assignment infeasible, but every row can be placed"
    )


def _zero_counters(method: str) -> dict[str, int]:
    return dict.fromkeys(_COUNTERS[method], 0)


def _duals_from_potentials(
    pi: Sequence[Number], r: int, c: int
) -> tuple[list[Number], list[Number]]:
    """``u[i] = pi[i] - pi[t]`` and ``v[j] = min(0, pi[t] - pi[r + j])``,
    from potentials of the rows, the columns and the sink ``t = r + c``
    that prove the assignment optimal."""
    t = pi[r + c]
    return [pi[i] - t for i in range(r)], [min(0, t - pi[r + j]) for j in range(c)]


class _Network:
    """The flow network of an assignment: the rows (supply 1), the columns,
    and a sink (supply ``-r``); an arc without bound from a row to each
    column it admits, of the cost of the pair, in the order of the rows;
    then an arc from column ``j`` to the sink, of capacity ``capacity[j]``
    and cost 0."""

    def __init__(self, matrix: _Matrix) -> None:
        r, c = len(matrix.rows), matrix.width
        self.pairs = [(i, j) for i in range(r) for j in matrix.admitted[i]]
        sink = r + c
        arcs = [(i, r + j) for i, j in self.pairs] + [(r + j, sink) for j in range(c)]
        self.problem = FlowProblem(
            Digraph.from_arcs(r + c + 1, arcs),
            upper=[None] * len(self.pairs) + list(matrix.capacity),
            cost=self.costs(matrix),
            supply=[1] * r + [0] * c + [-r],
        )

    def costs(self, matrix: _Matrix) -> list[Number]:
        """The arc costs for the costs of ``matrix``."""
        return [matrix.rows[i][j] for i, j in self.pairs] + [0] * matrix.width


def _network_simplex(prepared: PreparedAssignment, matrix: _Matrix) -> _Outcome:
    assert prepared._network is not None
    assert prepared._flow is not None
    network, flow = prepared._network, prepared._flow
    found = flow.solve(network.costs(matrix))
    counters = {**_zero_counters("network_simplex"), **found.counters}
    if found.status is not Status.OPTIMAL:
        return _hall_set(matrix, counters)
    assert found.flow is not None
    assert found.potentials is not None
    r, pairs = len(matrix.rows), network.pairs
    target = [-1] * r
    for (i, j), x in zip(pairs, found.flow[: len(pairs)], strict=True):
        if x:
            target[i] = j
    u, v = _duals_from_potentials(found.potentials, r, matrix.width)
    return _Outcome(target, u, v, None, counters)


def _jonker_volgenant(_: PreparedAssignment, matrix: _Matrix) -> _Outcome:
    from protee._csgraph import CsgraphDomainError
    from protee.flow import _assignment_lsa as lsa

    refusal = jonker_volgenant_refusal(matrix)
    if refusal is not None:
        raise CsgraphDomainError(refusal)
    counters = _zero_counters("jonker_volgenant")
    owner = lsa.repeated_columns(matrix.capacity, len(matrix.rows))
    counters["matrix_columns"] = len(owner)
    if len(owner) < len(matrix.rows):
        # Fewer places than rows: SciPy would assign some rows only, silently.
        return _hall_set(matrix, counters)
    counters["lsa_calls"] = 1
    target = lsa.assign(matrix.rows, owner, matrix.capacity)
    if target is None:
        return _hall_set(matrix, counters)
    duals = lsa.dual_values(matrix.rows, matrix.capacity, target, matrix.floats)
    counters["dual_passes"] = duals.passes
    return _Outcome(target, duals.rows, duals.columns, None, counters)


def _greedy(_: PreparedAssignment, matrix: _Matrix) -> _Outcome:
    counters = _zero_counters("greedy")
    placement = _Placement(matrix)
    capacity, load = matrix.capacity, placement.load
    for i, row in enumerate(matrix.rows):
        best = -1
        for j in matrix.admitted[i]:
            if load[j] < capacity[j] and (best == -1 or row[j] < row[best]):
                best = j
        if best != -1:
            placement.place(i, best)
            counters["greedy_choices"] += 1
            continue
        found = placement.augment(i)
        counters["hall_searches"] = placement.searches
        if found is not None:
            return _Outcome(None, None, None, found, counters)
        counters["repairs"] += 1
    return _Outcome(placement.target, None, None, None, counters)


def greedy_bound(matrix: _Matrix) -> Number:
    """A lower bound on the cost of every complete assignment of a feasible
    problem: the sum of the least cost of each row over the admitted
    columns with a place; and, when the rows fill every place, the larger
    of it and the sum, over each column ``j``, of its ``capacity[j]``
    least costs (each column then takes exactly ``capacity[j]`` rows).
    Summed exactly (see :meth:`_Matrix.total`)."""
    rows, capacity = matrix.rows, matrix.capacity
    by_row = matrix.total(
        [
            min(row[j] for j in matrix.admitted[i] if capacity[j])
            for i, row in enumerate(rows)
        ]
    )
    if len(rows) != sum(capacity):
        return by_row
    least: list[Number] = []
    for j, k in enumerate(capacity):
        column = sorted(row[j] for row in rows if row[j] != math.inf)
        least.extend(column[:k])
    return max(by_row, matrix.total(least))


_SOLVERS: Mapping[str, Callable[[PreparedAssignment, _Matrix], _Outcome]] = (
    MappingProxyType(
        {
            "jonker_volgenant": _jonker_volgenant,
            "network_simplex": _network_simplex,
            "greedy": _greedy,
        }
    )
)


class PreparedAssignment:
    """An assignment problem prepared for one method, to be solved for many
    cost matrices.

    The shape of the matrix, its forbidden pairs and the capacities are
    fixed; :meth:`solve` takes new costs. ``network_simplex`` resumes from
    the previous solution (warm start); the other methods start again.

    A warm start does not change the status nor the optimal cost, but when
    several optima exist, the assignment, the dual values and the counters
    may depend on the costs solved before, which the fingerprint of the
    result (``inputs``) does not cover.

    Attributes
    ----------
    method : MethodInfo
    """

    def __init__(self, matrix: _Matrix, method: MethodInfo) -> None:
        self.method = method
        self._matrix = matrix
        self._network: _Network | None = None
        self._flow: Prepared | None = None
        if method.name == "network_simplex" and matrix.rows:
            self._network = _Network(matrix)
            self._flow = prepare(self._network.problem, method="network_simplex")

    @property
    def shape(self) -> tuple[int, int]:
        """The number of rows and of columns."""
        return len(self._matrix.rows), self._matrix.width

    @property
    def capacity(self) -> tuple[int, ...]:
        """The capacity of each column."""
        return self._matrix.capacity

    def solve(self, cost: Sequence[Sequence[Number]] | None = None) -> Assignment:
        """Solve for ``cost``, the prepared costs by default.

        Parameters
        ----------
        cost : sequence of sequences of int or float, optional
            A matrix of the prepared shape, ``math.inf`` on the prepared
            forbidden pairs and on them only (a NumPy array of two
            dimensions is accepted).

        Returns
        -------
        Assignment
            ``counters`` count the work of this call only.

        Raises
        ------
        ValueError
            If the shape or the forbidden pairs differ from those prepared,
            or the costs are refused (see :func:`assignment`).
        TypeError
            If a cost is not a number.
        """
        matrix = self._matrix if cost is None else _same_pattern(self._matrix, cost)
        info = self.method
        if matrix.rows:
            outcome = _SOLVERS[info.name](self, matrix)
        elif info.guarantee.kind is GuaranteeKind.EXACT:
            # No row: the empty assignment, proven optimal by zero duals.
            outcome = _Outcome([], [], [0] * matrix.width, None, {})
        else:
            outcome = _Outcome([], None, None, None, {})
        if not outcome.counters:
            outcome.counters.update(_zero_counters(info.name))
        return self._result(matrix, outcome)

    def _result(self, matrix: _Matrix, outcome: _Outcome) -> Assignment:
        info = self.method
        engine = None
        if info.name == "jonker_volgenant":
            from protee import _csgraph

            engine = _csgraph.ENGINE
        target = outcome.target
        if target is None:
            return Assignment(
                status=Status.INFEASIBLE,
                method=info.name,
                guarantee=info.guarantee,
                counters=outcome.counters,
                engine=engine,
                certificate=outcome.certificate,
                _sources=(matrix.rows, matrix.capacity),
            )
        cost = matrix.total([matrix.rows[i][j] for i, j in enumerate(target)])
        bound = gap = None
        status = Status.OPTIMAL
        if info.guarantee.kind is not GuaranteeKind.EXACT:
            status = Status.FEASIBLE
            bound = greedy_bound(matrix) if matrix.rows else 0
            gap = cost - bound
        return Assignment(
            status=status,
            method=info.name,
            guarantee=info.guarantee,
            counters=outcome.counters,
            engine=engine,
            bound=bound,
            gap=gap,
            target=tuple(target),
            cost=cost,
            row_duals=None if outcome.row_duals is None else tuple(outcome.row_duals),
            column_duals=(
                None if outcome.column_duals is None else tuple(outcome.column_duals)
            ),
            _sources=(matrix.rows, matrix.capacity),
        )


def _method(method: str) -> MethodInfo:
    if method not in METHODS:
        raise ValueError(
            f"unknown assignment method {method!r}; choose among {list(METHODS)}"
        )
    return METHODS[method]


def prepare_assignment(
    cost: Sequence[Sequence[Number]],
    *,
    capacity: Sequence[int] | None = None,
    method: AssignmentMethod,
) -> PreparedAssignment:
    """Prepare an assignment problem for a named method, to be solved for
    many cost matrices of the same shape and forbidden pairs.

    Parameters
    ----------
    cost, capacity
        As :func:`assignment`.
    method : {"jonker_volgenant", "network_simplex", "greedy"}
        As :func:`assignment`; ``network_simplex`` resumes from the
        previous solution for new costs (warm start).

    Returns
    -------
    PreparedAssignment

    Raises
    ------
    ValueError, TypeError
        As :func:`assignment`, for the matrix and the capacities.
    """
    info = _method(method)
    return PreparedAssignment(_matrix(cost, capacity), info)


def assignment(
    cost: Sequence[Sequence[Number]],
    *,
    capacity: Sequence[int] | None = None,
    method: AssignmentMethod,
) -> Assignment:
    """Assign each row to one column, at least total cost, with a named
    method.

    Each row (a subject) takes exactly one column (a target), among the
    columns of finite cost; column ``j`` takes at most ``capacity[j]``
    rows. To cover each column instead, transpose the matrix. To maximize,
    negate the costs, leaving ``math.inf`` on the forbidden pairs.

    Parameters
    ----------
    cost : sequence of sequences of int or float
        A rectangular matrix, one row per subject and one column per
        target: ints, finite floats, or ``math.inf`` for a forbidden pair.
        A NumPy array of two dimensions is accepted, read as the Python
        numbers of the same values, as are NumPy numbers in the rows.
    capacity : sequence of int, optional
        The places of each column: 1 by default, 0 for a closed column.
    method : {"jonker_volgenant", "network_simplex", "greedy"}
        There is no default: the choice of the method stays the caller's
        (see ``protee.flow.methods("assignment")``).

        - ``jonker_volgenant``: SciPy's ``linear_sum_assignment``, on the
          matrix whose columns are repeated by their capacity; protee
          checks its answer and recovers the dual values. Exact on int
          costs with ``2 (r + c') max|c| < 2**53``, for ``r`` rows and
          ``c'`` columns after repetition, and on costs that hold a float,
          read as floats, every int among them at most ``2**53`` in
          absolute value.
        - ``network_simplex``: protee's minimum cost flow, exact on ints of
          any size.
        - ``greedy``: a named heuristic. The rows, in the order given, each
          take the cheapest admitted column with a place left (the
          smallest index among equal costs). A row left without one is
          placed by an augmenting path that moves rows already placed to
          other admitted columns, regardless of costs (``repairs`` counts
          them): the assignment is complete whenever one exists. This rule
          follows the order of the rows; the greedy heuristics that Avis
          surveys (1983) match the cheapest remaining pair of the whole
          matrix first.

    Returns
    -------
    Assignment
        ``optimal`` with the dual values for the exact methods; ``feasible``
        with a lower bound and its gap for ``greedy``; ``infeasible`` with a
        :class:`~protee.results.HallSet` for every method.

    Raises
    ------
    ValueError
        If the method is unknown; if the rows have different lengths, or a
        NumPy array has not two dimensions; if a cost is NaN or
        ``-math.inf``; if there is not one capacity per column, or a
        capacity is negative; if, with a float among the costs, an int cost
        is beyond the float range or the absolute costs sum beyond it. For
        ``jonker_volgenant``, ints outside its domain (an int beyond
        ``2**53`` among floats included), with a message that points to
        ``network_simplex``, and float costs too large for its float sums;
        for
        ``network_simplex``, float costs too large for the flow
        computations (see :func:`~protee.flow.prepare`).
    TypeError
        If a cost is not a number (a boolean included) nor ``math.inf``, a
        row is not a sequence, or a capacity is not an int.
    RuntimeError
        For ``jonker_volgenant``, if SciPy's answer is not an optimal
        assignment (a row assigned twice or not at all, a forbidden pair,
        a column beyond its capacity, a residual cycle of negative cost),
        or finds infeasible a problem that is not: never expected, never a
        wrong result.

    Notes
    -----
    **Lower bound of** ``greedy``, always valid: the sum of the least cost
    of each row over the admitted columns with a place; when the rows fill
    every place (``r == sum(capacity)``), the larger of it and the sum of
    the ``capacity[j]`` least costs of each column ``j``. With places left
    over, a column may stay empty, and the column minima bound nothing.
    The sums are exact, so ``gap = cost - bound`` is never negative.

    **Determinism.** ``jonker_volgenant`` gives the same result on the
    same inputs with the same installation of SciPy; ``engine`` names its
    version, the operating system and the processor architecture, outside
    ``inputs``. When several optima exist, its assignment, and the dual
    values protee derives from it, may change with SciPy; its
    status, its cost and its Hall set do not. The other methods are in
    pure Python.

    Examples
    --------
    >>> inf = float("inf")
    >>> found = assignment([[4, 1, inf], [2, 0, 5]], method="network_simplex")
    >>> found.status, found.target, found.cost
    (<Status.OPTIMAL: 'optimal'>, (1, 0), 3)
    """
    return prepare_assignment(cost, capacity=capacity, method=method).solve()
