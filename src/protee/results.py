# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The result model shared by every method of the package.

Every method of a problem returns the same result type, built on
:class:`ResultCore`: a :class:`Status`, the certificate the status calls
for, the :class:`Guarantee` of the method, a bound and its gap when one is
known, deterministic work counters, the name of the method, its
parameters, the version of protee (and of the external engine of a
method backed by one) and a fingerprint of the inputs.

- :class:`Status`: optimal, feasible, infeasible, unbounded, or a work
  limit reached;
- certificates: :class:`InfeasibleCut` (Gale, Hoffman),
  :class:`NegativeCycle`, :class:`SeparatingCut` (no path from the
  sources to a target), :class:`CrossedCuts` (two nodes, neither
  reaching the other) and :class:`HallSet` (rows of an assignment that
  the columns they admit cannot all take);
- :class:`Guarantee` and :class:`MethodInfo`: what a method of a registry
  promises, and how it is described.

The module is light: it imports neither NumPy nor SciPy.

Provisional API (until version 1.0).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from protee import __version__
from protee._fingerprint import freeze, inputs_fingerprint
from protee._frozen import FrozenMap

__all__ = [
    "Certificate",
    "CrossedCuts",
    "Guarantee",
    "GuaranteeKind",
    "HallSet",
    "InfeasibleCut",
    "InfeasibleSubset",
    "MethodInfo",
    "NegativeCycle",
    "ResultCore",
    "SeparatingCut",
    "Status",
]

type Number = int | float


class Status(StrEnum):
    """Outcome of a computation, shared by every problem.

    - ``optimal``: an optimum is proven, or a problem without objective is
      answered exactly;
    - ``feasible``: a feasible solution, whose optimality is not proven;
    - ``infeasible``: no solution exists (with a certificate);
    - ``unbounded``: the objective is unbounded (with a certificate);
    - ``limit``: a work limit was reached, measured by a counter, never by
      the clock.
    """

    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class NegativeCycle:
    """A directed cycle of negative total weight: the certificate of an
    unbounded problem.

    Attributes
    ----------
    arcs : tuple of int
        The arcs of the cycle, in order: the head of each arc is the tail
        of the next one, and the head of the last is the tail of the first.
    weight : int or float
        Total weight of the cycle (negative).
    """

    arcs: tuple[int, ...]
    weight: Number


@dataclass(frozen=True, slots=True)
class InfeasibleCut:
    """Certificate of infeasibility of a flow problem (Gale, Hoffman).

    For a node set ``X``, every feasible flow satisfies
    ``supply(X) = x(out) - x(in) <= upper(out) - lower(in)``, where ``out``
    and ``in`` are the arcs leaving and entering ``X``. This set violates
    the inequality, so no feasible flow exists.

    Attributes
    ----------
    nodes : frozenset of int
        The set ``X``.
    supply : int
        Net supply of ``X``.
    capacity : int
        ``upper(out) - lower(in)``: the most ``X`` can send out.
    out_arcs, in_arcs : tuple of int
        Arcs leaving and entering ``X``.
    """

    nodes: frozenset[int]
    supply: int
    capacity: int
    out_arcs: tuple[int, ...]
    in_arcs: tuple[int, ...]

    @property
    def excess(self) -> int:
        """``supply - capacity``, positive: the supply that cannot leave."""
        return self.supply - self.capacity


@dataclass(frozen=True, slots=True)
class SeparatingCut:
    """Certificate that no path leads from the sources to a target.

    ``nodes`` holds every node reached from the sources through admitted
    arcs, so no admitted arc leaves it, and ``target`` lies outside it.
    The arcs that leave ``nodes`` are all barred: excluded by the caller,
    or by the method (an arc of zero reliability, for instance). Every
    path from a source to ``target`` uses one of them.

    Attributes
    ----------
    nodes : frozenset of int
        The nodes reached from the sources, the sources included.
    sources : tuple of int
    target : int
        A node outside ``nodes``.
    arcs : tuple of int
        The arcs leaving ``nodes``, in increasing order: all barred.
    """

    nodes: frozenset[int]
    sources: tuple[int, ...]
    target: int
    arcs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CrossedCuts:
    """Two nodes, neither of which reaches the other: no route visits both.

    A route that visits two nodes goes from one to the other, in one order
    or the other: ``forward`` shows that its source does not reach its
    target, ``backward`` the same for the reverse pair. It certifies that
    waypoints cannot be visited in any order.

    Attributes
    ----------
    forward, backward : SeparatingCut
        Each from one node of the pair to the other.
    """

    forward: SeparatingCut
    backward: SeparatingCut


@dataclass(frozen=True, slots=True)
class InfeasibleSubset:
    """Requirements that cannot hold together: the certificate that
    requirements cannot be relaxed enough, or that their bounds conflict.

    Attributes
    ----------
    requirements : tuple of str
        In the order of the identifiers given; infeasible together on their
        own. From ``protee.constraints.relax_by_tiers``: the requirements
        that no tier allows to relax, as the feasibility test answered;
        empty when the tiers allow every requirement to be relaxed (the
        problem is then infeasible without any requirement). From
        ``protee.constraints.FlowSearch.solve``: the active requirements
        that bound an arc or bar it, on the arcs whose lower bound exceeds
        the upper one. Not always a minimal conflict:
        ``protee.constraints.minimal_conflict`` on these requirements finds
        one.
    """

    requirements: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HallSet:
    """Rows of an assignment problem that cannot all be assigned: the
    columns they admit hold fewer places than they are (Hall, 1935).

    Each row takes one column, among those it admits (at a finite cost),
    and column ``j`` takes at most ``capacity[j]`` rows. The rows of the
    set can only take the columns of ``columns``, which hold ``capacity``
    places in all, fewer than the rows: no assignment places every row.
    Conversely, by Hall's theorem (each column counted as many times as
    its capacity), when no such set exists, every row can be placed.

    Attributes
    ----------
    rows : tuple of int
        The rows of the set, in increasing order.
    columns : tuple of int
        Every column that one of the rows admits, in increasing order
        (a column of capacity 0 included).
    capacity : int
        The sum of the capacities of ``columns``.
    """

    rows: tuple[int, ...]
    columns: tuple[int, ...]
    capacity: int

    @property
    def excess(self) -> int:
        """``len(rows) - capacity``, positive: the rows left without a place."""
        return len(self.rows) - self.capacity


type Certificate = (
    InfeasibleCut
    | NegativeCycle
    | SeparatingCut
    | CrossedCuts
    | InfeasibleSubset
    | HallSet
)


class GuaranteeKind(StrEnum):
    """What a method promises about its result.

    - ``exact``: the result is optimal (or exhaustive) when the status is
      ``optimal``;
    - ``bounded``: a feasible result comes with a bound and its gap;
    - ``property``: the result has a stated property (irreducible,
      maximal…), without a computable bound;
    - ``none``: no promise beyond feasibility.
    """

    EXACT = "exact"
    BOUNDED = "bounded"
    PROPERTY = "property"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class Guarantee:
    """The guarantee of a method.

    Attributes
    ----------
    kind : GuaranteeKind
    statement : str
        What is guaranteed, in a few words (``"optimal flow and
        potentials"``, ``"irreducible"``, ``"factor 2"``).
    """

    kind: GuaranteeKind
    statement: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", GuaranteeKind(self.kind))
        if not self.statement.strip():
            raise ValueError("a guarantee states what it guarantees")


@dataclass(frozen=True, slots=True, kw_only=True)
class MethodInfo:
    """Description of a method of a registry.

    Attributes
    ----------
    name : str
        The name to pass as ``method``, or the name of the function.
    problem : str
        The problem the method solves (``"min_cost_flow"``…).
    summary : str
    guarantee : Guarantee
    complexity : str
        Worst-case bound, with ``n`` nodes, ``m`` arcs, ``U`` the largest
        capacity and ``C`` the largest absolute cost.
    reference : str
    warm_start : bool
        Whether a prepared problem reuses the previous solution after a
        change of costs.
    options : tuple of str
        Keyword options the method accepts.
    """

    name: str
    problem: str
    summary: str
    guarantee: Guarantee
    complexity: str
    reference: str
    warm_start: bool = False
    options: tuple[str, ...] = ()


_NEEDS_CERTIFICATE = frozenset({Status.INFEASIBLE, Status.UNBOUNDED})


@dataclass(frozen=True, slots=True, kw_only=True)
class ResultCore:
    """The fields every result of the package carries.

    Each result type inherits from it and adds its solution; its docstring
    names its counters. A result is a value: it compares by its fields (not
    by ``inputs``), hashes, pickles (it can leave a worker process) and
    copies.

    Attributes
    ----------
    status : Status
    method : str
        Name of the method that produced the result.
    guarantee : Guarantee
        The guarantee of the method, as its registry declares it.
    parameters : mapping of str to object
        The options of the method, frozen (lists become tuples, mappings
        immutable).
    counters : mapping of str to int
        Deterministic work counters, comparable between runs and machines.
        A method reports the same counters whatever the outcome: a counter
        of work the method did not do is zero.
    version : str
        Version of protee that produced the result.
    engine : str, optional
        The external engine of a method backed by one, its version, the
        operating system and the processor architecture of the process
        (``"scipy 1.18.1 (win32, amd64)"``); ``None`` for a method in pure
        Python. It does not name the build of the engine. Such a method
        gives the same result on the same inputs with the same installation
        of its engine. Its status, its optimal value and its certificates of
        infeasibility and unboundedness never depend on the engine; a
        solution among several optima, and its dual values, may. Not part
        of :attr:`inputs`.
    bound : int or float, optional
        A bound on the optimal value, when the method computes one.
    gap : int or float, optional
        The absolute gap between the value of the result and ``bound``.
    certificate : Certificate, optional
        Why there is no solution: required when the status is
        ``infeasible`` (a cut) or ``unbounded`` (a negative cycle).

    Raises
    ------
    ValueError
        If the status calls for a certificate and there is none, if a
        bounded method returns a feasible result without its bound and gap,
        or if the gap is negative.
    """

    status: Status
    method: str
    guarantee: Guarantee
    parameters: Mapping[str, object] = field(default_factory=dict)
    counters: Mapping[str, int] = field(default_factory=dict)
    version: str = __version__
    engine: str | None = None
    bound: Number | None = None
    gap: Number | None = None
    certificate: Certificate | None = None
    _sources: tuple[object, ...] = field(default=(), repr=False, compare=False)
    _inputs: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "status", Status(self.status))
        set_(self, "parameters", freeze(dict(self.parameters)))
        set_(self, "counters", FrozenMap(self.counters))
        set_(self, "_sources", tuple(self._sources))
        if self.status in _NEEDS_CERTIFICATE and self.certificate is None:
            raise ValueError(f"an {self.status} result needs a certificate")
        if (
            self.status is Status.FEASIBLE
            and self.guarantee.kind is GuaranteeKind.BOUNDED
            and (self.bound is None or self.gap is None)
        ):
            raise ValueError("a bounded method returns a bound and its gap")
        if self.gap is not None and self.gap < 0:
            raise ValueError(f"a gap is not negative, got {self.gap}")

    @property
    def inputs(self) -> str:
        """Fingerprint (SHA-256) of the inputs, the method and its parameters,
        and the type of the result.

        Computed at the first reading and kept, a pickled result included;
        the fingerprint of a graph is computed once per graph. The inputs
        it covers are those the docstring of each result type lists.

        The same call on the same inputs gives the same result, counters
        included; for a method backed by an external engine, with the same
        installation of it (:attr:`engine` names its version, the operating
        system and the processor architecture, and the fingerprint leaves
        it out). Two results with the same fingerprint and
        the same version answer the same question on the same inputs: the
        same status and, for an exact method, the same optimal value. Their
        solution and counters may still differ after a warm start of a
        prepared problem (``protee.flow.prepare``), or under another engine,
        when several optima exist. Conflicts and relaxations are apart:
        their feasibility test and cost function, callables, are not part
        of the fingerprint, so two calls with different tests share it, and
        their results may differ in anything the test decides.

        Raises
        ------
        TypeError
            If an input has no canonical form (a key of
            ``protee.routes.replacement_paths`` of an arbitrary type, for
            instance): the supported types are those of
            ``protee.constraints.fingerprint``, and the message names the
            type.
        """
        found = self._inputs
        if not found:
            found = inputs_fingerprint(
                type(self).__name__, self.method, self.parameters, self._sources
            )
            object.__setattr__(self, "_inputs", found)
        return found
