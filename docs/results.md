# The common result model

Every method of protee returns a result built on
`protee.results.ResultCore`. Whatever the problem, a result says what was
found, how far it can be trusted, and how to replay it. This page states
the conventions; the docstrings give the fields of each result type.

## Fields shared by every result

| Field | Meaning |
|---|---|
| `status` | `optimal`, `feasible`, `infeasible`, `unbounded` or `limit` (below) |
| `method` | the name of the method, as its registry lists it |
| `guarantee` | what the method promises (below), copied from its registry |
| `parameters` | the options of the method, frozen; the defaults are included |
| `counters` | deterministic work counters: the same on every run and every machine |
| `version` | the version of protee that produced the result |
| `engine` | the external engine of a method backed by one, its version, the operating system and the processor architecture of the process (`"scipy 1.18.1 (win32, amd64)"`); `None` for a method in pure Python |
| `bound`, `gap` | a bound on the optimal value and the absolute gap to it, when the method computes one |
| `certificate` | why there is no solution, when the status is `infeasible` or `unbounded` |
| `inputs` | SHA-256 fingerprint of the inputs, the method and its parameters, and the type of the result |

## Statuses and the certificates they call for

| Status | Meaning | Certificate |
|---|---|---|
| `optimal` | an optimum is proven, or a problem without objective is answered exactly | dual values when the problem has some (potentials, distances); otherwise the exactness of the method |
| `feasible` | a feasible solution whose optimality is not proven | a bound and its gap when the method is `bounded`; otherwise the property the method guarantees |
| `infeasible` | no solution exists | required: for a flow, a violated cut (`InfeasibleCut`); for a path, the nodes reached from the sources and the arcs leaving them, all barred (`SeparatingCut`), or two such cuts when no order visits two waypoints (`CrossedCuts`); for requirements that no declared tier can relax enough, the subset tested infeasible together, and for a flow search whose active requirements give an arc a lower bound above its upper bound, the requirements that bound or bar such arcs (`InfeasibleSubset`); for an assignment, rows whose admitted columns hold fewer places than they are (`HallSet`) |
| `unbounded` | the objective is unbounded | required: an improving cycle (`NegativeCycle`); the shortest distances of the nodes it reaches are `-inf` |
| `limit` | a work limit was reached, measured by a counter, never by the clock | the best solution found, if any, with its bound when it is known |

A result that breaks these rules cannot be built: `ResultCore` refuses an
`infeasible` or `unbounded` result without a certificate, and a `feasible`
result of a `bounded` method without its bound and gap.

## Guarantees

Each method of a registry (`methods()` of a module) declares its
guarantee: a kind and a short statement.

| Kind | Promise |
|---|---|
| `exact` | an `optimal` result is optimal, or exhaustive |
| `bounded` | a `feasible` result comes with a bound and its gap |
| `property` | the result has the stated property (for instance, an irreducible conflict), without a computable bound |
| `none` | nothing beyond feasibility |

`gap` is absolute: the distance between the value of the result and
`bound`. A relative gap, where a result type offers one, is
`gap / max(1, |value|)`; solvers do not all use the same denominator, and
this one stays defined when the value is zero.

## Fingerprint of the inputs

`inputs` is computed at its first reading and kept, a pickled result
included. The structure of a graph is hashed once per graph, and kept in
it; the metric (bounds, costs, weights) is hashed with the method, its
parameters and the type of the result, since a method name may serve
several problems. The docstring of each result type lists the inputs its
fingerprint covers. `protee.constraints.provenance` records the full
provenance of a result built from requirements.

What a fingerprint tells:

- **Determinism.** The same call on the same inputs gives the same
  result, counters included, on every machine; for a method backed by an
  external engine (below), with the same installation of the engine.
- **Same fingerprint, same question.** Two results with the same `inputs`
  and the same `version` answer the same question on the same inputs: they
  have the same status and, for an exact method, the same optimal value.
- **Not always the same answer.** Their solution and counters may still
  differ after a warm start: a problem prepared once
  (`protee.flow.prepare`) and solved again starts from its previous
  solution and, when several optima exist, may return another one, with
  other counters, and so may a method backed by an external engine
  under another engine (below). Likewise, `basis_optimality` reads the
  basis that the
  last solve of a prepared problem kept: with several optimal bases, the
  same call may find that a cost vector keeps one and breaks another
  ([below](#one-basis-many-cost-vectors)).
- **Callables are left out.** The feasibility test and the cost function
  of conflicts and relaxations (`minimal_conflict`, `minimal_relaxation`,
  `relax_by_tiers`) are not part of the fingerprint: two calls with
  different tests share it, and their results may differ in anything the
  test decides. Likewise, a route search fingerprints the weights and the
  excluded arcs its active requirements give, not the requirements.
- **The decimal context is left out.** Arithmetic on `decimal.Decimal`
  weights follows the decimal context of the caller's thread (precision,
  rounding), which the fingerprint does not cover: the same inputs under
  two contexts share a fingerprint, and their distances may differ. Such
  a result replays only under the same context.

A method backed by an external engine (`dijkstra_csgraph`, `dinic_csgraph`,
the minimum cost flow methods `successive_shortest_paths_csgraph` and
`highs`, and the assignment method `jonker_volgenant`, which call SciPy)
gives the same result on the same inputs with the same installation of
that engine. Its result records the engine, its version, the operating
system and the processor architecture of the process in `engine`,
outside `inputs`, not how the engine was built: two results that differ
only by their engine share their fingerprint, and do not compare
equal. Their status, their optimal value and their certificates of
infeasibility and unboundedness never depend on the engine; a solution
among several optima, and its dual values, may. For `dijkstra_csgraph`,
protee checks SciPy's distances and rebuilds a canonical shortest path
tree from them, which are unique: every field but `engine` is the same
whatever the engine. For `dinic_csgraph`, the value and the source side
of the minimum cut (the smallest one, the same for every maximum flow) do
not depend on SciPy; the flow of each pair of nodes may, protee sharing
it among parallel arcs by increasing index. For
`successive_shortest_paths_csgraph`, each path augmented is that of the
canonical tree of SciPy's distances, to the target of least distance, then
of least index: as for `dijkstra_csgraph`, every field but `engine` is the
same whatever the engine; when several optima exist, the flow may differ
from that of the pure-Python `successive_shortest_paths`, never the
optimal value. For `highs`, the flow and the potentials are those of the
basis where HiGHS stops: when several optima exist, they may change with
the version of SciPy, its build, the operating system or the processor
architecture; the optimal value does not,
nor do the improving cycle and the violated cut, which protee finds
itself. For `jonker_volgenant`, the assignment, and the dual values protee
derives from it, may change with the engine when several optima exist;
its cost and its Hall set do not. `protee.constraints.provenance`
records the engine, and `Provenance.differences` reports a change of it.

A minimum cost flow method backed by SciPy (`successive_shortest_paths_csgraph`,
`highs`) is supported by SciPy's maximum flow: the cut of an infeasible problem, and the count of disjoint paths,
come from `dinic_csgraph`, or from `dinic` when the bounds or the supplies
are beyond the domain of `dinic_csgraph` (`Feasibility.method` names the
one that ran). `disjoint_paths` and the diagnostics that run such a method
(`flow_ranges`, `unattainable_bounds`) record its engine.

[Scale](scale.md) sets these methods beside those in pure Python: the
domain of each and why it refuses what lies beyond, when to choose it,
and dated measurements on a generated graph of 577,019 arcs.

The fingerprint reads `None`, booleans, strings, numbers (`int`, `float`,
`fractions.Fraction`, `decimal.Decimal`, each exactly, a decimal by its
sign, digits and exponent, whatever the decimal context), enumerations,
mappings, lists and tuples, sets, dataclasses, graphs and NumPy arrays. A
NumPy boolean, integer or float (`float32` included) counts as the Python
number of the same value, alone or in a list: NumPy weights fingerprint
like the list of the same numbers. A NumPy `datetime64` or `timedelta64`
counts by its dtype, unit included, and its number of units, never as a
number. A NumPy array of one dimension counts as the list of its values,
whatever its dtype or byte order (an `int8` and an `int64` array of the
same values are the same input), and is hashed from its bytes; an array of
more dimensions counts by its shape and its values in C order. An input of
another type (a `range` or another sequence, a `bytes` key of
`replacement_paths`, an instance of an ordinary class, a
`numpy.longdouble`, an array of complex numbers) does not prevent the
computation, but reading `inputs` then raises a `TypeError` that names the
type.

A result is a value: it compares by its fields (not by `inputs`), hashes,
pickles (it can be returned by a worker process) and copies; its
`parameters` and `counters` are immutable mappings.

## Counters

Counters count the work of a method in its own units. They are integers,
identical on every run: comparisons between methods use them rather than
timings. A method reports the same counters whatever the outcome: a
counter of work the method did not do is zero (a minimum cost flow found
unbounded before the method runs, or infeasible by the feasibility check
that comes first).

| Methods | Counters |
|---|---|
| minimum cost flow | `pivots`, `degenerate_pivots`, `bound_flips` (network simplex); `cycles_canceled`, `bellman_ford_runs` (cycle canceling); `augmentations`, `dijkstra_runs` (successive shortest paths) |
| minimum cost flow by `successive_shortest_paths_csgraph` | `augmentations`, `csgraph_calls` (two calls to SciPy per augmentation, the distances and the depths of the tree, one more when no target is reached; protee's work around SciPy, not comparable with `dijkstra_runs`) |
| minimum cost flow by `highs` | `lp_solves`, `lp_rows`, `lp_columns`, `lp_nonzeros` (the linear program protee gives HiGHS, and its size; not comparable with the others) |
| maximum flow, feasibility | `augmentations`, `phases` (`dinic`, `edmonds_karp`) |
| maximum flow, feasibility by `dinic_csgraph` | `csgraph_calls`, `node_pairs`, `reached_nodes` (protee's work around SciPy; not comparable with `dinic`) |
| disjoint paths | the counters of the flow method, and those of the maximum flow that counts the paths, prefixed by `max_flow_`: `max_flow_augmentations`, `max_flow_phases` (`dinic`, for a method in pure Python); `max_flow_csgraph_calls`, `max_flow_node_pairs`, `max_flow_reached_nodes` (`dinic_csgraph`, for a method backed by SciPy) |
| `dijkstra`, `lexicographic_dijkstra` | `settled_nodes`, `scanned_arcs` |
| `dijkstra_csgraph` | `csgraph_calls`, `csr_arcs`, `reached_nodes`, `tight_arcs` (protee's work around SciPy; not comparable with `dijkstra`) |
| `bellman_ford` | `passes` |
| routes | `dijkstra_runs`, `settled_nodes`, `scanned_arcs`; `states` of the dynamic programming over waypoints, `candidates` of Yen |
| `flow_ranges`, `unattainable_bounds` | `solves`, the counters of the flow method they run, `feasibility_augmentations`, `feasibility_phases` |
| `optimum_uniqueness` | `residual_edges`, `components` |
| `basis_optimality` | `vectors`, `tree_levels` (the depth of the tree, in array steps), `priced_arcs` |
| assignment | `hall_searches` (augmenting paths searched for a Hall set, or for the repairs of `greedy`); `lsa_calls`, `matrix_columns`, `dual_passes` (`jonker_volgenant`: protee's work around SciPy); `pivots`, `degenerate_pivots`, `bound_flips` (`network_simplex`); `greedy_choices`, `repairs` (`greedy`) |
| conflicts, relaxations, tiers | `feasibility_tests`: the distinct sets of requirements tested |

The docstring of each result type names its counters.

The fingerprint itself is cheap: a list or tuple of floats only, or of
integers only (NumPy's included), is hashed by its bytes in little-endian
order, and so is a NumPy array of numbers, without a list. On a graph of 577 019 arcs, the first reading of
`inputs` (the structure included) took about 13 % of the time of a
Dijkstra in pure Python, the next readings on the same graph about 5 %; a
result that is never asked for its fingerprint pays nothing.

## One basis, many cost vectors

A problem weighed in several ways (by day and by night, by several
stakeholders, under several hypotheses) keeps its graph, bounds and
supplies; only its costs change. `protee.flow.diagnostics.basis_optimality`
reads the optimal spanning tree of a problem prepared for
`network_simplex` and solved, and tests many cost vectors at once, without
a pivot: for each vector, whether the basis stays optimal, the arcs that
break it, and, when it stays optimal, the value of its flow and the
potentials that prove it optimal. Only the vectors that break the basis
need another solve, with a warm start.

```python
from protee.flow import FlowProblem, prepare
from protee.flow.diagnostics import basis_optimality
from protee.graph import Digraph

# Situations of an equipment: 0 storage, 1 transport, 2 operation,
# 3 maintenance; an arc is a transition, its flow a number of occurrences.
transitions = Digraph.from_arcs(
    4, [(0, 1), (1, 2), (2, 3), (3, 2), (2, 1), (1, 0), (3, 0)]
)
profile = FlowProblem(
    transitions,
    lower=(1, 0, 1, 0, 0, 0, 0),  # at least one departure, one maintenance
    upper=(4, None, 3, None, None, None, 2),  # None: no bound given
    cost=(2, 1, 3, 1, 1, 2, 4),  # the reference weighting
)
prepared = prepare(profile, method="network_simplex")
reference = prepared.solve()
day = (2, 1, 3, 1, 2, 2, 5)
night = (3, 1, 2, 1, 1, 2, 1)
found = basis_optimality(prepared, [day, night])
```

The reference profile is `(1, 0, 1, 1, 0, 1, 0)`: one round trip between
storage and transport, one visit to maintenance and back. `found.optimal`
is `(True, False)`: the day weighting keeps the basis, so the reference
profile is optimal by day too, of value `found.objective[0] == 8`, with
`found.potentials[0]` as its certificate. The night weighting breaks it
on arc 6, maintenance to storage (`found.breaking == ((), (6,))`):
`prepared.solve(night)` then finds the night profile
`(1, 1, 1, 0, 0, 0, 1)`, a tour of the four situations, of value 7.

What the answer proves:

- **A basis that stays optimal proves its flow optimal**, for that vector,
  with the potentials as certificate (complementary slackness): the test
  is sufficient.
- **A basis that breaks does not prove the flow suboptimal.** When the
  basis is degenerate (an arc of the tree at one of its bounds), its flow
  may stay optimal under another basis; only a solve of that vector
  settles it.
- **The answer depends on the basis**, hence on the warm state of the
  prepared problem: when several optimal bases exist, the costs solved
  before decide which one the last solve kept.

Int costs are exact, whatever their size (`int64` arrays when the sums
fit, Python ints beyond); float costs follow the tolerance of the minimum
cost flow methods. The test
[`tests/test_basis_optimality.py`](../tests/test_basis_optimality.py)
runs this example; for every vector, it checks the arcs that break the
basis against reduced costs recomputed arc by arc from the tree, and the
value of a basis that stays optimal against a solve of the vector by the
network simplex and by NetworkX.

## An assignment under capacities

`protee.flow.assignment` gives each row of a cost matrix (a subject) one
column (a target), at least total cost; column `j` takes at most
`capacity[j]` rows, and `math.inf` forbids a pair. Three methods answer
it side by side: two exact, `jonker_volgenant` (SciPy's
`linear_sum_assignment`, each column repeated by its capacity) and
`network_simplex` (protee's minimum cost flow), and a named heuristic,
`greedy`, whose answer comes with a lower bound and its gap.

```python
import math

from protee.flow import assignment

inf = math.inf  # a forbidden pair
# Seven subjects (rows) to four targets (columns) of two places each.
cost = [
    [7, 1, 6, 7],
    [2, inf, 8, 8],
    [7, 7, 1, 1],
    [8, 1, 6, 8],
    [5, 6, 8, 7],
    [inf, 8, inf, 3],
    [2, 5, inf, 6],
]
capacity = [2, 2, 2, 2]
exact = assignment(cost, capacity=capacity, method="network_simplex")
by_scipy = assignment(cost, capacity=capacity, method="jonker_volgenant")
rule = assignment(cost, capacity=capacity, method="greedy")
```

Both exact methods return the only optimum, `target == (1, 0, 2, 1, 3, 3,
0)` of cost 17, with status `optimal` and dual values that prove it:
`row_duals[i] + column_duals[j] <= cost[i][j]` on every admitted pair,
with equality on the pairs taken, `column_duals[j] <= 0`, zero for a
target with a place left, and `sum(row_duals) + sum(capacity[j] *
column_duals[j]) == 17`. Dual values are not unique: the two methods may
return different ones, each a proof.

`greedy` takes the subjects in order, each to its cheapest target with a
place left: subject 4 takes target 0 at cost 5, and subject 6, which
admits target 0 at cost 2, finds it full and pays 6 at target 3. Its
status is `feasible`, of cost 19, with `bound == 15`, the sum of the row
minima, and `gap == 4`. Seven subjects for eight places: a target may keep
an empty place, so the least costs of each target bound nothing; when the
subjects fill every place, the bound is the larger of the two sums. A
zero gap proves the answer optimal. A subject left without a place is
placed by an augmenting path that moves subjects already placed to other
targets, regardless of costs (`repairs` counts them): `greedy` finds a
complete assignment whenever one exists.

With `capacity=[2, 0, 5, 0]`, targets 1 and 3 are closed: seven places
remain, but subject 5 admits these two targets only. Every method returns
`infeasible`, with `HallSet(rows=(5,), columns=(1, 3), capacity=0)`: rows
whose admitted targets hold fewer places than they are (Hall's theorem
says that such a set exists whenever no complete assignment does).

To cover each target instead, transpose the matrix; to maximize, negate
the costs and keep `math.inf` on the forbidden pairs.
`protee.flow.prepare_assignment` fixes the shape, the forbidden pairs and
the capacities, and solves new costs, with a warm start for
`network_simplex`. `jonker_volgenant` computes in floats: it refuses int
costs for which `2 (r + c') max|c|` reaches `2**53` (`r` rows, `c'`
columns after repetition), and an int beyond `2**53` among float costs,
which `network_simplex` reads as given. The
test
[`tests/test_assignment.py`](../tests/test_assignment.py) runs this
example, and checks every method against an enumeration of the
assignments and NetworkX.
