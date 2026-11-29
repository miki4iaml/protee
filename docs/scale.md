# Scale: named methods for large networks

In protee, *scale* means a graph the size of a regional road network.
The reference is a generated graph of 404,188 nodes and 577,019 arcs.
At that size, one Dijkstra in pure Python takes about a second, and a
method that repeats shortest paths or augmenting paths takes from
seconds to about a minute. For these methods, protee names a second
realization of the same algorithm, backed by SciPy, beside the one in
pure Python. The caller chooses one by its name; protee does not switch
from one to the other behind the caller's back. This page states the
domain, the guarantee and the determinism of each method, when to
choose it, and gives dated measurements.

## Two realizations of one algorithm

| | In pure Python | Backed by SciPy |
|---|---|---|
| Numbers | ints of any size, fractions and decimals, exactly; floats, as Python computes them | 64-bit floats, or 32-bit ints for the maximum flow, within a declared domain |
| Beyond the domain | no domain to leave | refused, with a `ValueError` that names a method in pure Python, which reads the numbers as given |
| Certificates | computed by the method | computed or checked by protee around SciPy: distances, shortest path tree, minimum cut, potentials, assignment, improving cycle, violated cut |
| Counters | the work of the algorithm | protee's work around SciPy, not comparable with those in pure Python |
| `engine` | `None` | SciPy, its version, the operating system and the processor architecture of the process, for instance `"scipy 1.18.1 (win32, amd64)"` |
| Imports | neither NumPy nor SciPy | NumPy and SciPy, at the first call only: `import protee.paths` and `import protee.flow` stay without them |

When both realizations of one algorithm exist, the one backed by SciPy
takes the suffix `_csgraph`, after `scipy.sparse.csgraph`: `dijkstra`
and `dijkstra_csgraph`, `max_flow(method="dinic")` and
`max_flow(method="dinic_csgraph")`, `successive_shortest_paths` and
`successive_shortest_paths_csgraph`. Two methods backed by SciPy have no
twin of the same algorithm in pure Python: `highs`, the linear program
solved by HiGHS, and `jonker_volgenant`, SciPy's assignment.

A method backed by SciPy refuses the numbers it would round, or that
SciPy would compute wrongly, with a `ValueError` whose message names a
method in pure Python, which reads them as given: the caller falls back
on it explicitly. Ints stay ints: protee reads them one by one, never
through NumPy's promotions (which turn `[1, 2**63 + 1]` into floats), and
refuses those whose sums a float would round. Numbers given with a float
among them are read as floats, as SciPy reads them: an int among them
must be at most `2**53` in absolute value, which a float holds exactly,
wherever it is in the list; beyond, it is refused. An excluded arc,
which SciPy never reads, decides nothing: its weight only needs what the
method in pure Python needs. Numbers that the method in pure Python
refuses as well (a weight not finite or negative, floats whose sums
could overflow) are checked first, and raise its own `ValueError`, not
one that points to it: a refusal that points to a method in pure Python
comes only for numbers that it accepts. A decimal does not mix with
floats or fractions, in `dijkstra` either. The one fallback protee makes
itself is recorded in the result: the maximum flow that supports a
minimum cost flow method ([below](#minimum-cost-flow-and-disjoint-paths)). The first call on a
graph builds an array view of it (its arcs and their compressed sparse
rows, in NumPy arrays), kept in the graph for the next calls, and left
out when the graph is pickled or copied.

## Methods side by side

Each module lists its methods with `methods()`, each with its
guarantee, its complexity and its reference; for a method backed by
SciPy, the guarantee states its domain. Every method of this table is
exact, on its domain for a method backed by SciPy, except `greedy`, a
named rule with a bound and its gap.

| Problem | In pure Python | Backed by SciPy | Domain of the method backed by SciPy |
|---|---|---|---|
| shortest paths (`protee.paths`) | `dijkstra` | `dijkstra_csgraph` | non-negative int weights whose sum over the arcs not excluded is below `2**53`, or floats (an int among them at most `2**53`) |
| maximum flow (`max_flow`) | `dinic`, `edmonds_karp` | `dinic_csgraph` | between two nodes, the capacities in both directions sum to at most `2**31 - 1` |
| feasibility (`check_feasibility`) | `dinic`, `edmonds_karp` | `dinic_csgraph` | the same once the lower bounds are removed, and each supply and each demand at most `2**31 - 1` |
| minimum cost flow (`solve`, `prepare`) and disjoint paths (`disjoint_paths`) | `successive_shortest_paths`, `network_simplex`, `cycle_canceling` | `successive_shortest_paths_csgraph` | int costs whose absolute sum, times 3, is below `2**53`, or floats (an int among them at most `2**53` in absolute value); capacities and absolute supplies of the standard form summing below `2**62` |
| | | `highs` | absolute bounds and supplies summing below `2**53`, and so the absolute int costs; or float costs (an int among them at most `2**53` in absolute value) |
| assignment (`assignment`) | `network_simplex`, `greedy` | `jonker_volgenant` | int costs with `2 (r + c') max abs(c)` below `2**53`, `r` rows and `c'` columns once repeated by their capacity; or floats (an int among them at most `2**53` in absolute value) |

## Shortest paths

`dijkstra_csgraph` takes the parameters of `dijkstra` and returns the
same `ShortestPaths`; only the name of the method changes.

- **Domain.** SciPy computes in 64-bit floats. A float holds every int
  below `2**53` exactly, and so every sum below it: on int weights whose
  sum over the arcs not excluded is below `2**53`, every distance is
  exact, and an int. On floats, the distances are those of `dijkstra`
  on the same floats, to the bit; weights that hold a float are read as
  floats, each int exactly, up to `2**53`. Refused, with a message that
  names `dijkstra`: a fraction, a decimal, int weights that sum to
  `2**53` or more (`[1, 2**63 + 1]` included), an int beyond `2**53`
  among floats, a `numpy.longdouble`. All of it is decided over the arcs
  not excluded, as `dijkstra` decides it: the weight of an excluded arc
  only needs to be a real number, non-negative and finite.
- **Check.** protee checks SciPy's distances before it builds the tree:
  every source at 0, no distance negative, no arc reaching its head below
  its distance (a node SciPy did not reach counting at infinity), and
  every node at a finite distance with a path of tight arcs from a
  source. Together, they prove the distances the shortest ones: a wrong
  answer raises a `RuntimeError`, never a wrong result.
- **Tree.** SciPy works on pairs of nodes: it keeps the cheapest of
  parallel arcs, returns predecessor nodes, and warns that, when several
  solutions are valid, its output may vary with the versions of SciPy
  and Python. protee keeps the distances only, which are unique, and
  rebuilds a canonical tree: the tight arcs, the fewest arcs from a
  source, then the smallest arc index.
- **Determinism.** Every field of the result but `engine` is the same
  whatever the engine (its version, its build, the operating system, the
  processor architecture).
- **Target.** SciPy does not stop at a target: every distance is final.
  `dijkstra` stops once the target is settled.
- **When.** Large graphs, and many calls on the same graph. `dijkstra`
  for exact numbers beyond the domain, or when a near target lets it
  stop early.

`lexicographic_dijkstra` and `bellman_ford` have no twin backed by
SciPy. SciPy's Bellman-Ford and Johnson are not offered: their bound is
O(n m) as well, and they return no negative cycle to serve as a
certificate.

## Maximum flow and feasibility

`max_flow(method="dinic_csgraph")` and
`check_feasibility(method="dinic_csgraph")` run Dinic's algorithm by
SciPy (`scipy.sparse.csgraph.maximum_flow`).

- **Domain.** SciPy reads the capacities as 32-bit ints, sums those of
  parallel arcs, and computes the residual capacities in 32-bit ints,
  without a check. Beyond `2**31 - 1`, it returns a zero or a wrong flow,
  without error; this is reported upstream
  ([scipy#26888](https://github.com/scipy/scipy/issues/26888)). protee
  sums the capacities by pair of nodes, both directions together, and
  refuses a sum beyond `2**31 - 1` with a message that names `dinic`,
  exact on ints of any size. An arc without capacity counts for the
  capacity of the cut around the nodes that such arcs reach from the
  source. For the feasibility check, the same rule holds once the lower
  bounds are removed, and for each supply and each demand as well.
- **Parallel arcs.** SciPy sums their capacities. protee shares the flow
  of each pair of nodes among its arcs by increasing index, recomputes
  the minimum cut on the residual network, and checks that the flow is
  conserved and that the cut has its value: an inconsistent answer of
  SciPy raises a `RuntimeError`, never a wrong result.
- **Determinism.** The value and the minimum cut (the smallest source
  side, the same for every maximum flow) do not depend on the engine; the
  flow of each pair of nodes may.
- **When.** Large networks, above all with varied capacities, where
  `dinic` in pure Python takes about a minute on the reference graph
  ([measurements](#measurements)). `dinic` beyond the domain.

## Minimum cost flow and disjoint paths

Two methods are backed by SciPy, of two different algorithms.

**`successive_shortest_paths_csgraph`** is the algorithm of
`successive_shortest_paths`, each Dijkstra on the reduced costs run by
SciPy. Each augmenting path is that of the canonical tree of the
distances, to the target of least distance, then of least index. At the
end, protee checks the flow against the potentials (complementary
slackness, exactly on ints).

- **Domain.** Int costs whose absolute sum, times 3, is below `2**53`:
  the potentials stay within that sum, the reduced costs within three
  times it, and every sum SciPy computes is exact. Or float costs, an
  int among them at most `2**53` in absolute value. The
  capacities and the absolute supplies of the standard form sum below
  `2**62`, so that the flow stays within 64-bit ints. Beyond, a message
  names `successive_shortest_paths`.
- **Determinism.** Every field of the result but `engine` is the same
  whatever the engine. When several optima exist, its flow may
  differ from that of `successive_shortest_paths`, never the optimal
  value.
- **When.** A few units of flow on a large network, such as k disjoint
  paths: it runs at most U + 1 Dijkstra, U the total supply once the
  arcs of negative cost are saturated.

**`highs`** solves the linear program on the node-arc incidence matrix
by the dual simplex of HiGHS, through `scipy.optimize.linprog`. The
matrix is totally unimodular: with int bounds and supplies, a basic
optimum is integral. protee rounds the flow and checks every bound and
every conservation constraint exactly; the potentials are the duals of
the conservation constraints, rounded and checked by complementary
slackness, exactly for int costs. An answer that fails a check raises a
`RuntimeError`, never a wrong result.

- **Domain.** The absolute lower bounds, finite upper bounds and
  supplies sum below `2**53`, and so do the absolute int costs (float
  costs are accepted, an int among them at most `2**53` in absolute
  value): every basic flow, potential and reduced cost is then an int
  that a float holds. Beyond, a message names `network_simplex`.
- **Determinism.** The flow and the potentials are those of the basis
  where HiGHS stops: when several optima exist, they may change with the
  version of SciPy, its build, the operating system or the processor
  architecture; `engine` records all but the build. The optimal value
  does not, nor do the improving cycle and the violated cut, which protee
  finds itself.
- **When.** As the linear-programming reference beside the network
  methods, for comparisons, on small and medium networks: at scale, it
  is much slower than successive shortest paths
  ([measurements](#measurements)).

Both share the rest of the orchestration with the methods in pure
Python. Before each solve, protee looks for an improving cycle among the
arcs without upper bound ([out of reach](#out-of-reach-at-scale)). The
violated cut of an infeasible problem, and the count of disjoint paths
(Menger), come from `dinic_csgraph`, or from `dinic` when the bounds or
the supplies are beyond its domain; `Feasibility.method` names the one
that ran.

`network_simplex` and `cycle_canceling` stay in pure Python.
`network_simplex` keeps the warm start of a prepared problem, a new cost
vector starting from the last basis, and the basis that
`basis_optimality` reads ([results](results.md#one-basis-many-cost-vectors)).

## Assignment

`jonker_volgenant` runs SciPy's `linear_sum_assignment` on the dense
cost matrix, each column repeated by its capacity.

- **Domain.** Int costs with `2 (r + c') max abs(c)` below `2**53`, or
  floats, an int among them at most `2**53` in absolute value. Beyond, a
  message names `network_simplex`, exact on ints of any size; float costs
  too large for `network_simplex` as well raise its own `ValueError`.
- **Guards.** protee checks SciPy's answer: each row assigned once, no
  forbidden pair, no column beyond its capacity. SciPy returns no dual
  values: protee recovers them from the residual network of the
  assignment, which proves it optimal. Given more rows than columns,
  SciPy assigns some rows only, without error: protee never gives it
  such a matrix.
- **Determinism.** When several optima exist, the assignment, and the
  dual values protee derives from it, may change with the engine; its
  cost and its Hall set do not.
- **When.** The matrix holds `r` times `c'` floats: its size, not that
  of a road network, bounds the problem. `network_simplex` for exact
  numbers beyond the domain, and for a warm start on new costs.

The worked example is in [results](results.md#an-assignment-under-capacities).

## Determinism and the engine

A method backed by an external engine gives the same result on the
same inputs with the same installation of the engine. Its result records
the engine, its version, the operating system and the processor
architecture of the process in `engine` (`"scipy 1.18.1 (win32,
amd64)"`), outside `inputs`; it does not name how the engine was built,
and no environment variable changes it. Two results that differ only by
their engine share their fingerprint, and do not compare equal. The
status, the optimal value and the certificates of
infeasibility and unboundedness never depend on the engine; a solution
among several optima, and its dual values, may. The provenance of a
result (`protee.constraints.provenance`) records its engine.

| Method | The same whatever the engine | May change with it, when several optima exist |
|---|---|---|
| `dijkstra_csgraph` | every field but `engine` | nothing |
| `dinic_csgraph` | the value, the minimum cut | the flow of each pair of nodes |
| `successive_shortest_paths_csgraph` | every field but `engine` | nothing |
| `highs` | the status, the optimal value, the improving cycle, the violated cut | the flow and the potentials |
| `jonker_volgenant` | the status, the cost, the Hall set | the assignment and its dual values |

## Measurements

Measured on 29 November 2026, on one machine, on one generated graph:
the figures are indicative. They show the comparative merits of the
methods; another machine gives other times. The targets that guided
the work (`dijkstra_csgraph` at least 3 times faster than `dijkstra`;
3 disjoint paths in about 5 s, in no more memory than the method in pure
Python) are landmarks on this machine, not bounds that protee promises.

- **Machine.** Intel Core i5-11300H (4 cores, 8 threads, 3.1 GHz),
  7.7 GiB of memory, Windows 11 (10.0.26200), on mains power. Python
  3.14.9, NumPy 2.5.5, SciPy 1.18.1; protee in development after 0.4.0.
- **Graph.** `road_like(404_188, 577_019, side=380, seed=20261129)`, from
  [`tests/roadlike.py`](../tests/roadlike.py): a Manhattan-like grid of
  380 × 380 intersections, alternating one-way streets, some two-way
  streets, and shape points (nodes of degree 2) that cut the streets.
  Each street is 5 to 200 m long, given in metres as floats (`m`) or in
  whole decimetres as ints (`dm`). Generated in 0.439 s; its array view
  built in 0.052 s, 21.4 MiB. The stream of NumPy's generator may change
  with its version: under another NumPy, the same seed may give another
  graph, of the same sizes.
- **Reduced graph.** `road_like(35_000, 50_000, side=120, seed=20261129)`,
  the graph of the test run by the CI.
- **Method.** The median of 3 passes. A peak memory is the peak working
  set of a process that generates the graph and runs one method, the
  graph included, in MiB (`2**20` bytes).

To reproduce, from the root of the repository:

```
uv run python tests/measure_scale.py --varied
uv run python tests/measure_scale.py --small --highs
uv run pytest -m scale
```

The first command measures the reference graph, with capacities drawn
from 1 to 999 besides unit capacities; the second, the reduced graph,
with `highs`; the third runs the same comparisons as tests, each method
against the other, never against a figure of this page.

**Shortest paths** on the reference graph: every distance from one
source, or from 3 sources at distance 0. *SciPy alone* is
`scipy.sparse.csgraph.dijkstra` on a matrix built beforehand; the
difference with `dijkstra_csgraph` is protee's work around it (the
domain, the canonical tree, the result). The ratio is the time of the
method in pure Python over that of the method backed by SciPy.

| Weights, sources | `dijkstra` | SciPy alone | `dijkstra_csgraph` | Ratio |
|---|---|---|---|---|
| m, floats; one source | 0.873 s | 0.050 s | 0.222 s | 3.9 |
| m, floats; 3 sources | 0.952 s | 0.075 s | 0.236 s | 4.0 |
| dm, ints; one source | 0.853 s | 0.091 s | 0.277 s | 3.1 |
| dm, ints; 3 sources | 1.119 s | 0.058 s | 0.235 s | 4.8 |

**Maximum flow** on the reference graph, between the source and the
target of the generator.

| Capacities (value of the flow) | `dinic` | SciPy alone | `dinic_csgraph` | Ratio |
|---|---|---|---|---|
| unit (4) | 3.193 s | 0.146 s | 0.625 s | 5.1 |
| drawn from 1 to 999 (442) | 55.729 s | 1.795 s | 2.439 s | 22.8 |

**3 disjoint paths of minimum length** (`disjoint_paths`, lengths in
`dm`), by arcs and by nodes: time and peak memory. The time includes the
network that protee builds and the count of the paths by maximum flow.

| Graph, paths (total length) | `successive_shortest_paths` | `successive_shortest_paths_csgraph` | `highs` |
|---|---|---|---|
| reference, by arcs (784,471 dm) | 6.310 s, 392 MiB | 2.489 s, 414 MiB | 141.240 s, 1,055 MiB (one pass) |
| reference, by nodes (784,907 dm) | 12.629 s, 736 MiB | 4.911 s, 781 MiB | not measured |
| reduced, by arcs (269,888 dm) | 0.347 s, 88 MiB | 0.150 s, 92 MiB | 2.096 s, 164 MiB |
| reduced, by nodes (270,579 dm) | 0.686 s, 119 MiB | 0.314 s, 124 MiB | 6.251 s, 236 MiB |

On the reference graph, `highs` was measured by arcs only, in one pass
rather than a median of 3, by the script's mode for one method:
`uv run python tests/measure_scale.py --paths reference highs arcs
--passes 1`. With `--highs`, the script would run it 3 times by arcs
and 3 times by nodes.

What the figures show:

- **One Dijkstra** is 3 to 5 times faster backed by SciPy. SciPy alone
  takes 23 % to 33 % of the time of `dijkstra_csgraph`: the canonical
  tree and the tuples of the result cost more than SciPy's search.
- **A maximum flow** gains more the more work it repeats: 5 times with
  unit capacities, 23 times with capacities drawn from 1 to 999.
- **3 disjoint paths** are about 2.5 times faster by
  `successive_shortest_paths_csgraph`: 2.5 s by arcs and 4.9 s by
  nodes, within the landmark of about 5 s. Its peak memory is 5 to 6 %
  above that of `successive_shortest_paths`, slightly beyond the
  landmark.
- **`highs`**, the linear-programming reference, gives the same optimal
  length. It is 14 to 20 times slower than
  `successive_shortest_paths_csgraph` on the reduced graph, and 57
  times slower on the reference graph by arcs, in 2.5 times its memory:
  the gap grows with the network. For 3 paths, successive shortest
  paths make 3 augmentations, one Dijkstra each (counter
  `augmentations`; `csgraph_calls` counts two calls to SciPy per
  augmentation, the distances and the depths of the tree); the dual
  simplex works on a linear program of one row per node and one column
  per arc (counters `lp_rows`, `lp_columns`).

## Out of reach at scale

- **`flow_ranges` and `unattainable_bounds`** solve two linear programs
  per arc: Θ(m) solves, each at least linear in n + m. On the reference
  graph, that makes 2m = 1,154,038 solves (one more over the optimal
  flows), whatever the minimum cost flow method. These diagnostics are
  aimed at small and medium problems.
- **`bellman_ford`** makes up to n passes over the m arcs: O(n m), up to
  404,188 passes over 577,019 arcs on the reference graph. It stops at
  the first pass that changes no distance; its worst case is out of
  reach.
- **The improving cycle check.** Before each minimum cost flow solve,
  whatever the method, protee looks for an improving cycle among the
  arcs without upper bound, by Bellman-Ford in pure Python: O(n m') at
  worst, m' the arcs without upper bound. When every arc has an upper
  bound, as for disjoint paths, there is nothing to search. With many
  arcs without upper bound and negative costs (in the minimization
  form), the check alone may be out of reach.
- **Methods not measured here.** `network_simplex`, `cycle_canceling`
  and `edmonds_karp`, in pure Python, have no measurement on the
  reference graph.
- **Goal-directed searches.** protee has no A\*, landmarks or
  bidirectional Dijkstra: a shortest path to one target settles every
  node nearer than it.

## Memory

- **The graph in tuples is the main cost.** A `Digraph` keeps its arcs,
  and its outgoing and incoming adjacency, in tuples of Python ints:
  120 MiB for the reference graph, 154 MiB with its two tuples of
  lengths, by `tracemalloc`. A process that imports protee, NumPy and
  SciPy (57 MiB) and generates the graph holds 216 MiB, and peaks at
  283 MiB during the generation (working set, measured apart from the
  script, on the same machine): most of the 392 MiB of
  `successive_shortest_paths` by arcs. The array view adds 21.4 MiB,
  kept in the graph while the graph lives.
- **`successive_shortest_paths_csgraph`** adds its arrays to the graph
  and to the network that protee builds; it does not replace them. Its
  peak is 5 to 6 % above that of `successive_shortest_paths`
  ([measurements](#measurements)).
- **Disjoint paths by nodes** split each node in two: a network of 2n
  nodes and m + n arcs, built in pure Python whatever the method. Their
  peak is 344 to 367 MiB above that of the paths by arcs on the
  reference graph.
- **`highs`** adds the linear program and the work of HiGHS: a peak of
  1,055 MiB by arcs on the reference graph, 2.5 times that of
  `successive_shortest_paths_csgraph`.
