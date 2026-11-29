# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the methods that call SciPy against those in pure Python, on
the road-like graph of reference (``roadlike.py``). Not a test: pytest
does not collect it.

Run from the root of the repository::

    uv run python tests/measure_scale.py [--passes 3] [--small] [--varied] [--highs]

It prints Markdown tables, for ``docs/scale.md``: the median time of each
step over the passes, the size of the array view, the peak memory of the
process, and the machine. ``--small`` measures the reduced graph of the
CI (50,000 arcs) instead of the reference one (577,019 arcs). The maximum
flows have unit capacities; ``--varied`` adds capacities drawn from 1 to
999, for which ``dinic`` in pure Python takes over a minute a pass.

3 disjoint paths of minimum length (by arcs, by nodes) are measured each
in a process of their own, which generates the graph and runs one
method: its peak memory is that of the method on the graph, the graph
included, to compare with the landmark of ``docs/scale.md`` (about 5 s,
in no more memory than the method in pure Python). ``--highs`` adds
them by ``highs``, the linear program solved by HiGHS: over two minutes a
pass by the arcs on the reference graph.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import scipy
from roadlike import SEED, road_like
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra
from scipy.sparse.csgraph import maximum_flow

import protee
from protee import _csgraph
from protee._arrays import array_view
from protee.flow import disjoint_paths, max_flow
from protee.paths import dijkstra, dijkstra_csgraph

#: The sizes of the graphs, by the option that selects them.
SIZES = {
    "small": {"nodes": 35_000, "arcs": 50_000, "side": 120},
    "reference": {"nodes": 404_188, "arcs": 577_019, "side": 380},
}

#: The methods of the disjoint paths, in pure Python and backed by SciPy.
DISJOINT = ("successive_shortest_paths", "successive_shortest_paths_csgraph")

type Number = int | float

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    def peak_memory() -> int:
        """The peak working set of the process, in bytes."""
        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_Counters),
            wintypes.DWORD,
        )
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)

elif sys.platform == "darwin":
    import resource

    def peak_memory() -> int:
        """The peak resident set of the process, in bytes."""
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

else:
    import resource

    def peak_memory() -> int:
        """The peak resident set of the process, in bytes (from KiB)."""
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def median_time[T](run: Callable[[], T], passes: int) -> tuple[float, T]:
    """The median time of ``passes`` runs, in seconds, and the last
    result."""
    times = []
    for _ in range(passes):
        gc.collect()  # garbage of the previous pass is not timed
        start = time.perf_counter()
        found = run()
        times.append(time.perf_counter() - start)
    return statistics.median(times), found


def seconds(x: float) -> str:
    return f"{x:.3f} s"


def three_paths(size: str, method: str, disjoint: str, passes: int) -> None:
    """In a process of its own: 3 disjoint paths on the graph of ``size``,
    by ``method``; prints, as JSON, the median time, the peak memory of
    the process and the answer."""
    case = road_like(**SIZES[size], seed=SEED)
    elapsed, found = median_time(
        partial(
            disjoint_paths,
            case.graph,
            case.length_dm,
            case.source,
            case.target,
            3,
            disjoint=disjoint,  # type: ignore[arg-type]
            method=method,
        ),
        passes,
    )
    answer = {
        "seconds": elapsed,
        "peak": peak_memory(),
        "status": found.status.value,
        "cost": found.cost,
    }
    print(json.dumps(answer))


def measure_paths(
    size: str, method: str, disjoint: str, passes: int
) -> dict[str, object]:
    """:func:`three_paths` in a new process."""
    command = [sys.executable, str(Path(__file__).resolve()), "--paths"]
    command += [size, method, disjoint, "--passes", str(passes)]
    # This script, by the interpreter that runs it: no shell.
    done = subprocess.run(command, capture_output=True, check=True, encoding="utf-8")
    found: dict[str, object] = json.loads(done.stdout.splitlines()[-1])
    return found


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--varied", action="store_true")
    parser.add_argument("--highs", action="store_true")
    parser.add_argument(
        "--paths", nargs=3, metavar=("SIZE", "METHOD", "DISJOINT"), help="internal"
    )
    args = parser.parse_args(argv)
    passes = args.passes
    if args.paths:
        which, method, disjoint = args.paths
        three_paths(which, method, disjoint, passes)
        return
    which = "small" if args.small else "reference"
    size = SIZES[which]

    generated, case = median_time(lambda: road_like(**size, seed=SEED), 1)
    g = case.graph
    built, view = median_time(lambda: array_view(copy.copy(g)), passes)
    array_view(g)
    view_bytes = sum(
        x.nbytes
        for x in (
            view.tails,
            view.heads,
            view.order,
            view.indptr,
            view.indices,
            view.tails_csr,
        )
    )

    rows = []
    trees = {
        "one source": [case.source],
        "3 sources": [case.source, case.target, g.n // 2],
    }
    for unit, weight in (("m, floats", case.length), ("dm, ints", case.length_dm)):
        for label, sources in trees.items():
            pure, expected = median_time(partial(dijkstra, g, weight, sources), passes)
            backed, found = median_time(
                partial(dijkstra_csgraph, g, weight, sources), passes
            )
            assert found.distance == expected.distance
            data = np.asarray(weight, dtype=np.float64)[view.order]
            matrix = csr_array((data, view.indices, view.indptr), shape=(g.n, g.n))
            roots = np.array(sorted(sources), dtype=np.int32)
            alone, _ = median_time(
                partial(scipy_dijkstra, matrix, True, roots, min_only=True), passes
            )
            rows.append(
                f"| Dijkstra, {label}, {unit} | {seconds(pure)} | {seconds(alone)} "
                f"| {seconds(backed)} | {pure / backed:.1f} |"
            )

    flows = []
    capacities = {"unit capacities": (1,) * g.m}
    if args.varied:
        drawn = np.random.default_rng(SEED).integers(1, 1000, g.m)
        capacities["capacities 1 to 999"] = tuple(drawn.tolist())
    for label, capacity in capacities.items():
        s, t = case.source, case.target
        pure, by_dinic = median_time(
            partial(max_flow, g, capacity, s, t, method="dinic"), passes
        )
        backed, by_csgraph = median_time(
            partial(max_flow, g, capacity, s, t, method="dinic_csgraph"), passes
        )
        assert by_csgraph.value == by_dinic.value
        network = _csgraph.flow_network(g.n, view.tails, view.heads, capacity, s, t)
        pairs = _csgraph.pair_matrix(network)
        alone, _ = median_time(
            partial(maximum_flow, pairs, s, t, method="dinic"), passes
        )
        flows.append(
            f"| Maximum flow, {label} (value {by_csgraph.value:,}) | {seconds(pure)} "
            f"| {seconds(alone)} | {seconds(backed)} | {pure / backed:.1f} |"
        )

    paths: list[str] = []
    by_highs: list[str] = []
    for disjoint in ("arcs", "nodes"):
        methods = (*DISJOINT, "highs") if args.highs else DISJOINT
        measured = {m: measure_paths(which, m, disjoint, passes) for m in methods}
        pure_paths = measured[DISJOINT[0]]
        for m in methods[1:]:
            assert (measured[m]["status"], measured[m]["cost"]) == (
                pure_paths["status"],
                pure_paths["cost"],
            )
        timed = {m: float(str(measured[m]["seconds"])) for m in methods}
        peaks = {m: int(str(measured[m]["peak"])) / 2**20 for m in methods}
        first = DISJOINT[0]
        for other, table in ((DISJOINT[1], paths), ("highs", by_highs)):
            if other in measured:
                table.append(
                    f"| 3 disjoint paths, by {disjoint} (length "
                    f"{pure_paths['cost']:,} dm) "
                    f"| {seconds(timed[first])}, {peaks[first]:.0f} MiB "
                    f"| {seconds(timed[other])}, {peaks[other]:.0f} MiB "
                    f"| {timed[first] / timed[other]:.2f} |"
                )

    print(
        f"Graph: {g.n:,} nodes, {g.m:,} arcs (road_like, seed {SEED}), "
        f"generated in {seconds(generated)}."
    )
    print(
        f"Array view: built in {seconds(built)}, "
        f"{view_bytes / 2**20:.1f} MiB of arrays."
    )
    print()
    print(
        "| Computation | dijkstra (pure Python) | SciPy alone | dijkstra_csgraph "
        "| Pure Python / dijkstra_csgraph |"
    )
    print("|---|---|---|---|---|")
    for row in rows:
        print(row)
    print()
    print(
        "| Computation | dinic (pure Python) | SciPy alone | dinic_csgraph "
        "| Pure Python / dinic_csgraph |"
    )
    print("|---|---|---|---|---|")
    for row in flows:
        print(row)
    print()
    print(
        "| Computation | successive_shortest_paths (pure Python) "
        "| successive_shortest_paths_csgraph | Pure Python / csgraph |"
    )
    print("|---|---|---|---|")
    for line in paths:
        print(line)
    print()
    if by_highs:
        print(
            "| Computation | successive_shortest_paths (pure Python) | highs "
            "| Pure Python / highs |"
        )
        print("|---|---|---|---|")
        for line in by_highs:
            print(line)
        print()
    print(
        f"Median of {passes} passes; the array view built before. The disjoint "
        "paths: each method in a process of its own, with the peak memory of "
        "that process (the graph included), the network and the count of the "
        "paths by maximum flow included in the time."
    )
    print(f"Peak memory of the process: {peak_memory() / 2**20:.0f} MiB.")
    print(
        f"Machine: {platform.processor() or platform.machine()}, "
        f"{platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, protee {protee.__version__}."
    )


if __name__ == "__main__":
    main()
