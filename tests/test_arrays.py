# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The array view of a graph: equal to its tuples, read-only, kept in the
graph, left behind by pickle and copies."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import re
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given
from oracles import graphs

from protee import _arrays
from protee._arrays import ArrayView, array_view
from protee.graph import Digraph


def check_view(graph: Digraph, view: ArrayView) -> None:
    assert view.tails.tolist() == list(graph.tails)
    assert view.heads.tolist() == list(graph.heads)
    assert view.order.tolist() == list(graph._out)
    assert view.indptr.tolist() == list(graph._out_start)
    for v in range(graph.n):
        arcs = view.order[view.indptr[v] : view.indptr[v + 1]].tolist()
        assert arcs == list(graph.out_arcs(v))
    assert view.indices.tolist() == [graph.heads[a] for a in graph._out]
    assert view.tails_csr.tolist() == [graph.tails[a] for a in graph._out]
    for name, dtype in (
        ("tails", np.int64),
        ("heads", np.int64),
        ("order", np.int64),
        ("indptr", np.int32),
        ("indices", np.int32),
        ("tails_csr", np.int64),
    ):
        values = getattr(view, name)
        assert values.dtype == dtype
        assert values.ndim == 1
        assert not values.flags.writeable


@given(graph=graphs(max_nodes=7, max_arcs=14))
def test_the_view_equals_the_tuples(graph: Digraph) -> None:
    # Parallel arcs, loops, isolated nodes, graphs without arcs.
    check_view(graph, array_view(graph))


def test_written_graphs() -> None:
    for graph in (
        Digraph.from_arcs(0, []),
        Digraph.from_arcs(3, []),
        Digraph.from_arcs(3, [(2, 0), (0, 1), (2, 0), (1, 1), (0, 2)]),
    ):
        check_view(graph, array_view(graph))


def test_the_view_is_read_only_and_kept() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    assert Digraph.from_arcs(3, [(0, 1)])._arrays is None
    view = array_view(g)
    assert g._arrays is view
    assert array_view(g) is view
    with pytest.raises(ValueError, match="read-only"):
        view.heads[0] = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.heads = view.tails  # type: ignore[misc]
    # Not part of the graph as a value.
    assert "_arrays" not in repr(g)
    assert g == Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    assert hash(g) == hash(Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)]))


def test_pickle_and_copies_leave_the_view_behind() -> None:
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)], labels=["a", "b", "c"])
    _ = g.label(0)
    view = array_view(g)
    for again in (
        pickle.loads(pickle.dumps(g)),
        copy.copy(g),
        copy.deepcopy(g),
    ):
        assert again._arrays is None
        assert again == g
        assert hash(again) == hash(g)
        assert again.node("b") == 1
        assert again.out_arcs(0) == (0, 2)
        check_view(again, array_view(again))
        assert again._arrays is not view
    # The state holds every field but the view: a pickle stays small, and
    # loading it needs no NumPy.
    state = g.__getstate__()
    assert len(state) == len(dataclasses.fields(g)) - 1
    assert not any(isinstance(x, ArrayView) for x in state)
    assert len(pickle.dumps(g)) == len(
        pickle.dumps(Digraph(3, g.tails, g.heads, g.labels))
    )


def test_the_view_holds_32_bit_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2**31 nodes or arcs cannot be built in a test: the limit is lowered.
    monkeypatch.setattr(_arrays, "_LIMIT", 3)
    array_view(Digraph.from_arcs(2, [(0, 1), (1, 0)]))
    with pytest.raises(
        ValueError, match=re.escape("fewer than 2**31 nodes and arcs, got 3 nodes")
    ):
        array_view(Digraph.from_arcs(3, [(0, 1)]))
    with pytest.raises(ValueError, match="got 2 nodes and 3 arcs"):
        array_view(Digraph.from_arcs(2, [(0, 1)] * 3))


def test_graph_and_paths_import_without_numpy() -> None:
    # The view is built only by the methods that call SciPy.
    code = (
        "import sys, protee.graph, protee.paths; "
        "g = protee.graph.Digraph.from_arcs(2, [(0, 1)]); "
        "protee.paths.dijkstra(g, [1], 0); "
        "assert not {'numpy', 'scipy'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
