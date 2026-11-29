# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""The common result model: statuses, certificates, guarantees, fingerprints."""

from __future__ import annotations

import copy
import dataclasses
import decimal
import hashlib
import pickle
import struct
import subprocess
import sys
import threading
from array import array
from collections import deque
from collections.abc import Callable, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import protee
from protee import _fingerprint, _numbers, flow, paths, results, routes
from protee._frozen import FrozenMap
from protee.graph import Digraph
from protee.results import (
    Guarantee,
    GuaranteeKind,
    InfeasibleCut,
    MethodInfo,
    NegativeCycle,
    ResultCore,
    Status,
)

EXACT = Guarantee(GuaranteeKind.EXACT, "optimal")
BOUNDED = Guarantee("bounded", "bound and gap")  # type: ignore[arg-type]
CUT = InfeasibleCut(frozenset({0}), 2, 1, (0,), ())


def test_statuses() -> None:
    assert [s.value for s in Status] == [
        "optimal",
        "feasible",
        "infeasible",
        "unbounded",
        "limit",
    ]


def test_certificates_and_registry_types_are_shared() -> None:
    assert flow.Status is results.Status
    assert flow.InfeasibleCut is results.InfeasibleCut
    assert flow.NegativeCycle is results.NegativeCycle
    assert paths.NegativeCycle is results.NegativeCycle
    assert flow.MethodInfo is results.MethodInfo
    assert CUT.excess == 1


def test_guarantee() -> None:
    assert BOUNDED.kind is GuaranteeKind.BOUNDED
    with pytest.raises(ValueError, match="states what"):
        Guarantee(GuaranteeKind.PROPERTY, "  ")
    with pytest.raises(ValueError, match="not a valid"):
        Guarantee("approximate", "factor 2")  # type: ignore[arg-type]


def test_method_info_is_keyword_only() -> None:
    info = MethodInfo(
        name="m",
        problem="p",
        summary="s",
        guarantee=EXACT,
        complexity="O(m)",
        reference="r",
    )
    assert (info.warm_start, info.options) == (False, ())
    with pytest.raises(TypeError):
        MethodInfo("m", "p", "s", EXACT, "O(m)", "r")  # type: ignore[call-arg]


def test_core_freezes_its_mappings_and_records_the_version() -> None:
    r = ResultCore(
        status="optimal",  # type: ignore[arg-type]
        method="m",
        guarantee=EXACT,
        parameters={"weights": [1, 2], "options": {"k": [3]}},
        counters={"pivots": 2},
    )
    assert r.status is Status.OPTIMAL
    assert r.version == protee.__version__
    assert r.parameters["weights"] == (1, 2)
    assert isinstance(r.parameters, FrozenMap)
    assert isinstance(r.parameters["options"], FrozenMap)
    assert isinstance(r.counters, FrozenMap)
    with pytest.raises(TypeError):
        r.counters["pivots"] = 3  # type: ignore[index]
    with pytest.raises(AttributeError):
        r.method = "other"  # type: ignore[misc]


def test_a_result_is_a_value() -> None:
    # It leaves a worker process (pickle), copies, enters a set, and
    # converts to a dictionary; a pickled result keeps its fingerprint.
    g = Digraph.from_arcs(2, [(0, 1)])
    r = ResultCore(
        status=Status.OPTIMAL,
        method="m",
        guarantee=EXACT,
        parameters={"weights": [1, 2], "options": {"k": [3]}},
        counters={"pivots": 2},
        _sources=(g, (1.0,)),
    )
    unread = pickle.loads(pickle.dumps(r))
    assert unread == r
    assert unread.inputs == r.inputs
    assert pickle.loads(pickle.dumps(r)).inputs == r.inputs
    assert copy.deepcopy(r) == r == copy.copy(r)
    assert {r, copy.deepcopy(r)} == {r}
    assert dataclasses.asdict(r)["counters"] == {"pivots": 2}
    cut = ResultCore(
        status=Status.INFEASIBLE, method="m", guarantee=EXACT, certificate=CUT
    )
    assert hash(pickle.loads(pickle.dumps(cut))) == hash(cut)


def test_the_engine_is_part_of_the_value_not_of_the_inputs() -> None:
    # A method backed by an external engine records it, with its version,
    # the operating system and the processor architecture, which the
    # fingerprint of the inputs leaves out.
    g = Digraph.from_arcs(2, [(0, 1)])
    pure = ResultCore(
        status=Status.OPTIMAL, method="m", guarantee=EXACT, _sources=(g, (1.0,))
    )
    backed = ResultCore(
        status=Status.OPTIMAL,
        method="m",
        guarantee=EXACT,
        engine="scipy 1.18.1 (win32, amd64)",
        _sources=(g, (1.0,)),
    )
    assert pure.engine is None
    assert backed.engine == "scipy 1.18.1 (win32, amd64)"
    assert backed != pure
    assert backed.inputs == pure.inputs
    for again in (pickle.loads(pickle.dumps(backed)), copy.deepcopy(backed)):
        assert again == backed
        assert hash(again) == hash(backed)
        assert again.engine == "scipy 1.18.1 (win32, amd64)"
    assert dataclasses.replace(backed, engine="scipy 1.18.1 (linux, x86_64)") != backed
    assert dataclasses.asdict(backed)["engine"] == "scipy 1.18.1 (win32, amd64)"
    assert "engine='scipy 1.18.1 (win32, amd64)'" in repr(backed)


def test_frozen_map() -> None:
    m = FrozenMap({"b": 1, "a": (2, 3)})
    assert m == {"a": (2, 3), "b": 1} == FrozenMap([("a", (2, 3)), ("b", 1)])
    assert m != {"a": (2, 3)}
    assert m != [("a", (2, 3)), ("b", 1)]
    assert (len(m), list(m), m["a"]) == (2, ["b", "a"], (2, 3))
    assert hash(m) == hash(FrozenMap({"a": (2, 3), "b": 1}))
    assert repr(m) == "FrozenMap({'b': 1, 'a': (2, 3)})"
    assert repr(FrozenMap()) == "FrozenMap({})"
    nested = FrozenMap({"inner": FrozenMap({"k": 1})})
    for again in (pickle.loads(pickle.dumps(nested)), copy.deepcopy(nested)):
        assert again == nested
        assert isinstance(again["inner"], FrozenMap)
    with pytest.raises(TypeError):
        m["c"] = 4  # type: ignore[index]
    with pytest.raises(AttributeError, match="immutable"):
        m._items = {}
    with pytest.raises(AttributeError, match="immutable"):
        del m._items
    with pytest.raises(TypeError, match="unhashable"):
        hash(FrozenMap({"a": [1]}))


@pytest.mark.parametrize("status", [Status.INFEASIBLE, Status.UNBOUNDED])
def test_a_negative_answer_needs_its_certificate(status: Status) -> None:
    with pytest.raises(ValueError, match="needs a certificate"):
        ResultCore(status=status, method="m", guarantee=EXACT)
    cycle = NegativeCycle((0,), -1)
    r = ResultCore(status=status, method="m", guarantee=EXACT, certificate=cycle)
    assert r.certificate is cycle


def test_a_bounded_method_returns_its_bound_and_gap() -> None:
    with pytest.raises(ValueError, match="bound and its gap"):
        ResultCore(status=Status.FEASIBLE, method="m", guarantee=BOUNDED, bound=3)
    r = ResultCore(
        status=Status.FEASIBLE, method="m", guarantee=BOUNDED, bound=3, gap=0.5
    )
    assert (r.bound, r.gap) == (3, 0.5)
    with pytest.raises(ValueError, match="not negative"):
        ResultCore(status=Status.LIMIT, method="m", guarantee=EXACT, gap=-1)


def test_inputs_are_fingerprinted_once_and_kept() -> None:
    g = Digraph.from_arcs(2, [(0, 1)])
    r = ResultCore(
        status=Status.OPTIMAL, method="m", guarantee=EXACT, _sources=(g, (1.0,))
    )
    assert g._fingerprint == ""
    first = r.inputs
    assert len(first) == 64
    assert g._fingerprint == _fingerprint.graph_fingerprint(g) != ""
    assert r._inputs == first
    assert r.inputs == first
    other = ResultCore(
        status=Status.OPTIMAL, method="m", guarantee=EXACT, _sources=(g, (2.0,))
    )
    assert other == r  # the inputs are not compared, the fields are
    assert other.inputs != first
    renamed = ResultCore(
        status=Status.OPTIMAL, method="n", guarantee=EXACT, _sources=(g, (1.0,))
    )
    assert renamed.inputs != first
    # The same method name, on another problem, is another computation.
    as_flow = flow.FlowResult(
        status=Status.OPTIMAL, method="m", guarantee=EXACT, _sources=(g, (1.0,))
    )
    assert as_flow.inputs != first


def test_graph_fingerprint_is_the_structure() -> None:
    def fp(g: Digraph) -> str:
        return _fingerprint.graph_fingerprint(g)

    g = Digraph.from_arcs(3, [(0, 1), (1, 2)])
    assert fp(g) == fp(Digraph.from_arcs(3, [(0, 1), (1, 2)]))
    assert fp(g) != fp(Digraph.from_arcs(3, [(1, 2), (0, 1)]))
    assert fp(g) != fp(Digraph.from_arcs(4, [(0, 1), (1, 2)]))
    labelled = Digraph(3, (0, 1), (1, 2), ("a", "b", "c"))
    assert fp(labelled) != fp(g)
    assert fp(labelled) != fp(Digraph(3, (0, 1), (1, 2), ("a", "b", "d")))
    assert _fingerprint.fingerprint(g) == _fingerprint.fingerprint(
        Digraph.from_arcs(3, [(0, 1), (1, 2)])
    )


def test_numbers_are_hashed_by_their_little_endian_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fp = _fingerprint.fingerprint
    floats = hashlib.sha256(struct.pack("<2d", 1.0, 2.5)).hexdigest()
    ints = hashlib.sha256(struct.pack("<2q", 1, 2)).hexdigest()
    assert _fingerprint._canonical([1.0, 2.5]) == {"f8": floats}
    assert _fingerprint._canonical((1, 2)) == {"i8": ints}
    assert fp([1.0, 2.5]) == fp((1.0, 2.5))
    assert fp([1, 2]) != fp([1.0, 2.0])
    # Anything else keeps one tagged item per element.
    for mixed in ([1, 2.0], [True, False], [2**70, 1], ["a", "b"], []):
        assert isinstance(_fingerprint._canonical(mixed), list)
    assert fp([1, 2.0]) not in {fp([1, 2]), fp([1.0, 2.0])}
    assert fp([True, False]) != fp([1, 0])
    if sys.byteorder == "little":
        monkeypatch.setattr(sys, "byteorder", "big")
        swapped = hashlib.sha256(struct.pack(">2d", 1.0, 2.5)).hexdigest()
        assert _fingerprint._canonical([1.0, 2.5]) == {"f8": swapped}


def test_fingerprint_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    with_numpy = _fingerprint.fingerprint([1.0, 2], {"a": (3,)}, ["b", True])
    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    assert _fingerprint.fingerprint([1.0, 2], {"a": (3,)}, ["b", True]) == with_numpy
    assert _fingerprint.freeze({"a": [1]}) == {"a": (1,)}
    with pytest.raises(TypeError, match="no canonical form"):
        _fingerprint.fingerprint(object())


def test_results_and_paths_import_without_numpy() -> None:
    code = (
        "import sys, protee.results, protee.paths, protee.flow, "
        "protee.flow.diagnostics; "
        "assert not {'numpy', 'scipy'} & sys.modules.keys(), "
        "sorted({'numpy', 'scipy'} & sys.modules.keys())"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_numpy_scalars_and_exact_numbers_have_canonical_forms() -> None:
    canonical = _fingerprint._canonical
    fp = _fingerprint.fingerprint
    # A float64 is a float: its digits, whatever NumPy's print options.
    assert canonical(np.float64(1.0)) == {"float": "1.0"} == canonical(1.0)
    before = fp(np.float64(0.1), [np.float64(0.5), np.float64(2.0)])
    with np.printoptions(legacy="1.25"):
        assert fp(np.float64(0.1), [np.float64(0.5), np.float64(2.0)]) == before
    # A sequence of float64, as NumPy weights give, is packed like floats.
    assert canonical([np.float64(1.0), 2.5]) == canonical([1.0, 2.5])
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    as_list = paths.dijkstra(g, [1.0, 2.0, 5.0], 0)
    weights = np.array([1.0, 2.0, 5.0])
    assert paths.dijkstra(g, weights, 0).inputs == as_list.inputs  # type: ignore[arg-type]
    # Other NumPy scalars count as the Python number of the same value.
    assert canonical(np.int64(3)) == 3
    assert canonical(np.float32(1.5)) == {"float": "1.5"}
    # Fractions and decimals: exact, tagged forms.
    assert canonical(Fraction(2, 4)) == {"fraction": "1/2"}
    assert len({fp(Fraction(1, 2)), fp(Decimal("0.5")), fp(0.5), fp("1/2")}) == 4
    halves = [Fraction(1, 2), Fraction(1, 3), Fraction(2)]
    exact = paths.dijkstra(g, halves, 0)  # type: ignore[arg-type]
    expected: tuple[object, ...] = (0, Fraction(1, 2), Fraction(5, 6))
    assert exact.distance == expected
    assert exact.inputs == paths.dijkstra(g, tuple(halves), 0).inputs  # type: ignore[arg-type]
    assert exact.inputs != paths.dijkstra(g, [0.5, 1 / 3, 2.0], 0).inputs
    decimals = [Decimal("0.1"), Decimal("0.2"), Decimal(1)]
    tenths = paths.dijkstra(g, decimals, 0)  # type: ignore[arg-type]
    assert tenths.distance[2] == Decimal("0.3")
    assert len(tenths.inputs) == 64


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.int64, [1, 2, 5]),
        (np.int32, [1, 2, 5]),
        (np.float32, [0.5, 1.25, 4.0]),
        (np.float64, [0.5, 1.25, 4.0]),
    ],
)
def test_numpy_weights_fingerprint_like_the_same_python_numbers(
    dtype: type[np.generic], values: list[int] | list[float]
) -> None:
    # A path function keeps tuple(weight): from an array, NumPy scalars,
    # packed by their bytes like the Python numbers of the same value.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    weights = np.array(values, dtype=dtype)
    from_array = paths.dijkstra(g, weights, 0)  # type: ignore[arg-type]
    assert from_array.inputs == paths.dijkstra(g, values, 0).inputs
    packed = _fingerprint._canonical(tuple(weights))
    assert packed == _fingerprint._canonical(values)
    assert set(packed) == {"i8" if isinstance(values[0], int) else "f8"}


def test_numpy_numbers_count_as_python_numbers() -> None:
    canonical = _fingerprint._canonical
    fp = _fingerprint.fingerprint
    # A float32 is the double of the same value, not its decimal digits.
    tenth = np.float32(0.1)
    assert canonical(tenth) == {"float": repr(float(tenth))}
    assert fp([tenth]) == fp([float(tenth)]) != fp([0.1])
    # NumPy's and Python's numbers of one kind, mixed, are packed alike.
    assert canonical([np.int64(1), 2, np.uint8(3)]) == canonical([1, 2, 3])
    halves = [np.float16(0.5), 1.5, np.float32(2.0)]
    assert canonical(halves) == canonical([0.5, 1.5, 2.0])
    # Ints and floats stay apart; a boolean is not an int.
    assert fp([np.int64(1), 2.0]) == fp([1, 2.0])
    assert canonical(np.bool_(True)) is True
    assert fp([np.bool_(True), np.bool_(False)]) == fp([True, False]) != fp([1, 0])
    # Beyond 64 bits, item by item, like the Python int.
    assert canonical([np.uint64(2**64 - 1)]) == [2**64 - 1] == canonical([2**64 - 1])


def test_numpy_dates_and_durations_are_tagged_with_their_dtype() -> None:
    canonical = _fingerprint._canonical
    fp = _fingerprint.fingerprint
    instant = np.datetime64("2020-01-01T00:00:00.000000000")
    assert canonical(instant) == {
        "numpy": "datetime64[ns]",
        "value": 1577836800000000000,
    }
    assert fp(instant) != fp(1577836800000000000)
    assert fp(np.timedelta64(5, "ns")) not in {fp(5), fp(np.datetime64(5, "ns"))}
    durations = [np.timedelta64(5, "ns"), np.timedelta64(6, "ns")]
    assert canonical(durations) == [canonical(d) for d in durations]
    # In every unit, the unit included: 5 s and 5000 ms differ.
    day = canonical(np.datetime64("2020-01-01"))
    assert day == {"numpy": "datetime64[D]", "value": 18262}
    assert fp(np.timedelta64(5, "s")) != fp(np.timedelta64(5000, "ms"))
    # Other NumPy scalars have no Python number: an error names them.
    for x in (np.longdouble(1), np.complex128(1), np.bytes_(b"a")):
        name = type(x).__name__
        with pytest.raises(TypeError, match=f"no canonical form for numpy.{name}:"):
            fp(x)


def test_decimal_fingerprint_ignores_the_decimal_context() -> None:
    # str() of a decimal follows the context of its thread (an exponent
    # written E or e); its sign, digits and exponent do not.
    canonical = _fingerprint._canonical
    fp = _fingerprint.fingerprint
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    weights = [Decimal("1E+2"), Decimal("1E-7"), Decimal(3)]

    def fingerprints() -> tuple[str, str]:
        shortest = paths.dijkstra(g, weights, 0)  # type: ignore[arg-type]
        return fp(Decimal("1E+2")), shortest.inputs

    here = fingerprints()
    there: list[tuple[str, str]] = []

    def in_another_context() -> None:
        decimal.getcontext().capitals = 0
        there.append(fingerprints())

    thread = threading.Thread(target=in_another_context)
    thread.start()
    thread.join()
    assert there == [here]
    # Trailing zeros, signed zeros and special values stay apart.
    assert canonical(Decimal("0.10")) == {"decimal": [0, "10", -2]}
    specials = ["0.1", "0.10", "0", "-0", "Infinity", "-Infinity", "NaN", "sNaN"]
    assert len({fp(Decimal(s)) for s in specials}) == len(specials)


def test_inputs_without_canonical_form_name_their_type() -> None:
    # The computation accepts any hashable key; its fingerprint cannot.
    g = Digraph.from_arcs(3, [(0, 1), (1, 2), (0, 2)])
    r = routes.replacement_paths(g, [1, 1, 5], 0, 2, [0, 1], key=[b"a", b"b", b"c"])
    assert r.status is Status.OPTIMAL
    with pytest.raises(TypeError, match="no canonical form for bytes: supported"):
        assert r.inputs
    # A NumPy scalar without a Python counterpart: an error, not a recursion.
    with pytest.raises(TypeError, match="no canonical form for numpy.longdouble"):
        _fingerprint.fingerprint(np.longdouble(1))
    # Lists and tuples are supported, not every sequence.
    for sequence in (range(3), deque([1, 2]), array("d", [1.0])):
        name = type(sequence).__name__
        with pytest.raises(TypeError, match=f"for {name}: .* lists and tuples") as e:
            _fingerprint.fingerprint(sequence)
        assert "sequences" not in str(e.value)


@pytest.mark.parametrize(
    "values",
    [
        np.array([1, 2, 5], dtype=np.int8),
        np.array([1, 2, 5], dtype=">i4"),  # big-endian
        np.array([1, 2, 5], dtype=np.uint64),
        np.array([2**64 - 1, 3], dtype=np.uint64),  # beyond 64 signed bits
        np.array([0.5, 1.25], dtype=np.float16),
        np.array([0.1, 2.5], dtype=np.float32),
        np.array([0.5, -0.0, np.inf], dtype=">f8"),
        np.arange(6.0)[::2],  # not contiguous
        np.array([True, False]),
        np.array(["a", "bc"]),
        np.array([1.5, "x", None], dtype=object),
        np.array(["2020-01-01", "NaT"], dtype="datetime64[D]"),
        np.array([5, 6], dtype="timedelta64[s]"),
        np.array([], dtype=np.float64),
    ],
    ids=lambda values: f"{values.dtype}-{values.size}-{values.strides[0]}",
)
def test_one_dimensional_arrays_fingerprint_like_the_list_of_their_values(
    values: np.ndarray,
) -> None:
    # An array counts by its values: the fingerprint depends on them, not
    # on the container, its dtype or its byte order; NumPy's numbers count
    # as Python's.
    fp = _fingerprint.fingerprint
    assert fp(values) == fp(list(values)) == fp(tuple(values))
    if values.dtype.kind in "biufU":
        assert fp(values) == fp(values.tolist())


def test_arrays_are_hashed_from_their_bytes() -> None:
    # The values of an array of numbers are never listed one by one.
    class Unlisted(np.ndarray):
        def tolist(self) -> list[object]:  # type: ignore[override]
            raise AssertionError("listed")

    for values in (np.arange(5), np.linspace(0, 1, 5)):
        unlisted = values.view(Unlisted)
        assert _fingerprint.fingerprint(unlisted) == _fingerprint.fingerprint(
            values.tolist()
        )
    # Booleans are not ints, ints are not floats.
    fp = _fingerprint.fingerprint
    assert fp(np.array([True, False])) != fp(np.array([1, 0]))
    assert fp(np.arange(3)) != fp(np.arange(3.0))


def test_arrays_of_more_dimensions_keep_their_shape() -> None:
    canonical = _fingerprint._canonical
    fp = _fingerprint.fingerprint
    grid = np.arange(6).reshape(2, 3)
    assert canonical(grid) == {"shape": [2, 3], "values": canonical(list(range(6)))}
    assert len({fp(grid), fp(grid.reshape(3, 2)), fp(grid.ravel())}) == 3
    # The values in C order, whatever the dtype or the memory layout.
    assert fp(grid) == fp(grid.astype(np.int8)) == fp(np.asfortranarray(grid))
    assert canonical(np.array(3)) == {"shape": [], "values": canonical([3])}


@pytest.mark.parametrize(
    "values",
    [
        np.array([1j]),
        np.array([1.0], dtype=np.longdouble),
        np.array([b"a"]),
        np.zeros(2, dtype=[("a", "i4")]),
    ],
    ids=lambda values: values.dtype.type.__name__,
)
def test_arrays_without_canonical_form_are_refused(values: np.ndarray) -> None:
    # As their items are: no Python value holds them (longdouble on every
    # machine, even where it has the 8 bytes of a float).
    name = values.dtype.type.__name__
    with pytest.raises(TypeError, match=f"NumPy array of numpy.{name}: supported"):
        _fingerprint.fingerprint(values)
    with pytest.raises(TypeError, match="no canonical form"):
        _fingerprint.fingerprint(list(values))


def test_python_numbers_replace_numpy_numbers_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The entry of the methods: NumPy booleans, integers and floats become
    # the Python values of the same values, exactly; nothing else changes.
    # Typed for any object: the conversion changes the type of a NumPy number.
    number: Callable[[object], object] = _numbers.python_number
    numbers: Callable[[Any], Sequence[object]] = _numbers.python_numbers
    assert number(np.bool_(True)) is True
    assert type(number(np.uint8(3))) is int
    assert number(np.int64(2**62)) == 2**62
    tenth = number(np.float32(0.1))
    assert type(tenth) is float
    assert tenth == float(np.float32(0.1))
    kept = (
        np.longdouble(1),
        np.timedelta64(5, "s"),
        np.datetime64("2020-01-01"),
        "a",
        Fraction(1, 2),
    )
    for x in kept:
        assert number(x) is x
    # A NumPy complex number becomes a Python complex, which the methods
    # refuse as such (kept, it would compare and turn into a float).
    for z in (np.complex64(1j), np.complex128(1 + 2j)):
        assert type(number(z)) is complex
        assert number(z) == complex(z)
    assert numbers(np.array([1 + 2j])) == [1 + 2j]
    # Sequences: a copy only when a NumPy number is in it.
    ints = [1, 2]
    assert numbers(ints) is ints
    assert numbers((np.int64(1), 2.5)) == [1, 2.5]
    grid = numbers(np.array([[1, 2], [3, 4]], dtype=np.int16))
    assert grid == [[1, 2], [3, 4]]
    assert type(grid[0][0]) is int
    # Other arrays, item by item: a longdouble or a duration is kept.
    durations = np.array([5], dtype="timedelta64[s]")
    assert numbers(durations) == [durations[0]]
    assert type(numbers(np.array([1.0], dtype=np.longdouble))[0]) is np.longdouble
    objects = numbers(np.array([np.int64(1), Fraction(1, 2)], dtype=object))
    assert objects == [1, Fraction(1, 2)]
    assert type(objects[0]) is int
    # Weight vectors: rows that are arrays, or that hold NumPy numbers.
    rows: list[Any] = [np.array([1, 2]), (np.float32(0.5), 3)]
    vectors = _numbers.python_vectors(rows)
    assert vectors == ((1, 2), (0.5, 3))
    assert [type(x) for w in vectors for x in w] == [int, int, float, int]
    plain = [(1, 2.5)]
    assert _numbers.python_vectors(plain) == ((1, 2.5),)
    # Without NumPy, no NumPy number can exist: everything is kept.
    monkeypatch.delitem(sys.modules, "numpy")
    assert numbers(ints) is ints
    assert number(tenth) is tenth
    assert _numbers.python_vectors(plain) == ((1, 2.5),)
