# SPDX-FileCopyrightText: 2026 Miki
# SPDX-License-Identifier: BSD-3-Clause

"""Python numbers in place of NumPy numbers, at the entry of the methods.

A NumPy integer becomes the Python int of the same value, exactly; a NumPy
float (``float16``, ``float32`` or ``float64``) the Python float of the
same value, exactly; a NumPy boolean a Python boolean. The methods then
compute with Python numbers: an int sum never wraps around beyond
``2**63``, and no NumPy rule of promotion applies. A NumPy complex number
becomes the Python complex of the same value, which the methods refuse
as they refuse a Python complex: kept as it is, it would compare, and
convert to a float with a warning only. Any other object, a
``numpy.longdouble`` included (no Python float holds it), is kept as it
is, for the checks of the caller.

NumPy is looked up in ``sys.modules``: its objects cannot exist otherwise,
and the modules that need none of them stay light.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import cast

#: Kinds of the NumPy dtypes that ``tolist`` turns into Python numbers
#: exactly: booleans, signed and unsigned integers, floats; ``longdouble``
#: (code ``g``) apart, which would lose digits on the machines where it is
#: wider than a float.
_EXACT_KINDS = "biuf"


def python_number[T](x: T) -> T:
    """``x`` as a Python number when it is a NumPy boolean, integer, float
    (not ``longdouble``) or complex number; ``x`` itself otherwise."""
    np = sys.modules.get("numpy")
    if np is None or not isinstance(x, np.generic):
        return x
    if isinstance(x, np.bool_):
        return cast("T", bool(x))
    # A timedelta64 is a NumPy integer, but a duration: kept as it is.
    if isinstance(x, np.integer) and not isinstance(x, np.timedelta64):
        return cast("T", int(x))
    if isinstance(x, np.floating) and not isinstance(x, np.longdouble):
        return cast("T", float(x))
    if isinstance(x, np.complexfloating):
        return cast("T", complex(x))
    return x


def python_numbers[T](values: Sequence[T]) -> Sequence[T]:
    """``values`` with Python numbers in place of NumPy numbers.

    A NumPy array of booleans, integers or floats (not ``longdouble``)
    becomes the list of the Python numbers of the same values (nested
    lists for more dimensions); another array, the list of its items, each
    converted by :func:`python_number`. A list or a tuple that holds a
    NumPy number becomes a list; one that holds none is returned as it is,
    without a copy.
    """
    np = sys.modules.get("numpy")
    if np is None:
        return values
    if isinstance(values, np.ndarray):
        if values.dtype.kind in _EXACT_KINDS and values.dtype.char != "g":
            return cast("list[T]", values.tolist())
        return cast("list[T]", [python_number(x) for x in values])
    if any(issubclass(kind, np.generic) for kind in set(map(type, values))):
        return cast("list[T]", [python_number(x) for x in values])
    return values


def python_vectors[T](rows: Sequence[Sequence[T]]) -> tuple[tuple[T, ...], ...]:
    """``rows`` as tuples, with Python numbers in place of NumPy numbers:
    a NumPy array of two dimensions, or rows that are NumPy arrays or hold
    NumPy numbers. The rows are scanned once, not converted one by one,
    when they hold no NumPy number."""
    vectors = tuple(tuple(w) for w in python_numbers(rows))
    np = sys.modules.get("numpy")
    if np is None:
        return vectors
    kinds = {type(x) for w in vectors for x in w}
    if any(issubclass(kind, np.generic) for kind in kinds):
        return tuple(tuple(python_number(x) for x in w) for w in vectors)
    return vectors
