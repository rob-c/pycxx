"""``localtime`` and ``gmtime`` of whatever a program points at a time with."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pycxx.std.cells import Cell
from pycxx.std.chrono import gmtime, localtime


@pytest.mark.parametrize("pointed", [Cell(86400 * 365), [86400 * 365, 0], 86400 * 365,
                                     np.array([0, 86400 * 365])[1:]])  # fmt: skip
def test_the_time_pointed_at_is_the_first_of_those_there(pointed) -> None:
    """``&t``, an array's own name, and ``&times[1]``, which is the array from there on."""
    when = gmtime(pointed)
    assert (when.tm_year + 1900, when.tm_mon, when.tm_mday, when.tm_yday) == (1971, 0, 1, 0)
    assert localtime(pointed).tm_hour == time.localtime(86400 * 365).tm_hour


def test_a_time_that_points_nowhere_is_now() -> None:
    assert gmtime(None).tm_year + 1900 >= 2026
