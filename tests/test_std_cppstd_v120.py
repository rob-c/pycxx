"""Tests for pycxx.std v1.2.0: move-only thread deepcopy and istream::getline(buf, count)."""

from __future__ import annotations

import copy

from pycxx.std.cells import Cell
from pycxx.std.istreams import istringstream
from pycxx.std.threads import thread


class _Assignable:
    def __init__(self) -> None:
        self.text = ""

    def assign(self, value: str) -> None:
        self.text = value


def test_std_thread_is_deepcopy_safe_for_container_move_assignment() -> None:
    seen: list[int] = []
    t = thread(lambda: seen.append(42))
    moved = copy.deepcopy(t)
    assert moved is t
    moved.join()
    assert seen == [42]


def test_istream_getline_into_buffer_count_and_delimiter() -> None:
    stream = istringstream("first line\nsecond,part\n")
    buf = _Assignable()
    assert stream.getline(buf, 100) is stream
    assert buf.text == "first line"
    cell = Cell("", "char*")
    assert stream.getline(cell, 7, ",") is stream
    assert cell.value == "second"
    raw = bytearray(10)
    assert stream.getline(raw, 10) is stream
    assert raw[:4] == b"part"
    assert not stream.getline(buf, 10)
