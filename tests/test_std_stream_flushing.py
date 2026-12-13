"""What ``std::endl`` and ``flush`` do beyond the text: hand on what was written.

A program's line ended by ``"\\n"`` may wait in the buffer it was written to, and one ended by
``std::endl`` may not - which shows as soon as something else writes to the same place.
"""

from __future__ import annotations

import io
import sys

import pytest

from pycxx.std import containers, streams


class Counted(io.StringIO):
    """A text file that counts how often it was told to flush."""

    flushed = 0

    def flush(self) -> None:
        self.flushed += 1


def test_a_line_ended_by_endl_is_flushed_and_one_ended_by_a_newline_is_not() -> None:
    target = Counted()
    stream = streams.ostream(target)
    stream << "a" << "\n"
    assert target.flushed == 0
    stream << 1.5 << streams.endl
    assert (target.getvalue(), target.flushed) == ("a\n1.5\n", 1)


def test_flush_is_a_manipulator_and_a_method() -> None:
    target = Counted()
    stream = streams.ostream(target)
    stream << "a" << streams.flush
    assert stream.flush() is stream
    assert (target.getvalue(), target.flushed) == ("a", 2)


def test_a_string_stream_has_nothing_to_flush() -> None:
    stream = streams.ostringstream()
    stream << "a" << streams.endl << streams.flush
    assert stream.str() == "a\n"


def test_the_namespace_s_streams_are_the_ones_a_translated_program_writes_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = Counted()
    monkeypatch.setattr(sys, "stdout", said)
    std = containers._Namespace()
    std.cout << 0.1 + 0.2 << std.endl
    std.cout.write("as it is\n")
    assert (said.getvalue(), said.flushed) == ("0.3\nas it is\n", 1)
    assert [repr(one) for one in (std.cout, std.cerr, streams.ostringstream())] == [
        "<std::cout>", "<std::cerr>", "<std::ostream>"]  # fmt: skip
