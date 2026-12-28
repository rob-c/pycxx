"""``std::ostream_iterator``: values assigned through it reach the stream with a delimiter."""

from __future__ import annotations

from pycxx import run_source
from pycxx.std import streams
from pycxx.std.containers import std


def test_a_translated_ostream_iterator_is_found_through_std(capsys):
    source = """
#include <ostream>
#include <sstream>
void run() {
  std::ostringstream out;
  std::ostream_iterator<double> oi(out, ",");
  oi[0] = 1.5;
  oi[0] = 2.5;
  std::cout << out.str();
}
"""
    run_source(source, "run.C")
    assert capsys.readouterr().out.strip() == "1.5,2.5,"


def test_an_ostream_iterator_writes_each_value_and_its_delimiter():
    out = streams.ostringstream()
    writer = std.ostream_iterator["double"](out, ";")
    writer[0] = 3
    writer[0] = 4.5
    assert out.str() == "3;4.5;"
    assert writer.__deref__() is writer
    assert writer.__iadd__() is writer
    quiet = streams.ostringstream()
    none = streams.ostream_iterator(quiet)
    none[0] = "x"
    assert quiet.str() == "x"
