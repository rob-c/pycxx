"""``std::istream_iterator``: values read with ``>>`` as a range, as C++ reads them."""

from __future__ import annotations

from pycxx import run_source
from pycxx.std import containers, istreams
from pycxx.std.containers import std


def test_a_braced_vector_of_stream_iterators_holds_the_streams_words(capsys):
    source = """
#include <sstream>
#include <string>
#include <vector>
void run() {
  std::istringstream in("alpha beta gamma");
  std::vector<std::string> words{std::istream_iterator<std::string>{in},
                                 std::istream_iterator<std::string>{}};
  for (const std::string &word : words) std::cout << word << "|";
  std::cout << words.size();
}
"""
    run_source(source, "run.C")
    assert capsys.readouterr().out.strip() == "alpha|beta|gamma|3"


def test_a_stream_iterator_reads_one_value_at_a_time_until_its_end():
    stream = istreams.istringstream("one two three")
    first = std.istream_iterator["std::string"](stream)
    end = std.istream_iterator["std::string"]()
    assert first.__deref__() == "one" and first != end
    first += 1
    assert first.__deref__() == "two"
    second = first + 1
    assert second.__deref__() == "three" and first.__deref__() == "two"
    first += 5
    assert first == end and end == end and not (first != end)
    assert (first == 3) is False


def test_a_vector_range_of_stream_iterators_keeps_number_types():
    stream = istreams.istringstream("7 8 9")
    first = std.istream_iterator["int"](stream)
    end = std.istream_iterator["int"]()
    values = std.vector["int"]([first, end])
    assert list(values) == [7, 8, 9]
    again = std.vector["int"](std.istream_iterator["int"](istreams.istringstream("4 5")),
                              std.istream_iterator["int"]())
    assert list(again) == [4, 5]
    assert containers._stream_range(3, 4) is None
