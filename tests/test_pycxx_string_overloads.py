"""``std::string``'s overloads as translated C++ meets them: the forms the stdlib probe measured."""

from __future__ import annotations

from pycxx import run_source


def test_at_past_the_end_raises_what_a_catch_of_out_of_range_takes(capsys) -> None:
    """``s.at(20)`` of an eleven-character string is out of range, and C++ throws
    ``std::out_of_range`` for it - which the host maps to ``IndexError`` - so the
    ``catch`` takes it and the read stops, rather than answering a character no
    C++ read is defined to give."""
    source = r"""
    #include <string>
    #include <cstdio>
    #include <stdexcept>
    void p() {
        std::string s = "hello world";
        try {
            s.at(20);
            printf("no throw\n");
        } catch (const std::out_of_range&) {
            printf("caught\n");
        }
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "caught\n"


def test_a_read_at_the_strings_end_still_answers_the_nul_a_c_loop_ends_on(capsys) -> None:
    """``operator[]`` at a string's end is the NUL C++ defines there, and a C loop over a
    ``char *`` ends on that zero: the end itself stays readable, so only a read past it
    raises, and ``while (t[i]) ++i;`` still stops where the text does."""
    source = r"""
    #include <string>
    #include <cstdio>
    void p() {
        const char* t = "hi";
        int i = 0;
        while (t[i]) ++i;
        std::string s = "hi";
        printf("%d %d\n", i, s[2]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2 0\n"


def test_npos_counts_round_the_size_t_width_as_cxx_counts_it(capsys) -> None:
    """``std::string::npos + 1`` is zero, not 2**64: a position is a ``size_t``, whose
    arithmetic wraps at 2**64, so a count that runs past the end starts again - which
    is what the probe asks of ``npos + 1`` beside a ``find`` that misses, whose answer
    is ``npos`` itself."""
    source = r"""
    #include <string>
    #include <cstdio>
    void p() {
        std::string s = "hello world";
        printf("%d %d\n", (int)(s.find("z") == std::string::npos),
               (int)(std::string::npos + 1 == 0));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 1\n"


def test_npos_wraps_over_every_operation_a_size_t_counts_with() -> None:
    """A position the runtime hands back is a ``size_t`` all the way: subtracting,
    multiplying and counting from either side of one all wrap, so a translated
    ``pos - 1`` under a ``find`` that gave ``npos`` reads the last character C++'s
    would have, not a negative index Python would have read from the end."""
    from pycxx.std.strings import npos

    assert npos - 1 == 2**64 - 2
    assert 1 - npos == 2
    assert npos * 2 == 2**64 - 2
    assert 1 + npos == 0
    assert npos + 1 - 1 == npos


def test_a_string_reached_through_a_pointer_is_changed_where_its_cell_is() -> None:
    """``p->clear()`` of a ``std::string *`` changes the string ``p`` points at, which here
    is the cell the variable it points at is kept in: the change is the cell's ``value``
    written, as ``p->size()`` reads it. Before, the statement fell through to ``p.clear()``
    - an attribute a ``Cell`` does not have - so a field pointer of a ``GetPtr<std::string>``
    could not be cleared, which is what ntuple_multi_column does to write an empty string.
    """
    source = r"""
    #include <string>
    int cleared() {
       std::string s = "abc";
       std::string *p = &s;
       p->clear();
       p->append("de");
       return (int)p->size();
    }
    """
    assert run_source(source, "cleared.cxx") == 2


def test_c_str_of_a_set_element_is_python_text() -> None:
    """A ``std::set<std::string>`` keeps its elements as mutable ``std::string`` objects, so
    ``name.c_str()`` must convert the element to a Python ``str`` rather than hand the
    wrapper to a function expecting C text - the form a translated macro passes to a host
    method that asks for ``const char *``."""
    from types import SimpleNamespace

    source = r"""
    #include <set>
    #include <string>
    void p() {
       std::set<std::string> names;
       names.insert("alpha");
       for (const auto &name : names) Check(name.c_str());
    }
    """
    seen: list[tuple[str, str]] = []
    host = SimpleNamespace(Check=lambda text: seen.append((type(text).__name__, text)))
    run_source(source, "p.C", namespace=host)
    assert seen == [("str", "alpha")]
