"""``e.what()`` of whatever a ``catch`` caught: a C++ exception's own, or a Python error's message.

A library a translated program calls raises Python's exceptions - a ``ValueError`` where
C++ would throw ``std::invalid_argument`` - and a ``catch`` of the C++ class takes them. They
have a message and no ``what``, so the translation asks the runtime, which answers with the
object's own ``what()`` where it has one and with the message where it has not.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate
from pycxx.runtime import CppException, what_of

#: A program that catches the standard's exceptions by several of their classes, one of its
#: own, and a value that is no exception at all.
PROGRAM = r"""
#include <cstdio>
#include <stdexcept>
struct Mine : std::exception {
   const char *what() const noexcept override { return "mine"; }
};
struct Counted { int what() const { return 7; } };
void report() {
   try { throw std::invalid_argument("bad argument"); }
   catch (const std::invalid_argument &e) { printf("%s\n", e.what()); }
   try { throw std::runtime_error("ran out"); }
   catch (const std::runtime_error &e) { printf("%s\n", e.what()); }
   try { throw std::out_of_range("past the end"); }
   catch (const std::exception &e) { printf("%s\n", e.what()); }
   try { throw Mine(); }
   catch (const std::exception &e) { printf("%s\n", e.what()); }
   Counted counted;
   printf("%d\n", counted.what() + 1);
}
"""


def test_what_is_the_message_whichever_class_the_catch_named(capsys) -> None:
    """What the same program prints compiled: each message, a class's own, and a ``what``
    that is no exception's left the number it is."""
    run_source(PROGRAM, "report.cxx")
    assert capsys.readouterr().out == "bad argument\nran out\npast the end\nmine\n8\n"


def test_a_what_is_asked_through_the_runtime_typed_or_not() -> None:
    typed = translate("void f() { try { } catch (const std::logic_error &e) { e.what(); } }", "f.C")
    assert "what_of(e)" in typed
    untyped = translate("template <class T> void f(T e) { e.what(); }", "f.C")
    assert "what_of(e)" in untyped


def test_a_what_given_arguments_or_asked_through_a_pointer_is_the_objects_own() -> None:
    source = "struct S { int what(int n) { return n; } };\nint f(S s, S *p) { return s.what(1); }"
    assert "s.what(1)" in translate(source, "f.C")
    arrow = "struct S { int what() { return 1; } };\nint f(S *p) { return p->what(); }"
    assert "what_of" not in translate(arrow, "f.C")


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (ValueError("bad argument"), "bad argument"),
        (KeyError("missing"), "missing"),
        (OSError(2, "No such file"), "[Errno 2] No such file"),
        (RuntimeError(), ""),
        (CppException(7), "7"),
        ("no exception at all", "no exception at all"),
    ],
)
def test_the_runtime_answers_with_the_objects_own_or_with_pythons_message(
    error: object, said: str
) -> None:
    assert what_of(error) == said
