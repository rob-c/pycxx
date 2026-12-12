"""``std::cout << p``: the address ``p`` holds, whatever the object it points at would write."""

from __future__ import annotations

import re

from pycxx import run_source, translate

PROGRAM = r"""
#include <iostream>
struct Told { int x = 3; };
std::ostream &operator<<(std::ostream &os, const Told &t) { return os << "told " << t.x; }
void report() {
   Told told;
   Told *p = &told, *none = nullptr;
   std::cout << p << "\n" << *p << "\n" << none << "\n" << told << "\n" << (p == &told) << "\n";
}
"""


def test_a_pointer_is_streamed_as_an_address_and_its_object_by_its_own_operator(capsys) -> None:
    run_source(PROGRAM, "report.cxx")
    address, *rest = capsys.readouterr().out.splitlines()
    assert re.fullmatch("0x[0-9a-f]+", address)
    assert rest == ["told 3", "0", "told 3", "1"]


def test_text_and_its_class_are_written_as_before() -> None:
    made = translate("void f(const char *s, std::string t) { std::cout << s << t; }", "f.C")
    assert "cout << s << t" in made
