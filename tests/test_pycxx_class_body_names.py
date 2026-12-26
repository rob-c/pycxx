"""A module-level name starting with two underscores is not private to a class.

Python mangles every identifier of the form ``__name`` that appears in a class body to
``_Class__name``. C++ does not: ``__itt_resume`` and ``__counter`` declared at file scope
and named from a member function are the free function and global the program declared,
as a compiled program calls them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program

PROGRAM = r"""
#include <cstdio>

void __itt_resume() { putchar('r'); }
int __counter = 2;

class PDFTest {
public:
   int go() { __itt_resume(); int __local = 3; return __counter + __local; }
};

int main()
{
   PDFTest test;
   printf("\n%d\n", test.go());
   return 0;
}
"""


def test_a_member_calls_a_file_scope_name_with_two_underscores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "names.cxx"
    path.write_text(PROGRAM)
    assert run_program([path], use_cache=False) == 0
    assert capsys.readouterr().out == "r\n5\n"
