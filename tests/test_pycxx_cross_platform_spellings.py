"""The same C++ written against libstdc++ on Linux and libc++ on this Mac translates alike.

The two libraries put the standard's classes in their own inline namespaces -
``std::__cxx11::string`` and ``std::__1::string`` - and the sources ROOT's
suite builds on Linux carry those spellings. A program that names one is the
same program as one that names the plain class, and what it runs must not
depend on which library's headers the author pasted from.
"""

from __future__ import annotations

from pycxx import run_source


def test_the_inline_namespace_spellings_name_the_same_types(capsys) -> None:
    source = r"""
    #include <string>
    void spelt() {
       std::__cxx11::string s = "abc";
       std::__cxx11::basic_string<char> t("hi");
       printf("%d %s\n", (int)s.size(), t.c_str());
    }
    """
    run_source(source, "spelt.C")
    assert capsys.readouterr().out == "3 hi\n"
