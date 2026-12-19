"""The C library's rows: the memory writers, ``labs``, ``div`` and a path's components."""

from __future__ import annotations

from pycxx import run_source


def test_the_memory_functions_write_at_their_destination(capsys) -> None:
    """``memset``, ``memcpy`` and ``memmove`` - at a moved destination too, which C++'s
    pointer arithmetic spells and the write splices around."""
    source = r"""
    #include <cstring>
    #include <cstdio>
    void p() {
       char buf[10] = "abcdef";
       std::memset(buf, 'x', 3);
       printf("%s\n", buf);
       std::memset(buf + 2, 'y', 3);
       printf("%s\n", buf);
       std::memmove(buf + 2, buf, 4);
       printf("%s\n", buf);
       std::memcpy(buf, "xyz", 3);
       printf("%s\n", buf);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "xxxdef\nxxyyyf\nxxxxyy\nxyzxyy\n"


def test_labs_and_div_answer_as_c_does(capsys) -> None:
    """``labs`` is the absolute value; ``div`` truncates toward zero as C divides -
    ``div(-7, 2)`` is ``-3`` remainder ``-1``, not Python's floor."""
    source = r"""
    #include <cstdlib>
    #include <cstdio>
    void p() {
       printf("%ld\n", std::labs(-7L));
       std::div_t d = std::div(-7, 2);
       printf("%d %d\n", d.quot, d.rem);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "7\n-3 -1\n"


def test_a_filesystem_path_iterates_its_components(capsys) -> None:
    """``for (auto& part : path("/a/b/c"))`` walks ``/``, ``a``, ``b``, ``c`` - each a
    path of its own."""
    source = r"""
    #include <filesystem>
    #include <iostream>
    void p() {
       for (auto& part : std::filesystem::path("/a/b/c"))
          std::cout << part << " ";
       std::cout << std::endl;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "/ a b c \n"
