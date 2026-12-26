"""A library template's extra arguments, which C++ defaults: accepted and ignored.

C++ writes the defaults out where a compiler error names a container, so a
program copied from one - or written against a library's spelled-out types -
names them too: ``std::vector<int, std::allocator<int>>`` is the plain
``std::vector<int>`` here, and a map's comparator and allocator are no part of
what the container holds.
"""

from __future__ import annotations

from pycxx import run_source


def test_a_vector_takes_the_allocator_cxx_defaults_for_it(capsys) -> None:
    """``std::vector<int, std::allocator<int>>`` is the ``std::vector<int>`` the stand-ins
    build: the allocator is the default C++ spells out, and a program copied from
    a compiler error's spelling of the type must still translate."""
    source = r"""
    #include <vector>
    #include <memory>
    #include <cstdio>
    void p() {
      std::vector<int, std::allocator<int> > v;
      v.push_back(1); v.push_back(2);
      printf("%d %d\n", v[0], v[1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2\n"


def test_a_map_takes_the_comparator_and_allocator_cxx_defaults_for_it(capsys) -> None:
    """``std::map<int, int, std::less<int>, std::allocator<std::pair<const int, int>>>``
    is the plain ``std::map<int, int>``: neither the comparator nor the allocator
    changes what the map holds, and both are C++'s own defaults written out."""
    source = r"""
    #include <map>
    #include <functional>
    #include <utility>
    #include <memory>
    #include <cstdio>
    void p() {
      std::map<int, int, std::less<int>,
               std::allocator<std::pair<const int, int> > > m;
      m[1] = 10;
      printf("%d\n", m[1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "10\n"


def test_vector_and_map_with_spelled_out_defaults_together(capsys) -> None:
    """Both defaulted spellings in one program, as the probe wrote them: the containers
    hold what their first arguments say, whichever way the rest was written."""
    source = r"""
    #include <vector>
    #include <map>
    #include <functional>
    #include <utility>
    #include <cstdio>
    void p() {
      std::vector<int, std::allocator<int> > v;
      v.push_back(1); v.push_back(2);
      std::map<int, int, std::less<int>,
               std::allocator<std::pair<const int, int> > > m;
      m[1] = 10;
      printf("%d %d %d\n", v[0], v[1], m[1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2 10\n"


def test_a_map_accepts_a_third_comparator_template_argument(capsys) -> None:
    """``std::map<int, int, std::less<int>>`` keeps the map the stand-ins build, and the
    comparator it names still answers when the program calls it: ``std::less<int>{}``
    compares the two numbers itself."""
    source = r"""
    #include <map>
    #include <functional>
    #include <iostream>
    void p() {
        std::map<int, int, std::less<int>> m;
        m[1] = 10;
        m[2] = 20;
        std::cout << std::less<int>{}(1, 2) << " " << m.size() << std::endl;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2\n"


def test_a_vector_of_std_function_holds_the_callables(capsys) -> None:
    """``std::vector<std::function<int(int)>>`` holds callables, as a vector of function
    pointers does: the element type is the callable the engine's function machinery
    already makes, and what is pushed into the vector answers when it is called."""
    source = r"""
    #include <vector>
    #include <functional>
    #include <iostream>
    void p() {
        std::vector<std::function<int(int)>> fs;
        fs.push_back([](int x) { return x + 1; });
        fs.push_back([](int x) { return x * 10; });
        std::cout << fs[0](5) << " " << fs[1](5) << std::endl;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "6 50\n"


def test_a_default_capture_holds_a_loop_variable_from_when_the_lambda_was_made(capsys) -> None:
    """``[=]`` copies an outer loop variable at the lambda's creation, so every lambda made
    in the loop keeps its own value instead of all reading the loop variable's last one."""
    source = r"""
    #include <vector>
    #include <functional>
    #include <iostream>
    void p() {
        std::vector<std::function<int(int)>> fs;
        for (int i = 0; i < 3; ++i) { fs.push_back([=](int x) { return i + x; }); }
        std::cout << fs[0](10) << " " << fs[1](10) << " " << fs[2](10) << std::endl;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "10 11 12\n"
