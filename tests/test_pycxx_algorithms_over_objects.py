"""The standard algorithms given the program's own function objects."""

from __future__ import annotations

from pycxx import run_source

HEADERS = "#include <algorithm>\n#include <cstdio>\n#include <vector>\n"


def test_for_each_hands_a_functor_taking_its_element_by_value_the_element(capsys) -> None:
    """``operator()(Base *b)`` asks what the element is, so it is given the element itself
    and not a reference to the place it is kept at, which is of no class."""
    run_source(
        HEADERS
        + """
        struct Base { virtual ~Base() {} };
        struct Named : Base { int n; Named(int v) : n(v) {} };
        struct Show {
            void operator()(Base *b) {
                if (Named *it = dynamic_cast<Named *>(b)) printf("%d ", it->n);
            }
        };
        void functor() {
            std::vector<Base *> held{new Named(3), new Base(), new Named(5)};
            std::for_each(held.begin(), held.end(), Show());
            Show again;
            std::for_each(held.begin(), held.end(), again);
        }
        """,
        "functor.C",
    )
    assert capsys.readouterr().out.strip() == "3 5 3 5"


def test_for_each_hands_a_functor_that_writes_its_element_a_reference(capsys) -> None:
    run_source(
        HEADERS
        + """
        struct Double { void operator()(int &x) { x *= 2; } };
        void writer() {
            std::vector<int> v{1, 2, 3};
            std::for_each(v.begin(), v.end(), Double());
            printf("%d %d %d\\n", v[0], v[1], v[2]);
        }
        """,
        "writer.C",
    )
    assert capsys.readouterr().out.split() == ["2", "4", "6"]
