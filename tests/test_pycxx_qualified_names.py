"""A class's own names, reached the qualified way - and a namespace's, after a using.

C++ answers ``Box::value_type`` from the typedef ``Box`` declares, and
``Square::argument_type`` from the base ``std::unary_function<int, int>`` gives it,
without a declaration of its own; ``_1`` after ``using namespace std::placeholders``
is ``std::placeholders::_1``. What is expected here is what clang 17 prints of the
same program compiled.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate


def printed(source: str, capsys: pytest.CaptureFixture[str]) -> str:
    run_source(source, "qualified.C")
    return capsys.readouterr().out


def test_a_struct_s_own_typedef_answers_through_its_qualified_name(capsys) -> None:
    """``Box::value_type`` is the type the typedef declared inside ``Box`` names, so a
    variable declared with it is a variable of that type - the report's own-typedef
    row, which reached for the host's ``Box`` and found nothing there."""
    source = """
    struct Box {
        typedef int value_type;
    };

    void qualified() {
        Box::value_type a = 41;
        std::cout << a + 1 << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"


def test_a_typedef_a_base_of_the_program_s_own_gives_answers_through_the_derived_class(
    capsys,
) -> None:
    """C++ looks in a class's bases for a member type before it gives up, so a class
    that derives from another of the program's answers with the base's typedef."""
    source = """
    struct Box { typedef int value_type; };
    struct Crate : Box { };

    void qualified() {
        Crate::value_type a = 41;
        std::cout << a + 1 << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"


def test_the_typedefs_unary_function_gives_answer_through_the_derived_functor(
    capsys,
) -> None:
    """``Square::argument_type`` is the first template argument of the
    ``std::unary_function<int, int>`` base, which the report's row reached for on
    the host and found missing."""
    source = """
    struct Square : std::unary_function<int, int> {
        int operator()(int x) const { return x * x; }
    };

    void qualified() {
        Square::argument_type a = 4;
        Square s;
        std::cout << s(a) << std::endl;
    }
    """
    assert printed(source, capsys) == "16\n"


def test_the_typedefs_unary_function_gives_answer_where_the_call_writes_them(
    capsys,
) -> None:
    """``Square::result_type`` names what the call returns, as the argument type
    names what it takes - both are the base's, spelled through the class."""
    source = """
    struct Square : std::unary_function<int, int> {
        int operator()(int x) const { return x * x; }
    };

    void qualified() {
        Square s;
        Square::argument_type a = 4;
        Square::result_type r = s(a);
        std::cout << r << std::endl;
    }
    """
    assert printed(source, capsys) == "16\n"


def test_the_typedefs_binary_function_gives_answer_through_the_derived_functor(
    capsys,
) -> None:
    """``Adder::first_argument_type`` and ``Adder::second_argument_type`` are the
    first two template arguments of the ``std::binary_function<int, int, int>`` base."""
    source = """
    struct Adder : std::binary_function<int, int, int> {
        int operator()(int x, int y) const { return x + y; }
    };

    void qualified() {
        Adder::first_argument_type x = 30;
        Adder::second_argument_type y = 12;
        Adder a;
        std::cout << a(x, y) << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"


def test_the_typedefs_binary_function_gives_answer_where_the_call_writes_them(
    capsys,
) -> None:
    """The binary functor's typedefs answer with the object made before them, as the
    unary's do - the report's operator-typedefs row spelled it this way."""
    source = """
    struct Adder : std::binary_function<int, int, int> {
        int operator()(int x, int y) const { return x + y; }
    };

    void qualified() {
        Adder a;
        Adder::first_argument_type x = 30;
        Adder::second_argument_type y = 12;
        std::cout << a(x, y) << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"


def test_a_placeholder_binds_after_the_using_that_names_its_namespace(capsys) -> None:
    """``_1`` after ``using namespace std::placeholders`` is ``std::placeholders::_1``,
    which binds - the report's row found the host had no ``_1`` of its own."""
    source = """
    void qualified() {
        using namespace std::placeholders;
        auto b = std::bind([](int a) { return a * 3; }, _1);
        std::cout << b(7) << std::endl;
    }
    """
    assert printed(source, capsys) == "21\n"


def test_two_placeholders_bind_after_the_using_that_names_their_namespace(
    capsys,
) -> None:
    """``_2`` binds where ``_1`` does, and each names the argument the bound call
    hands it."""
    source = """
    void qualified() {
        using namespace std::placeholders;
        auto b = std::bind([](int a, int c) { return a + c; }, _1, _2);
        std::cout << b(30, 12) << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"


def test_a_used_namespace_s_member_is_spelled_by_its_qualified_name() -> None:
    """The member a ``using namespace`` brings in is emitted under the qualified
    name, the one that binds without the using."""
    made = translate(
        "void qualified() {\n"
        "    using namespace std::placeholders;\n"
        "    auto b = std::bind([](int a) { return a; }, _1);\n"
        "    b(1);\n"
        "}\n",
        "qualified.C",
    )
    assert "std.placeholders._1" in made


def test_a_member_typedef_is_emitted_as_the_type_it_stands_for() -> None:
    """``Box::value_type`` builds a value the way the type it names does, so the
    translation says ``int`` where the C++ spelled the typedef."""
    made = translate(
        "struct Box { typedef int value_type; };\n"
        "void qualified() { Box::value_type a = 41; std::cout << a << std::endl; }\n",
        "qualified.C",
    )
    assert "= int(41)" in made
