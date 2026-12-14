"""Functions of programs run one after another: one overload set a name, as C++ has in one."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pycxx.execute import run_line, run_program, run_source
from pycxx.runtime.namespace import DECLARED
from pycxx.runtime.overloads import (
    declare_functions,
    forget_functions,
    overloaded_elsewhere,
    refresh_functions,
)
from pycxx.translation import translation


@pytest.fixture(autouse=True)
def session() -> Iterator[None]:
    """Each test in a session of its own: what it declares taken away after it."""
    before = dict(DECLARED)
    DECLARED.clear()
    yield
    DECLARED.clear()
    DECLARED.update(before)


def declare(source: str, file: str = "<declared>") -> dict[str, Any]:
    names: dict[str, Any] = run_source(source, file, call=False)
    return names


def test_the_arguments_choose_between_the_functions_of_two_programs() -> None:
    declare("int one() { return 1; }")
    declare("int one(int a) { return 10 + a; }")
    assert run_line("one()") == 1 and run_line("one(5)") == 15


def test_a_programs_own_calls_choose_among_the_functions_there_were_too() -> None:
    declare("int one() { return 1; }")
    source = "int one(int a) { return 10 + a; }\nint prog() { return 100 * one() + one(5); }"
    assert run_source(source, "prog.C") == 115


def test_a_function_with_the_parameters_of_an_earlier_one_takes_its_place() -> None:
    declare("int one(double x) { return 1; }\nint one(int i) { return 2; }")
    declare("double one(double y) { return 3.5; }")
    assert run_line("one(2.5)") == 3.5 and run_line("one(2)") == 2
    declare("int one(int i) { return 4; }\nint one(double y) { return 5; }")
    assert run_line("one(2.5)") == 5 and run_line("one(2)") == 4


def test_an_integers_function_is_tried_before_a_numbers_whichever_came_first() -> None:
    declare("int of(int i) { return 1; }")
    declare("int of(double x) { return 2; }")
    declare('int of(const char *text) { return 3; }')
    assert [run_line(f"of({given})") for given in ("7", "7.5", '"7"')] == [1, 2, 3]


def test_of_two_functions_the_arguments_fit_alike_the_later_is_called() -> None:
    declare("int of(short i) { return 1; }")
    declare("int of(long i) { return 2; }")
    assert run_line("of(7)") == 2


def test_a_program_is_started_by_its_own_function_however_many_share_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    declare("int start() { return 1; }")
    macro = tmp_path / "start.C"
    macro.write_text("int start(int a = 3) { return a; }\n")
    assert run_source(macro.read_text(), "start.C") == 3
    declare("int start(double x) { return 9; }")
    run_program([macro])
    assert run_line("start(1.5)") == 9


def test_a_programs_files_call_the_functions_of_one_another(tmp_path: Path) -> None:
    first, second = tmp_path / "first.cpp", tmp_path / "second.cpp"
    first.write_text("int part(int a) { return a; }\nint part(int, int);\n"
                     "int main() { return 10 * part(1, 2) + part(4); }\n")  # fmt: skip
    second.write_text("int part(int a, int b) { return a + b; }\n")
    assert run_program([first, second]) == 34


def test_main_and_a_namespaces_functions_are_in_no_set() -> None:
    declare("int main(int argc) { return 1; }\nnamespace A { int in(int a) { return 1; } }")
    declare("int main() { return 2; }\nnamespace B { int in() { return 2; } }")
    assert [type(DECLARED[name]).__name__ for name in ("main", "in_")
            if name in DECLARED] == ["function"] * 2  # fmt: skip


def test_what_is_not_kept_is_found_by_nobody_later() -> None:
    declare("int one() { return 1; }")
    own = run_source("int one(int a) { return a; }", call=False, kept=False)
    assert own["one"](4) == 4
    with pytest.raises(Exception, match="1 was given"):
        run_line("one(5)")


def test_a_set_answers_for_its_newest_function_when_asked_for_its_parameters() -> None:
    declare("double shape(double x) { return x; }")
    names = declare("double shape(double *x, double *p) { return x[0]; }")
    assert names["shape"].__name__ == "shape"
    assert list(inspect.signature(names["shape"]).parameters) == ["x", "p"]


def test_a_function_is_forgotten_with_its_file_and_others_of_its_name_are_not() -> None:
    declare("int one() { return 1; }", "a.C")
    declare("int one(int a) { return 2; }\nstruct Only { int n; };", "b.C")
    forget_functions("one", "./b.C")
    assert run_line("one()") == 1
    forget_functions("one", "a.C")
    forget_functions("Only", "b.C")
    forget_functions("never", "b.C")
    assert DECLARED.keys().isdisjoint({"one", "Only", "never"})


def test_a_program_that_goes_on_sees_what_was_defined_since() -> None:
    prompt: dict[str, Any] = {"__name__": "__cint__", "__file__": "<prompt>", "count": 3}
    made = translation("int one() { return 1; }\nint two() { return 2; }", "<prompt>")
    exec(compile(made.python, "<prompt>", "exec"), prompt)
    declare_functions(prompt, made.functions)
    assert overloaded_elsewhere(prompt) == frozenset()
    declare("int one(int a) { return 10 + a; }")
    assert overloaded_elsewhere(prompt) == {"one"}
    refresh_functions(prompt)
    assert (prompt["one"](), prompt["one"](5), prompt["two"]()) == (1, 15, 2)
    declare_functions(prompt, made.functions)  # the same functions again are nothing new
    assert run_line("one(5)") == 15
    DECLARED.pop("two")
    refresh_functions(prompt)
    assert prompt["two"]() == 2


def test_overloads_that_return_different_types_divide_as_the_one_called_returns() -> None:
    source = ("int f(int a) { return a; }\ndouble f(double x) { return x; }\n"
              "double prog() { return f(5.0) / 2 + f(5) / 2; }")  # fmt: skip
    assert run_source(source, "prog.C") == 4.5


def test_a_call_gives_the_type_of_the_functions_that_take_as_many_arguments() -> None:
    source = ("int f(int a, int b = 1) { return a; }\ndouble f() { return 5; }\n"
              "template <typename... T> int g(T... all) { return sizeof...(all); }\n"
              "double prog() {\n"
              "  return f(5) / 2 + f() / 2 + f(5, 2) / 2 + g(1, 2, 3) / 2;\n}")  # fmt: skip
    assert run_source(source, "prog.C") == 7.5


def test_each_overload_keeps_its_prototype_when_a_later_program_adds_candidates() -> None:
    from array import array

    declare("int pick(int *) { return 1; }")
    declare("int pick(double *) { return 2; } int pick(int n) { return 3; }")
    pick = DECLARED["pick"]
    assert pick(array("i", [0])) == 1
    assert pick(array("d", [0])) == 2
    assert pick(7) == 3
    assert pick.__overload__("int*")(array("i", [0])) == 1
    assert pick.__overload__("double *")(array("d", [0])) == 2
