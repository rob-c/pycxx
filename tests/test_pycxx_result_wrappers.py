"""A library's wrapper class is built from a value, and finished when its temporary ends.

``Dialect.wrapped_values`` names the classes a value of any type builds - ROOT's
``RResult<T>``, whose constructor takes the value a function answered as readily as the error
it failed with. ``RResult<int> f() { return 42; }`` initialises one from a plain number, which
nothing in Python's ``int`` says, so the wrapper is built of the value rather than the value
standing in for it.

``Dialect.discarded`` names the classes whose value does something at the ``;`` that destroys
a temporary. A result nobody looked at throws there over the error it carries, and a
translation that let the ``;`` pass would lose the throw as surely as a lost assignment.
"""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator

import pytest

import pycxx.runtime as plain
from pycxx import Dialect, run_source, translate
from pycxx.runtime.namespace import HostNamespace


class LabResult:
    """The library's result wrapper: what a function answered, or the message it failed with."""

    def __init__(self, value: object = 0) -> None:
        self.value = value
        self.finished = 0
        MADE.append(self)

    def Inspect(self) -> object:
        return self.value

    def _destruct(self) -> None:
        self.finished += 1
        FINISHED.append(self)


#: Every wrapper the program made, and every temporary a statement of it finished.
MADE: list[LabResult] = []
FINISHED: list[LabResult] = []

LIBRARY = types.SimpleNamespace(Result=LabResult)
HOST = HostNamespace(lambda: LIBRARY)

LAB = Dialect(
    name="lab-result",
    translator="lab",
    type_namespaces=frozenset({"Lab"}),
    templates=frozenset({"Lab::Result"}),
    host="LAB",
    host_namespace="Lab",
    runtime="lab_result_runtime",
    runtime_names=frozenset(plain.__all__) | {"LAB"},
    host_object=HOST,
    call_classes=frozenset({"Lab"}),
    method_returns={("Lab", "Result"): "T"},
    wrapped_values=re.compile(r"^Lab::Result$"),
    discarded=lambda name: "_destruct" if name == "Lab::Result" else None,
)


@pytest.fixture(autouse=True)
def _lab_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    module = types.ModuleType("lab_result_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_result_runtime", module)
    MADE.clear()
    FINISHED.clear()
    yield


COUNTED = r"""
Lab::Result counted() {
   return 3;
}
"""

READ_BACK = COUNTED + r"""
int main() {
   int n = counted().Inspect();
   return n;
}
"""

DISCARDED = COUNTED + r"""
int main() {
   counted();
   return 0;
}
"""

KEPT = COUNTED + r"""
int main() {
   Lab::Result kept = counted();
   return kept.Inspect();
}
"""


def test_a_value_a_function_answers_as_a_wrapper_is_kept_in_one() -> None:
    python = translate(COUNTED, "counted.cxx", LAB)
    assert "return LAB.Result(3)" in python


def test_the_value_a_wrapper_holds_is_read_back_out_of_it() -> None:
    assert run_source(READ_BACK, "main.cxx", dialect=LAB) == 3


def test_a_temporary_nobody_looked_at_is_finished_as_its_statement_ends() -> None:
    python = translate(DISCARDED, "counted.cxx", LAB)
    assert "counted()._destruct()" in python
    assert run_source(DISCARDED, "main.cxx", dialect=LAB) == 0
    assert [made.finished for made in MADE] == [1]


def test_a_local_statement_is_no_temporary_to_finish() -> None:
    python = translate(KEPT, "counted.cxx", LAB)
    assert "kept._destruct()" not in python
    assert run_source(KEPT, "main.cxx", dialect=LAB) == 3
    assert [made.finished for made in MADE] == [0]
