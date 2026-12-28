"""A library class's operator whose result is the type of its right operand."""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator

import pytest

from pycxx import Dialect, translate
from pycxx import runtime as plain
from pycxx.runtime.namespace import HostNamespace


class LabVector:
    """The right operand: a vector a rotation can multiply."""

    def __init__(self, value: float) -> None:
        self.value = value


class LabRotation:
    """The left operand: an operator whose result keeps the vector's class."""

    def __mul__(self, vector: LabVector) -> LabVector:
        return LabVector(vector.value)


LIBRARY = types.SimpleNamespace(LabVector=LabVector, LabRotation=LabRotation)
HOST = HostNamespace(lambda: LIBRARY)

LAB = Dialect(
    name="lab-rotation",
    translator="lab-rotation",
    class_pattern=re.compile(r"^Lab[A-Z]\w*$"),
    type_namespaces=frozenset({"Lab"}),
    host="LAB",
    host_namespace="Lab",
    runtime="lab_rotation_runtime",
    runtime_names=frozenset(plain.__all__) | {"LAB"},
    host_object=HOST,
    right_result_operators=frozenset({("LabRotation", "*")}),
)


@pytest.fixture(autouse=True)
def _lab_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    module = types.ModuleType("lab_rotation_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_rotation_runtime", module)
    yield


PROGRAM = r"""
template <class V>
int first(V v) {
   return 1;
}

int trigger(LabRotation r, LabVector v) {
   return first(r * v);
}
"""


def test_a_binary_operator_keeps_its_right_operands_type() -> None:
    python = translate(PROGRAM, "rotation.cxx", LAB)
    assert "first__LabVector(" in python
