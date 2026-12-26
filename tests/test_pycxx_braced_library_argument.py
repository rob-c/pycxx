"""A braced list passed to a parameter of a library class is that class's constructor."""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator

import pytest

from pycxx import Dialect, run_source, translate
from pycxx import runtime as plain
from pycxx.runtime.namespace import HostNamespace


class LabBag:
    """The library's class, whose constructor takes the values of a braced list."""

    def __init__(self, *items: float) -> None:
        self.items = list(items)


LIBRARY = types.SimpleNamespace(LabBag=LabBag, total=lambda bag: sum(bag.items))
HOST = HostNamespace(lambda: LIBRARY)
DIALECT = Dialect(
    name="lab-braced-argument",
    class_pattern=re.compile(r"^Lab[A-Z]\w*$"),
    host="LAB",
    host_namespace="Lab",
    runtime="lab_braced_argument_runtime",
    runtime_names=frozenset(plain.__all__),
    host_object=HOST,
)


@pytest.fixture(autouse=True)
def _runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    module = types.ModuleType("lab_braced_argument_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_braced_argument_runtime", module)
    yield


def test_a_braced_argument_to_a_library_class_parameter_is_built_as_that_class() -> None:
    source = r"""
    double sum(const LabBag &bag) { return total(bag); }
    double run() { return sum({1.0, 2.0, 3.0}); }
    """
    python = translate(source, "run.cxx", DIALECT)
    assert "sum_(LAB.LabBag(1.0, 2.0, 3.0))" in python
    assert run_source(source, "run.cxx", (), dialect=DIALECT) == 6.0
