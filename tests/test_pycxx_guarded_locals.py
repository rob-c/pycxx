"""A dialect's guarded local may be nothing by the time its scope ends.

``Dialect.guards`` names the classes whose object does something as its scope ends - ROOT's
``RNTupleWriter``, a file, a stream. These are kit objects: what a library hands back may be
given up before the scope ends, ``writer = nullptr`` here as ``h.reset()`` there, so the
destructor the scope end runs must be one that a null may be handed to. C++ never has this
shape for a class held by value; it does for every smart pointer, which pycxx already writes
None-safe, and a translated ROOT program reaches it through the kit.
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


class LabSink:
    """The library's one guard: it gathers what is filled into it and lets it go at once."""

    def __init__(self) -> None:
        self.entries: list[int] = []
        self.released = False

    def Fill(self, value: int) -> None:
        self.entries.append(value)

    def _destruct(self) -> None:
        self.released = True


#: What the library's factories made, so that a test can ask whether one was let go.
RELEASED: list[LabSink] = []


def _sink() -> LabSink:
    made = LabSink()
    RELEASED.append(made)
    return made


LIBRARY = types.SimpleNamespace(Sink=_sink)
HOST = HostNamespace(lambda: LIBRARY)

LAB = Dialect(
    name="lab",
    translator="lab",
    class_pattern=re.compile(r"^Lab[A-Z]\w*$"),
    type_namespaces=frozenset({"Lab"}),
    host="LAB",
    host_namespace="Lab",
    runtime="lab_runtime",
    runtime_names=frozenset(plain.__all__) | {"LAB"},
    host_object=HOST,
    call_classes=frozenset({"Lab"}),
    method_returns={("Lab", "Sink"): "LabSink"},
    guards=frozenset({"LabSink"}),
)


@pytest.fixture(autouse=True)
def _lab_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    module = types.ModuleType("lab_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_runtime", module)
    RELEASED.clear()
    yield


GIVEN_UP = r"""
int filled() {
   auto h = Lab::Sink();
   h.Fill(1);
   h = nullptr;
   return 0;
}
"""

KEPT = r"""
int filled() {
   auto h = Lab::Sink();
   h.Fill(2);
   return 0;
}
"""


def test_a_guard_a_program_gave_up_is_no_object_to_destroy_again() -> None:
    assert run_source(GIVEN_UP, "filled.cxx", dialect=LAB) == 0
    assert [made.released for made in RELEASED] == [False]


def test_a_guard_that_still_holds_its_object_is_destroyed_at_its_scopes_end() -> None:
    assert run_source(KEPT, "filled.cxx", dialect=LAB) == 0
    assert [made.entries for made in RELEASED] == [[2]]
    assert [made.released for made in RELEASED] == [True]


def test_the_destruction_is_written_only_for_a_guard() -> None:
    python = translate(KEPT, "filled.cxx", LAB)
    assert "if h is not None: h._destruct()" in python
