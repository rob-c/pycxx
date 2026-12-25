"""A dialect reader's element handed to a writable parameter, and what is written reaches the
storage the reader reads.

ROOT's ``TTreeReaderValue<T>`` is read as ``*value`` and a ``TTreeReaderArray<T>`` as
``values[i]`` or ``values.At(i)``; both answer a pointer into the branch's own entry buffer,
so ``add(*value)`` of a ``void add(int &)`` writes the entry where it lies. A cell of the
number the reader holds at the moment of the call is a copy: the callee's ``value += 7``
would reach the cell and nothing else, and the entry would stay as it was.
"""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator

import pytest

from pycxx import Dialect, run_source, translate
from pycxx import runtime as plain
from pycxx.runtime.namespace import HostNamespace

#: The entry buffer every reader of one test reads, which is what a write must land in.
ROW: list[int] = [0, 0, 0]


class Pointer:
    """One element of the buffer, by address: ``.value`` reads and writes the entry itself."""

    __slots__ = ("at",)

    def __init__(self, at: int = 0) -> None:
        self.at = at

    @property
    def value(self) -> int:
        return ROW[self.at]

    @value.setter
    def value(self, written: int) -> None:
        ROW[self.at] = written

    def __getitem__(self, index: int) -> int:
        return ROW[self.at + index]

    def __setitem__(self, index: int, written: int) -> None:
        ROW[self.at + index] = written


class _Reader:
    """A reader template: ``LabValue<T>`` is the reader of ``T``, so the name subscribes."""

    def __class_getitem__(cls, argument: object) -> type:
        del argument
        return cls


class LabValue(_Reader):
    """A value reader: ``*value`` is the element, and ``Get()`` is where it lies."""

    def Get(self) -> Pointer:
        return Pointer()


class LabArray(_Reader):
    """An array reader: ``values[i]`` and ``values.At(i)`` are elements of the one buffer."""

    def _cint_ref(self, index: int) -> Pointer:
        return Pointer(index)

    def __getitem__(self, index: int) -> int:
        return ROW[index]


LIBRARY = types.SimpleNamespace(LabValue=LabValue, LabArray=LabArray)
HOST = HostNamespace(lambda: LIBRARY)

#: A library whose two reader templates are what ``*reader`` and ``reader[i]`` read.
READERS = Dialect(
    name="lab-readers",
    class_pattern=re.compile(r"^Lab[A-Z]\w*$"),
    host="LAB",
    host_namespace="Lab",
    runtime="lab_readers",
    runtime_names=frozenset(plain.__all__),
    host_object=HOST,
    value_readers=frozenset({"LabValue"}),
    array_readers=frozenset({"LabArray"}),
)


@pytest.fixture(autouse=True)
def _lab_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The library's runtime module: plain C++'s, so a translated program can import it."""
    module = types.ModuleType("lab_readers")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_readers", module)
    ROW[:] = [0, 0, 0]
    yield


class TestReaderWriteBack:
    def test_a_value_readers_element_is_the_storage_itself(self) -> None:
        """``add(*value)`` hands ``value.Get()`` over: the pointer, not a cell of the entry
        the reader answered when the call was written."""
        source = r"""
        void add(int &value) { value += 7; }
        void f() { LabValue<int> value; add(*value); }
        """
        python = translate(source, "r.cxx", READERS)
        assert "add(value.Get())" in python
        assert "Cell(value.__deref__())" not in python
        assert "written_after(add" not in python

    def test_an_array_readers_element_is_its_reference_and_not_a_cell(self) -> None:
        """``values[i]`` and ``values.At(i)`` are the ``_cint_ref`` of the element, which
        writes the entry the reader has just read into."""
        source = r"""
        void add(int &value) { value += 7; }
        void f() { LabArray<int> values; add(values[1]); add(values.At(2)); }
        """
        python = translate(source, "r.cxx", READERS)
        assert "add(values._cint_ref(1))" in python
        assert "add(values._cint_ref(2))" in python
        assert "written_after(add" not in python

    def test_what_a_callee_writes_through_a_reader_is_the_entry(self) -> None:
        """The three writes of ``add`` land in the buffer, so a second read of it sees 7."""
        source = r"""
        void add(int &value) { value += 7; }
        void f() {
          LabValue<int> value;
          LabArray<int> values;
          add(*value);
          add(values[1]);
          add(values.At(2));
        }
        """
        run_source(source, "f.cxx", (), dialect=READERS)
        assert ROW == [7, 7, 7]

    def test_a_variable_of_the_program_is_still_a_cell_it_gives_back(self) -> None:
        """A bare local has no address Python can hand out, so it is a cell the caller writes
        back - the reader arm is for readers alone."""
        source = r"""
        void add(int &value) { value += 7; }
        int f() { int x = 1; add(x); return x; }
        """
        python = translate(source, "r.cxx", READERS)
        assert "x = Cell(1, 'int')" in python
        assert "written_after(add(" not in python
        assert run_source(source, "f.cxx", (), dialect=READERS) == 8


def test_the_reader_hooks_are_the_only_spelling_that_changed() -> None:
    """Every other writable argument keeps the cell it had: a ``*p`` of a number pointer is
    still stored back by index, since ``p[0]`` is an element and not a pointer of the
    library's."""
    source = r"""
    void bump(int &value) { value += 1; }
    void f() {
      LabValue<int> value;
      int *p = new int;
      *p = 4;
      bump(*p);
      bump(*value);
    }
    """
    python = translate(source, "r.cxx", READERS)
    assert "written_after(bump(ref_1 := Cell(p[0])), set_item(p, 0, ref_1.value))" in python
    assert "bump(value.Get())" in python
