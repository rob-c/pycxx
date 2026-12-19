"""``std::filesystem``: a path as the parts it is made of, and the few queries over one.

A good part of what a C++ program asks the filesystem is a path built by pieces - ``base /
name``, ``p.filename()``, ``p.extension()`` - and a few questions about it. That is what this
holds: :class:`path` keeps the text and answers those questions from it, and the free functions
-make a temporary directory, remove, exists, create directories - go to :mod:`os` and
:mod:`tempfile`. A path that is a directory has no trailing separator, as C++'s paths have none.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
from typing import Any as Any

__all__ = [
    "copy_file",
    "create_directories",
    "create_directory",
    "current_path",
    "directory_iterator",
    "exists",
    "file_size",
    "is_directory",
    "is_regular_file",
    "path",
    "remove",
    "remove_all",
    "rename",
    "temp_directory_path",
]


class path:
    """``std::filesystem::path``: text, and the parts of it a program asks for.

    ``p / "name"`` is C++'s ``operator/``: a new path with ``name`` appended, ``name`` absolute
    or the path empty giving ``name`` itself, as the operator does. ``p.string()`` and ``str(p)``
    are the text; ``filename``, ``stem``, ``extension`` and ``parent_path`` read the parts off
    it with :class:`pathlib.PurePath`'s rules, which are C++'s for a POSIX path.
    """

    #: The path as written: what the parts are read off and what ``string()`` gives back.
    text: str

    def __init__(self, text: Any = "") -> None:
        self.text = text.text if isinstance(text, path) else str(text or "")

    def string(self) -> str:
        """``p.string()``: the path as the text it was made of."""
        return self.text

    def c_str(self) -> str:
        """``p.c_str()``: the same text, which this runtime's ``str`` uses."""
        return self.text

    def empty(self) -> bool:
        return not self.text

    def _pure(self) -> pathlib.PurePath:
        return pathlib.PurePath(self.text)

    def filename(self) -> path:
        return path(self._pure().name)

    def stem(self) -> path:
        return path(self._pure().stem)

    def extension(self) -> path:
        return path(self._pure().suffix)

    def parent_path(self) -> path:
        return path(str(self._pure().parent) if self._pure().name else self.text)

    def is_absolute(self) -> bool:
        return self._pure().is_absolute()

    def replace_filename(self, other: Any) -> path:
        """``p.replace_filename(name)``: the same directory, the new name in it."""
        joined: path = self.parent_path() / other
        return joined

    def __truediv__(self, other: Any) -> path:
        other = path(other)
        if not self.text or other.is_absolute():
            return path(other.text)
        return path(self.text.rstrip("/") + "/" + other.text)

    def __iter__(self) -> Any:
        """The path's components, each a path of its own - ``/a/b/c`` is ``/``, ``a``,
        ``b``, ``c`` - which the range a ``for`` takes them in is."""
        for part in self._pure().parts:
            yield path(part)

    def begin(self) -> Any:
        """``begin()``: an iterator over the components, at the first of them - the
        object a ``++it`` steps and an ``*it`` reads a component of, which the
        explicit loop a range-for is spelled with."""
        return _PathIterator(list(self._pure().parts))

    def end(self) -> Any:
        """``end()``: the iterator past the last component, the one the loop stops at."""
        return _PathIterator(list(self._pure().parts), len(self._pure().parts))

    def __eq__(self, other: Any) -> bool:
        return self.text == (other.text if isinstance(other, path) else str(other))

    def __hash__(self) -> int:
        return hash(self.text)

    def __fspath__(self) -> str:
        return self.text

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f'<std::filesystem::path "{self.text}">'


class _PathIterator:
    """``std::filesystem::path::iterator``: a component of the path at a time - ``*it``
    the path of the component, ``++it`` on to the next, and the end one the loop stops
    at, compared by the component each is at."""

    __slots__ = ("_parts", "_at")

    def __init__(self, parts: list[str], at: int = 0) -> None:
        self._parts = parts
        self._at = at

    def __deref__(self) -> path:
        """``*it``: the component it is at, as a path of its own."""
        return path(self._parts[self._at])

    def __getattr__(self, name: str) -> Any:
        """``(*it).member`` - which the translation reads as ``it.member``, the iterator
        itself being the element it is at, as the vector's iterator is."""
        return getattr(path(self._parts[self._at]), name)

    def __iadd__(self, steps: Any) -> _PathIterator:
        """``++it``: on to the next component."""
        self._at += int(steps)
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PathIterator) and other._at == self._at

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __repr__(self) -> str:
        return f"<std::filesystem::path::iterator at {self._at} of {len(self._parts)}>"


def temp_directory_path() -> path:
    """``temp_directory_path()``: the directory temporary files go in, as this machine has it."""
    return path(tempfile.gettempdir())


def current_path() -> path:
    return path(os.getcwd())


def remove(what: Any) -> bool:
    """``remove(p)``: the file or empty directory removed; ``False`` when nothing was.

    C++ throws when the path names nothing, or names a directory with something in it; here the
    answer is the ``False`` the program would have got from asking first, since a program that
    does ask is the common case and the one this exists for.
    """
    try:
        os.remove(str(what))
    except OSError:
        return False
    return True


def exists(what: Any) -> bool:
    return os.path.exists(str(what))


def is_regular_file(what: Any) -> bool:
    return os.path.isfile(str(what))


def is_directory(what: Any) -> bool:
    return os.path.isdir(str(what))


def file_size(what: Any) -> int:
    return os.path.getsize(str(what))


def create_directories(what: Any) -> bool:
    """``create_directories(p)``: every missing directory on the way, ``True`` if any was made."""
    target = pathlib.Path(str(what))
    if target.is_dir():
        return False
    target.mkdir(parents=True, exist_ok=True)
    return True


def create_directory(what: Any) -> bool:
    """``create_directory(p)``: the one directory, no parent on the way made; ``False``
    when it is a directory already, and the file in its place raising, as C++ throws."""
    target = pathlib.Path(str(what))
    if target.is_dir():
        return False
    target.mkdir()
    return True


def remove_all(what: Any) -> int:
    """``remove_all(p)``: the file, or the directory and everything in it, gone - and how
    many files and directories that was, ``0`` when the path named nothing."""
    target = pathlib.Path(str(what))
    if not target.exists():
        return 0
    if not target.is_dir():
        os.remove(target)
        return 1
    counted = sum(len(files) + 1 for _, _, files in os.walk(target))
    shutil.rmtree(target)
    return counted


def rename(what: Any, to: Any) -> None:
    """``rename(from, to)``: the file or directory moved to its new name."""
    os.rename(str(what), str(to))


def copy_file(what: Any, to: Any) -> bool:
    """``copy_file(from, to)``: the file's contents copied - and a target that already
    exists raising, which is what C++'s ``copy_options::none`` does."""
    target = pathlib.Path(str(to))
    if target.exists():
        raise FileExistsError(f"{to} exists, which copy_file without options refuses to replace")
    shutil.copyfile(str(what), target)
    return True


class directory_entry:
    """``std::filesystem::directory_entry``: one of a directory's entries, with its path
    and the questions a program asks of one."""

    def __init__(self, where: str) -> None:
        self._where = where

    def path(self) -> path:
        """``e.path()``: the entry's path, under the directory the iteration was given."""
        return path(self._where)

    def is_directory(self) -> bool:
        return os.path.isdir(self._where)

    def is_regular_file(self) -> bool:
        return os.path.isfile(self._where)

    def __str__(self) -> str:
        return self._where


def directory_iterator(what: Any) -> list[directory_entry]:
    """``directory_iterator(d)``: the directory's entries - sorted by name, where C++
    leaves the order to the machine, so a program that prints the names is the same
    on every run and on every platform."""
    where = str(what)
    return [directory_entry(os.path.join(where, name)) for name in sorted(os.listdir(where))]
