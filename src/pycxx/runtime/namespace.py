"""The host: where a translation finds every name it did not declare, looked up late.

A translation spells each name the program uses without declaring it as an
attribute of one object, the dialect's host - ``CXX.std.vector`` for plain
C++. A :class:`HostNamespace` is that object. It asks for the namespace it
looks names up in the first time one is wanted - so a translation can be
imported, read and kept without the library loading - or uses whatever
namespace :meth:`HostNamespace.bind` was handed, which is how a test runs a
program against a small namespace of its own. ``std`` is the standard
library's containers, from :mod:`xrdroot.cppstd.containers` unless the host
is given another, and ``testing`` is GoogleTest's.

What the programs run so far declared at their top is kept in
:data:`DECLARED`, as an interpreter keeps it, so that a line run later finds
a function or class an earlier program defined.
"""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable as Callable
from collections.abc import Iterator as Iterator
from collections.abc import Mapping as Mapping
from contextlib import contextmanager as contextmanager
from typing import Any as Any

from ..errors import Unsupported

__all__ = [
    "HostNamespace",
    "CXX",
    "DECLARED",
    "REFUSED",
    "open_namespace",
    "refused_by",
    "use_namespace",
    "namespace_member",
]

#: What a library's namespace answers a name it has not got with: this runtime's
#: :class:`~pycxx.errors.Unsupported`, and whatever kind the library's own layer registers
#: with :func:`refused_by`. A namespace that refuses a name, as :mod:`xrdroot.pyroot`'s
#: ``ROOT::Experimental`` does, names the part of the library it is missing - an answer
#: about *that* namespace. It is not the answer to whether another namespace has the
#: name, so a search for one goes on past it and a name nothing has is refused with it.
REFUSED: list[type[BaseException]] = [Unsupported]


def refused_by(kind: type[BaseException]) -> None:
    """A library layer's refusal of a name its namespace has not got: caught as
    :data:`REFUSED` and raised again only if no namespace has the name."""
    if kind not in REFUSED:
        REFUSED.append(kind)

#: What the programs run so far declared at their top - functions and classes - by name, as
#: an interpreter keeps them: a line run later finds them.
DECLARED: dict[str, Any] = {}

#: An empty namespace: what a host with no library of its own looks names up in.
EMPTY = types.ModuleType("<host>")


def _empty() -> Any:
    return EMPTY


def _standard() -> Any:
    """The standard library's ``std``: its containers and the rest of :mod:`xrdroot.cppstd`."""
    from pycxx.std.containers import std

    return std


def _testing() -> Any:
    """GoogleTest's ``testing``, which a unit test is written against."""
    from .gtest import testing

    return testing


class HostNamespace:
    """A namespace looked up late: bound to a module or to any object with attributes.

    ``default`` gives the namespace looked in when nothing is bound - an empty
    one unless given; ``used`` names the namespaces in it whose names a program
    uses unqualified, looked in when the namespace itself has no such name;
    ``provided`` gives more names the runtime itself provides; ``std`` gives
    the namespace that is the standard library.
    """

    def __init__(
        self,
        default: Callable[[], Any] = _empty,
        used: tuple[str, ...] = (),
        provided: Mapping[str, Callable[[], Any]] | None = None,
        std: Callable[[], Any] = _standard,
    ) -> None:
        self._bound: list[Any] = []
        #: The classes and modules found through a used namespace, by namespace and name.
        self._resolved: dict[tuple[int, str], Any] = {}
        self._default = default
        self._namespaces = used
        self._provided = {"testing": _testing, **(provided or {})}
        self._std = std

    def namespace(self) -> Any:
        """What names are looked up in now: the innermost :meth:`bind`, else the default."""
        if self._bound:
            return self._bound[-1]
        return self._default()

    @contextmanager
    def bind(self, namespace: Any) -> Iterator[Any]:
        """Look names up in ``namespace`` until the ``with`` block ends."""
        self._bound.append(namespace)
        try:
            yield namespace
        finally:
            self._bound.pop()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        namespace = self.namespace()
        found = self._resolved.get((id(namespace), name))
        if found is not None:
            return found
        try:
            return getattr(namespace, name)
        except AttributeError:
            if name != "std":
                return self._used(namespace, name)
            # ``std`` is what a translated loop asks for most - ``std::abs`` per element -
            # so it is remembered like :meth:`_used` remembers its finds: not looking it
            # up again spares the namespace's own search, per turn, inside the loop.
            module = self._std()
            self._resolved[(id(namespace), name)] = module
            return module

    def use(self, dotted: str) -> None:
        """``using namespace A::B;`` of a program: ``A.B`` looked in from now on, and before
        the namespaces it did not name. Two it did name cannot both have the name it uses,
        which would be ambiguous in C++, but one of the host's own choosing may."""
        others = tuple(used for used in self._namespaces if used != dotted)
        if self._namespaces != (dotted, *others):
            object.__setattr__(self, "_namespaces", (dotted, *others))
            self._resolved.clear()

    def _used(self, namespace: Any, name: str) -> Any:
        """``name`` from a used namespace, declared or provided - or the refusal the
        namespace's own lookup gave.

        Anything callable found in a used namespace is remembered, since the
        search before it is what a program's inner loop would otherwise do at
        every call; the finds are stable members of the library's own modules.
        What a program declares is not remembered, since the next program may
        declare it again.
        """
        found, refused = self._looked_in(namespace, name)
        if found is not None:
            if inspect.ismodule(found) or callable(found):
                self._resolved[(id(namespace), name)] = found
            return found
        if name in DECLARED:
            return DECLARED[name]
        if name in self._provided:  # remembered: every assertion of a test looks it up
            provided = self._provided[name]()
            self._resolved[(id(namespace), name)] = provided
            # What the runtime provides is the same whichever namespace the program is in,
            # so it is held as the host's own name: ``ROOT.testing`` of an assertion inside
            # a loop is then a dictionary lookup and not this method at all.
            self.__dict__.setdefault(name, provided)
            return provided
        if refused is not None:  # nothing has it: the namespace that knew says why
            raise refused
        return getattr(namespace, name)

    def _looked_in(self, namespace: Any, name: str) -> tuple[Any, BaseException | None]:
        """``name`` from the first used namespace that has it. One that refuses a name it has
        not, saying why, does not keep it from the next: its refusal is given back beside it,
        for when none of them has the name."""
        refused: BaseException | None = None
        for used in self._namespaces:
            try:
                found = getattr(_member(namespace, used), name, None)
            except (NotImplementedError, *REFUSED) as why:
                refused = refused or why
                continue
            if found is not None:
                return found, refused
        return None, refused

    def __setattr__(self, name: str, value: Any) -> None:
        """``g = v``: a program assigning one of the library's globals - or, for a global
        that stands for something else, such as the current directory, telling it what to
        stand for now through its ``__assign__``."""
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        namespace = self.namespace()
        held = getattr(namespace, name, None)
        assign = getattr(type(held), "__assign__", None)
        if assign is not None:
            assign(held, value)
            return
        setattr(namespace, name, value)

    def __repr__(self) -> str:
        return "<the host: the names a translated program did not declare>"


def open_namespace(host: Any, path: str) -> None:
    """``namespace Lib { namespace A { ... } }``: the host has ``A`` from here on.

    A program may open a namespace of its own inside the host's, whose variables are then
    read and written as ``Lib.A.x``. One the library has already is left as it is.
    """
    at = host.namespace() if isinstance(host, HostNamespace) else host
    for name in path.split("."):
        try:
            at = getattr(at, name)
        except AttributeError:
            made = types.SimpleNamespace()
            setattr(at, name, made)
            at = made


def use_namespace(host: Any, dotted: str) -> None:
    """What a translation's ``using namespace A::B;`` runs: the host looks in ``A.B`` too."""
    if isinstance(host, HostNamespace):
        host.use(dotted)


_MISSING = object()


def namespace_member(host: Any, path: str, name: str) -> Any:
    """A name a source used unqualified inside namespace ``path``, as C++'s lookup finds it.

    A declaration an earlier ``ProcessLine`` kept in that namespace lives in the interpreter's
    namespace object (``DECLARED["ns"]``, reached as ``host.ns``), never as a flat host name;
    a library name the source did not declare is the host's own (``gROOT``, ``cout``), and a
    namespace object that does not exist yet falls back to the host too."""
    space = host
    for part in path.split("."):
        space = getattr(space, part, _MISSING)
        if space is _MISSING:
            return getattr(host, name)
    found = getattr(space, name, _MISSING)
    return getattr(host, name) if found is _MISSING else found


def _member(namespace: Any, dotted: str) -> Any:
    """``A.B`` of a namespace: each name in turn, or ``None`` where one is missing."""
    for name in dotted.split("."):
        namespace = getattr(namespace, name, None)
    return namespace


#: The host of plain C++: the standard library, GoogleTest, and what programs declared.
CXX = HostNamespace()
