"""The state every part of the emitter shares: the program, the output, the scopes.

The emitter is one class built in layers - type inference, expressions,
calls, statements, declarations - each a module of its own; this is the
bottom layer, with the scope chain, the naming rules and the way to refuse.
"""

from __future__ import annotations

import keyword
from collections.abc import Iterator as Iterator
from contextlib import contextmanager as contextmanager
from typing import Any as Any

from .ctype import CType as CType
from .dialect import active as active
from .errors import Refusal as Refusal
from .errors import Where as Where
from .freeops import FreeOperator as FreeOperator
from .freeops import free_operators as free_operators
from .nodes import Node as Node
from .operators import python_operator as python_operator
from .program import Program as Program
from .symbols import Scope as Scope
from .symbols import Symbol as Symbol
from .symbols import python_name as python_name
from .writer import Writer as Writer

__all__ = ["EmitterBase", "Out", "P"]

#: A piece of Python and the precedence of its outermost operator.
Out = tuple[str, int]


class P:
    """Python's operator precedences, loosest first: what decides the brackets written."""

    WALRUS = 0
    TERNARY = 1
    OR = 2
    AND = 3
    NOT = 4
    COMPARE = 5
    BITOR = 6
    XOR = 7
    BITAND = 8
    SHIFT = 9
    ADD = 10
    MUL = 11
    UNARY = 12
    POWER = 13
    POSTFIX = 15
    ATOM = 16


def taken() -> frozenset[str]:
    """Names a program's own identifiers must not take, since the translation's Python uses
    them: everything the dialect's runtime exports."""
    return active().taken


class EmitterBase:
    """The emitter's shared state and its smallest helpers."""

    def __init__(self, program: Program, file: str) -> None:
        self.program = program
        self.file = file
        self.out = Writer()
        self.scope = Scope("module")
        self._counter = 0
        #: The macro's classes by name - kept apart, as a function of the same name hides one.
        self.class_symbols: dict[str, Symbol] = {}
        #: The macro's free ``operator<<(ostream&, const T&)``: ``T``, and its Python name.
        self.stream_writers: dict[str, str] = {}
        #: The macro's other operators defined outside a class, by name, with Python names.
        self.free_ops: dict[str, list[FreeOperator]] = free_operators(program)
        #: The program's functions that programs run before have more overloads of, which a call
        #: may go to and this translation does not see: what such a call returns is not known.
        self.shared: frozenset[str] = frozenset()
        #: The calls of a sine compiled together with the same angle's cosine (:mod:`.pairs`).
        self.paired: set[Node] = set()
        #: The call a loop written all at once makes for every turn, and the name of how many.
        self.vector_draw: Any = None
        self.vector_count: str | None = None
        #: The arrays standing for variables a loop written all at once drew into, meanwhile.
        self.vector_names: dict[str, str] = {}
        #: Each local made by ``auto t = std::forward_as_tuple(a, b)``, by its Python
        #: name: the Python of the declared names its cells stand for, by index, so a
        #: later ``std::get<0>(t) = v`` can give the name the value the cell took.
        self.reference_tuples: dict[str, dict[int, str]] = {}

    # -- refusing ---------------------------------------------------------------

    @staticmethod
    def refuse(why: str, node: Node | Where) -> Refusal:
        """A refusal of ``why``, placed at the C++ line of ``node``."""
        where = node if isinstance(node, Where) else node.where
        return Refusal(f"{why} is not something this translator turns into Python", where)

    # -- scopes -------------------------------------------------------------------

    @contextmanager
    def scoped(self, kind: str = "block", **extra: Any) -> Iterator[Scope]:
        outer = self.scope
        self.scope = Scope(
            kind,
            outer,
            function=extra.get("function", outer.function),
            klass=extra.get("klass", outer.klass),
        )
        try:
            yield self.scope
        finally:
            self.scope = outer

    def declare(self, name: str, kind: str, ctype: CType | None = None, **extra: Any) -> Symbol:
        """A new symbol for ``name`` here, renamed if it would shadow one of the same function's."""
        py = python_name(name, taken())
        if self.scope.visible(name) or self._clashes(py):
            py = self.fresh(py)
        symbol = Symbol(name, kind, py, ctype, **extra)
        return self.scope.add(symbol)

    def _clashes(self, py: str) -> bool:
        scope: Scope | None = self.scope
        while scope is not None and scope.kind in ("block", "function"):
            if any(s.py == py and s.kind in ("local", "param") for s in scope.symbols.values()):
                return True
            scope = scope.parent if scope.kind != "function" else None
        return False

    def fresh(self, stem: str) -> str:
        """A Python name no C++ name can have: ``stem_1``, ``stem_2``..."""
        self._counter += 1
        return f"{stem.rstrip('_')}_{self._counter}"

    def lookup(self, name: str) -> Symbol | None:
        return self.scope.lookup(name)

    # -- the library's names ---------------------------------------------------------

    @staticmethod
    def host_name(parts: list[str]) -> str:
        """A name the program did not declare, found in the host: ``std::vector`` as
        ``CXX.std.vector`` - and, with a dialect whose host is a namespace of its own, that
        namespace dropped: ``LIB::Math::X`` as ``LIB.Math.X``."""
        dialect = active()
        if len(parts) > 1:
            scoped = dialect.constants.get("::".join(parts))
            if scoped is not None:
                return scoped
        rest = parts[1:] if parts[0] == dialect.host_namespace and len(parts) > 1 else parts
        text = dialect.host
        for part in map(python_operator, rest):
            text = f"getattr({text}, {part!r})" if keyword.iskeyword(part) else f"{text}.{part}"
        return text
