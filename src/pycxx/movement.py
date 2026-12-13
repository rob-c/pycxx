"""What running a loop's body may change, the functions it calls included.

``for (int i = 0; i < n; ++i)`` is ``for i in range(0, n)`` only while ``n`` stays what it was,
and it need not be the body that changes it: a function the body calls may, or a lambda, or an
assignment to a reference to it. :class:`Movement` follows those as far as the program's own
source goes, and answers with names - of variables and of members alike - so it may say that
something changes which does not. That costs a little speed, and the other mistake an answer.

What a *library's* method does to a variable handed to it is taken from the same tables that
decide which variables live in cells. One that writes into variables it was given the addresses
of in some call before - an event read into them, one after another - is known by its name
(:attr:`~.dialect.Dialect.refilling`), and may change any variable whose address is taken.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

from .dialect import active
from .loops import _read_only
from .nodes import (
    Assign,
    Binary,
    Call,
    Expr,
    Function,
    Index,
    Lambda,
    Member,
    Name,
    New,
    Node,
    Unary,
    VarDecl,
)
from .program import walk

if TYPE_CHECKING:
    from .program import Program

__all__ = ["Movement", "POINTED", "names_in"]

#: What is written through a pointer, ``*p = 1``, which could be anything whose address is taken.
POINTED = "*"


#: What a body is said to change that calls a method refilling the variables it was given.
REFILLED = "refilled()"


class _Part(NamedTuple):
    """A body, looked over once: the names it changes, the bodies it runs, and whether it
    changes what a parameter of its own points at."""

    changes: frozenset[str]
    runs: tuple[Node, ...]
    through: bool


class Movement:
    """The names a piece of the program may change when it runs."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self._parts: dict[int, _Part] = {}
        #: The nodes looked over, held so that no other is ever given the ``id`` of one.
        self._seen: list[Node] = []
        #: What calling each variable runs, and what each reference is another name for.
        self._runnable: dict[str, list[Node]] = {}
        self._references: dict[str, set[str]] = {}
        #: The variables a library may have kept the addresses of.
        self._kept: set[str] = set()
        #: The program's functions whose names are used as values, not called: what a pointer
        #: to a function may be of.
        self._pointed: list[Node] = []
        called = {id(node.func) for node in walk(program.unit) if isinstance(node, Call)}
        for node in walk(program.unit):
            if id(node) not in called:
                self._pointed += self._callable(node)
            if isinstance(node, VarDecl):
                self._note(node)
            elif isinstance(node, Unary) and node.op == "&":
                self._kept |= _base(node.operand)

    def _note(self, decl: VarDecl) -> None:
        """What a variable's declaration says of it: what it may run, and what it names."""
        if decl.ctype.is_array or decl.ctype.name in active().refilled:
            self._kept.add(decl.name)  # an array's own name is its address
        given = [*filter(None, (decl.init, *decl.args))]
        if given:
            self._note_given(decl, given)

    def _note_given(self, decl: VarDecl, given: list[Expr]) -> None:
        made = [body for each in given for node in walk(each) for body in self._callable(node)]
        self._runnable.setdefault(decl.name, []).extend(made)
        if decl.ctype.reference:
            self._references.setdefault(decl.name, set()).update(_base(given[0]))

    def _callable(self, node: Node) -> list[Node]:
        """What a variable given ``node`` may run when it is called: a lambda, or the function
        a pointer to one is given the name of."""
        if isinstance(node, Lambda):
            return [node]
        return list(self.program.overloads(node.last)) if isinstance(node, Name) else []

    def of(self, body: Node) -> set[str]:
        """Every name running ``body`` may change."""
        found: set[str] = set()
        seen: set[int] = set()
        todo: list[Node] = [body]
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            part = self._part(node)
            found |= part.changes
            todo += part.runs
        if REFILLED in found:
            found |= self._kept
        return self._with_aliases(found)

    def _with_aliases(self, names: set[str]) -> set[str]:
        """With ``k``, where ``int &q = k`` and it is ``q`` that changes."""
        todo = list(names)
        while todo:
            for other in self._references.get(todo.pop(), set()) - names:
                names.add(other)
                todo.append(other)
        return names

    def _part(self, node: Node) -> _Part:
        found = self._parts.get(id(node))
        if found is None:
            self._seen.append(node)
            found = self._parts[id(node)] = self._looked_over(node)
        return found

    def _looked_over(self, part: Node) -> _Part:
        # A function's own variables are no one else's, whatever they are called.
        func = isinstance(part, (Function, Lambda))
        own = self.program.declared(part) if func else set()
        changes: set[str] = set()
        runs: list[Node] = []
        through = False
        for node in walk(part):
            targets = list(_targets(node))
            through = through or any(_held(each) & own for each in targets)
            changes = changes.union(_receiver(node), self._handed(node), *map(_base, targets))
            runs += self._called(node)
        return _Part(frozenset(changes - own), tuple(runs), through)

    def _writes_through(self, func: Node) -> bool:
        """Does a function change what a parameter points at? One being looked over already -
        it calls itself - is answered for by the rest of what it does."""
        if id(func) not in self._parts:
            self._parts[id(func)] = _Part(frozenset(), (), False)
            self._seen.append(func)
            self._parts[id(func)] = self._looked_over(func)
        return self._parts[id(func)].through

    def _handed(self, node: Node) -> set[str]:
        """The variables a call may change: those taken by reference, of a library's function or
        the program's, and all of them where the program's writes through what it is given."""
        args = _arguments(node)
        if any(self._writes_through(each) for each in self._called(node)):
            return set().union(*map(_base, args))
        places = self.program.reference_positions(node) if isinstance(node, Call) else ()
        return {name for at in places if at < len(args) for name in _base(args[at])}

    def _called(self, node: Node) -> list[Node]:
        """The bodies of the program's that ``node`` runs: every one of that name."""
        if isinstance(node, Call):
            func = node.func
            if isinstance(func, Member):
                return list(self.program.methods_called(func.name))
            if isinstance(func, Name):
                return [*self._runnable.get(func.last, []), *self._functions(func.last)]
            return self._pointed  # ``which()()`` and ``table[2]()``: any of them, for all it knows
        if isinstance(node, (New, VarDecl)):
            return list(self.program.methods_called(node.ctype.name))
        if isinstance(node, (Assign, Binary, Unary)):
            return self._functions(f"operator{node.op}")
        return []

    def _functions(self, name: str) -> list[Node]:
        return [*self.program.overloads(name), *self.program.methods_called(name)]


def _targets(node: Node) -> Iterator[Expr]:
    """What ``node`` itself changes: an assignment's left, what ``++`` counts, what ``&`` hands
    out and what a stream reads into."""
    if isinstance(node, Assign):
        yield node.target
    elif isinstance(node, Unary) and node.op in ("++", "--", "&"):
        yield node.operand
    elif isinstance(node, Binary) and node.op == ">>":
        yield node.right


def _receiver(node: Node) -> set[str]:
    """``v()`` for an object a method is called of that may change what its methods answer -
    and not ``v``, which is the same object still."""
    func = node.func if isinstance(node, Call) else None
    if not isinstance(func, Member) or _read_only(func.name):
        return set()
    refilled = {REFILLED} if func.name in active().refilling else set()
    return refilled | {asked(name) for name in _base(func.obj)}


def asked(name: str) -> str:
    """What an object's answers go by, where its own name is what a member's goes by."""
    return f"{name}()"


def names_in(bound: Node) -> set[str]:
    """Every name a loop's bound is made of, and what it asks of an object."""
    found: set[str] = set()
    for node in walk(bound):
        if isinstance(node, (Name, Member)):
            found |= _base(node)
        elif isinstance(node, Unary) and node.op == "*":
            found.add(POINTED)
        elif isinstance(node, Call) and isinstance(node.func, Member):
            found |= {asked(name) for name in _base(node.func.obj)}
    return found


def _base(target: Any) -> set[str]:
    """The name a target goes by: ``n`` of ``n`` and of ``s.n``, ``a`` of ``a[1]``."""
    while isinstance(target, Index):
        target = target.obj
    if isinstance(target, Name):
        return {target.last}
    if isinstance(target, Member):
        return {target.name}
    if isinstance(target, Unary) and target.op == "*":
        return {POINTED}
    return set()


def _held(target: Any) -> set[str]:
    """The variable a target is only a part of: ``s`` of ``s.n[1]``, ``p`` of ``*p`` - and
    nothing for one that is the target itself."""
    held = target
    while isinstance(held, (Index, Member, Unary)):
        held = held.operand if isinstance(held, Unary) else held.obj
    return {held.last} if isinstance(held, Name) and held is not target else set()


def _arguments(node: Node) -> list[Expr]:
    return node.args or [] if isinstance(node, (Call, New, VarDecl)) else []
