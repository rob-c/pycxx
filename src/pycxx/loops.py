"""The facts about loops and switches the statement emitter decides its Python by.

Can ``for (int i = a; i < b; ++i)`` be ``for i in range(a, b)``? Only if the
body never changes ``i`` or anything ``b`` is computed from. Does a
``do``-``while`` body ``continue``? Then the condition must still be tested.
Does a ``switch`` fall through from one case into the next? Then it is not
an ``if``/``elif`` chain. These questions are answered here, over the tree,
before any Python is written.
"""

from __future__ import annotations

from collections.abc import Iterator as Iterator

from .dialect import active as active
from .nodes import (
    Assign as Assign,
)
from .nodes import (
    Binary as Binary,
)
from .nodes import (
    Block as Block,
)
from .nodes import (
    Break as Break,
)
from .nodes import (
    Call as Call,
)
from .nodes import (
    Case as Case,
)
from .nodes import (
    Continue as Continue,
)
from .nodes import (
    DoWhile as DoWhile,
)
from .nodes import (
    Empty as Empty,
)
from .nodes import (
    Expr as Expr,
)
from .nodes import (
    ExprStmt as ExprStmt,
)
from .nodes import (
    For as For,
)
from .nodes import (
    Lambda as Lambda,
)
from .nodes import (
    Literal as Literal,
)
from .nodes import (
    Member as Member,
)
from .nodes import (
    Name as Name,
)
from .nodes import (
    Node as Node,
)
from .nodes import (
    RangeFor as RangeFor,
)
from .nodes import (
    Return as Return,
)
from .nodes import (
    Stmt as Stmt,
)
from .nodes import (
    Switch as Switch,
)
from .nodes import (
    Throw as Throw,
)
from .nodes import (
    Unary as Unary,
)
from .nodes import (
    While as While,
)
from .program import children as children

__all__ = [
    "jumps",
    "does_nothing",
    "assigned_names",
    "read_names",
    "stable",
    "cases",
    "ends_in_jump",
    "without_break",
    "READ_ONLY",
    "descendants",
    "is_literal_step",
    "bound_of",
]

#: Methods whose call leaves the object as it was, so a loop bound computed with them is fixed:
#: the standard containers' - and the dialect's (:attr:`~.dialect.Dialect.read_only`).
READ_ONLY = frozenset("size length empty at".split())

#: The statements a loop body is not looked into for its own ``break`` and ``continue``.
LOOPS = (For, While, DoWhile, RangeFor)


def descendants(node: Node, stop: tuple[type, ...] = ()) -> Iterator[Node]:
    """``node``'s descendants, not looking inside ``stop`` nodes or lambdas."""
    for child in children(node):
        yield child
        if not isinstance(child, (*stop, Lambda)):
            yield from descendants(child, stop)


def jumps(body: Node, kind: type, through_switch: bool = False) -> bool:
    """Does ``body`` hold a ``break`` or ``continue`` (``kind``) that jumps out of it?"""
    stop: tuple[type, ...] = LOOPS if through_switch else (*LOOPS, Switch)
    return any(isinstance(node, kind) for node in descendants(body, stop))


def does_nothing(body: Stmt) -> bool:
    """Is it ``;``, or braces with nothing more than that between them?"""
    if isinstance(body, Block):
        return all(does_nothing(each) for each in body.body)
    return isinstance(body, Empty)


def assigned_names(body: Node) -> set[str]:
    """Every plain name ``body`` assigns, increments, or takes the address of."""
    names: set[str] = set()
    for node in descendants(body, ()):
        target = None
        if isinstance(node, Assign):
            target = node.target
        elif isinstance(node, Unary) and node.op in ("++", "--", "&"):
            target = node.operand
        if isinstance(target, Name):
            names.add(target.last)
    return names


def read_names(body: Node) -> set[str]:
    """Every plain name on the right of a ``>>``, which a stream there would read into."""
    return {
        node.right.last
        for node in descendants(body, ())
        if isinstance(node, Binary) and node.op == ">>" and isinstance(node.right, Name)
    }


def _changed_receivers(body: Node) -> set[str]:
    """The objects ``body`` calls a method of that might change them."""
    found: set[str] = set()
    for node in descendants(body, ()):
        if isinstance(node, Call) and isinstance(node.func, Member):
            receiver = node.func.obj
            if isinstance(receiver, Name) and not _read_only(node.func.name):
                found.add(receiver.last)
    return found


def stable(bound: Node, body: Node) -> bool:
    """Is a loop bound worth the same every time round - so ``range`` may take it once?"""
    changed = assigned_names(body)
    receivers = _changed_receivers(body)
    for node in [bound, *descendants(bound, ())]:
        if isinstance(node, Name) and node.last in changed:
            return False
        if isinstance(node, Call) and not _stable_call(node, receivers):
            return False
    return True


def _read_only(method: str) -> bool:
    return method in READ_ONLY or method in active().read_only


def _stable_call(call: Call, receivers: set[str]) -> bool:
    func = call.func
    if not isinstance(func, Member) or not _read_only(func.name):
        return False
    return not (isinstance(func.obj, Name) and func.obj.last in receivers)


def cases(body: list[Stmt]) -> list[tuple[list[Case], list[Stmt]]]:
    """A switch body as its groups: the labels of each, and the statements after them."""
    groups: list[tuple[list[Case], list[Stmt]]] = []
    for stmt in body:
        if isinstance(stmt, Case):
            if groups and not groups[-1][1]:
                groups[-1][0].append(stmt)
            else:
                groups.append(([stmt], []))
        elif groups:
            groups[-1][1].append(stmt)
    return groups


def ends_in_jump(stmts: list[Stmt]) -> bool:
    """Does a case's statement list end by leaving - so it cannot fall into the next case?"""
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (Break, Continue, Return)):
        return True
    if isinstance(last, Block):
        return ends_in_jump(last.body)
    return isinstance(last, ExprStmt) and isinstance(last.expr, Throw)


def without_break(stmts: list[Stmt]) -> list[Stmt]:
    """A case's statements without the ``break`` ending them, even one inside a closing block."""
    if not stmts:
        return stmts
    last = stmts[-1]
    if isinstance(last, Break):
        return stmts[:-1]
    if isinstance(last, Block):
        return [*stmts[:-1], Block(last.where, without_break(last.body))]
    return stmts


def is_literal_step(node: Node, name: str) -> int | None:
    """The step of ``++i``, ``i--``, ``i += 2``: how much each time round changes ``i``."""
    if isinstance(node, Unary) and node.op in ("++", "--") and _is(node.operand, name):
        return 1 if node.op == "++" else -1
    if isinstance(node, Assign) and node.op in ("+=", "-=") and _is(node.target, name):
        return _literal_step(node)
    return None


def _literal_step(node: Assign) -> int | None:
    value = node.value
    if not isinstance(value, Literal) or value.kind != "int" or value.value <= 0:
        return None
    step = int(value.value)
    return step if node.op == "+=" else -step


def _is(node: Node, name: str) -> bool:
    return isinstance(node, Name) and node.parts == [name]


def bound_of(cond: Node, name: str) -> tuple[str, Expr] | None:
    """``i < n``: the comparison and the bound, when ``cond`` compares ``i`` with something."""
    if (
        isinstance(cond, Binary)
        and cond.op in ("<", "<=", ">", ">=", "!=")
        and _is(cond.left, name)
    ):
        return cond.op, cond.right
    return None
