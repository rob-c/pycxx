"""Loops that take numbers from one place in memory to another, which can be written all at once.

``for (int i = 0; i < n; ++i) out[k + i] = in[j + i];`` is a copy of ``n`` numbers, and with
``in[j + i] > 0 ? in[j + i] : 0`` on its right a copy with the negative ones set to zero. Over
pointers to floating-point numbers the whole range at once is the same, unless the two ranges
overlap - which only the running program knows, so the loop is written behind a test of it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .ctype import CType
from .loops import descendants
from .nodes import (
    Assign,
    Binary,
    Block,
    Expr,
    ExprStmt,
    Index,
    Literal,
    Name,
    Node,
    Stmt,
    Ternary,
)

__all__ = ["Moved", "moved"]

#: The comparisons a number may be chosen by.
COMPARISONS = frozenset(("<", ">", "<=", ">="))
#: The kinds of literal that are a number.
NUMBERS = frozenset(("int", "float"))

Typeof = Callable[[Expr], "CType | None"]


@dataclass(frozen=True)
class Moved:
    """The two pointers, what the loop's variable is added to in each subscript - ``None`` for
    nothing - and the comparison, the number compared with and the one put in where it fails."""

    target: Expr
    at: Expr | None
    source: Expr
    begin: Expr | None
    chosen: tuple[str, Expr, Expr] | None


def moved(body: Stmt, variable: str, typeof: Typeof) -> Moved | None:
    """What a loop over ``variable`` moves, if moving numbers is all it does."""
    found = _assignment(body)
    if found is None:
        return None
    value, chosen = _choice(found.value)
    target, source = (_place(one, variable) for one in (found.target, value))
    if target is None or source is None:
        return None
    held = _floating(typeof(target[0]))
    if held is None or held != _floating(typeof(source[0])):
        return None
    return Moved(*target, *source, chosen)


def _assignment(body: Stmt) -> Assign | None:
    """The one plain assignment a loop's body is."""
    stmts = body.body if isinstance(body, Block) else [body]
    if len(stmts) != 1 or not isinstance(stmts[0], ExprStmt):
        return None
    expr = stmts[0].expr
    return expr if isinstance(expr, Assign) and expr.op == "=" else None


def _choice(value: Expr) -> tuple[Expr, tuple[str, Expr, Expr] | None]:
    """``x > 0 ? x : 0`` as the ``x`` and the choice, and anything else as it is."""
    if not (isinstance(value, Ternary) and isinstance(value.cond, Binary)):
        return value, None
    test = value.cond
    if test.op not in COMPARISONS or not _same(test.left, value.yes):
        return value, None
    if not all(isinstance(one, Literal) and one.kind in NUMBERS for one in (test.right, value.no)):
        return value, None
    return value.yes, (test.op, test.right, value.no)


def _same(one: Expr, other: Expr) -> bool:
    """Are two subscripts written alike, of plain names?"""
    return _spelled(one) == _spelled(other)


def _spelled(expr: Expr) -> list[object]:
    """An expression as a list that is another's if they are written alike; a word of its own
    for whatever is no name, sum or subscript, which is like nothing."""
    return [_word(one) for one in [expr, *descendants(expr, ())]]


def _word(node: Node) -> object:
    if isinstance(node, Name):
        return node.text
    if isinstance(node, Binary):
        return node.op
    return "[]" if isinstance(node, Index) else object()


def _place(expr: Expr, variable: str) -> tuple[Expr, Expr | None] | None:
    """``p[k + i]`` as ``p`` and ``k``, if ``p`` is a plain name and ``k`` has no ``i``."""
    if not isinstance(expr, Index) or not isinstance(expr.obj, Name):
        return None
    index, begin = expr.index, None
    if isinstance(index, Binary) and index.op == "+":
        index, begin = (
            (index.left, index.right) if _is(index.left, variable) else (index.right, index.left)
        )
    if not _is(index, variable) or (begin is not None and not _plain(begin, variable)):
        return None
    return expr.obj, begin


def _is(expr: Expr, variable: str) -> bool:
    return isinstance(expr, Name) and expr.parts == [variable]


def _plain(begin: Expr, variable: str) -> bool:
    """Is this a sum or a product of names and numbers, the loop's variable not among them?"""
    return not any(
        _is(one, variable) or not isinstance(one, (Name, Literal, Binary))
        for one in [begin, *descendants(begin, ())]
        if isinstance(one, Expr)
    )


def _floating(ctype: CType | None) -> str | None:
    """``float`` or ``double``, for a pointer to one."""
    if ctype is None or ctype.pointer != 1 or ctype.dims:
        return None
    return ctype.name if ctype.name in ("float", "double") else None
