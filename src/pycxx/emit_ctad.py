"""``std::vector v{1, 2}``: the element type a declaration leaves C++17 to deduce."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from .ctype import CType
from .nodes import Expr, InitList, Literal, VarDecl
from .program import _same_type

__all__ = ["copies", "deduced_type"]

#: The containers a braced list deduces one element type for. An ``array`` has a size too.
LISTED = ("vector", "deque", "list", "forward_list", "set", "multiset", "unordered_set", "array")

Typed = Callable[[Expr], "CType | None"]


def _last(ctype: CType) -> str:
    return ctype.name.split("::")[-1]


def _braced(decl: VarDecl) -> list[Expr]:
    """The items of ``T x{a, b}`` and of ``T x = {a, b}``; none of anything else."""
    if decl.style == "{}":
        return decl.args
    init = decl.init
    return init.items if isinstance(init, InitList) and init.ctype is None else []


def copies(ctype: CType, items: list[Expr], typeof: Typed) -> bool:
    """Is ``{v}`` a ``v`` that is such a container itself, which is copied and not held?"""
    found = typeof(items[0]) if len(items) == 1 else None
    if found is None or found.pointer or found.dims or _last(found) != _last(ctype):
        return False
    return not ctype.args or _same_type(ctype.value(), found.value())


def deduced_type(decl: VarDecl, typeof: Typed) -> CType:
    """The type declared, with the arguments C++ deduces where it was written with none.

    That is of a braced list whose items are of one type, of a container copied, or of a
    number of one value; what cannot be told here - an item some library answers - is left
    for the values to say.
    """
    ctype = decl.ctype
    if ctype.args or ctype.pointer or _last(ctype) not in LISTED:
        return ctype
    items = _braced(decl)
    given = items or decl.args
    if copies(ctype, given, typeof):
        found = typeof(given[0])
        assert found is not None
        return dataclasses.replace(ctype, args=list(found.args))
    element = _element(items, typeof) if items else _repeated(given, typeof)
    if element is None:
        return ctype
    size = [Literal(items[0].where, "int", len(items), "int")] if _last(ctype) == "array" else []
    return dataclasses.replace(ctype, args=[element, *size])


def _element(items: list[Expr], typeof: Typed) -> CType | None:
    """The one type the items of a braced list are all of."""
    kinds = [typeof(item) for item in items]
    first = kinds[0]
    if first is None:
        return None
    alike = all(kind and _same_type(kind.value(), first.value()) for kind in kinds)
    return first.value() if alike else None


def _repeated(args: list[Expr], typeof: Typed) -> CType | None:
    """The type of the value ``(n, value)`` gives ``n`` of, unless these are two iterators."""
    count = typeof(args[0]) if len(args) == 2 else None
    value = typeof(args[1]) if count is not None and count.integral else None
    return value.value() if value is not None else None
