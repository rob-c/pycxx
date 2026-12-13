"""One class for each class of a program, however many of its sources include its header.

A header says what a class is and one source or another defines its methods; the linker makes
them one program. Each source is translated by itself, so each would make the class again,
with the methods it happens to define: here the first one made is the class, and what the
others define completes it. A source notes in ``_cxx_elsewhere_`` the members it writes a
stand-in for - a constructor or a static member declared and not defined in it.
"""

from __future__ import annotations

import builtins
from typing import Any

__all__ = ["completed", "one_class_each", "same_class"]

#: The note of the members a class's source only declares.
ELSEWHERE = "_cxx_elsewhere_"

#: What Python writes in every class, which is no member of the C++ one.
OWN = frozenset(
    "__module__ __qualname__ __doc__ __dict__ __weakref__ __firstlineno__ "
    "__static_attributes__".split()
)


def same_class(first: Any, second: Any) -> bool:
    """Are these the C++ class of one name and one layout, made by two sources?"""
    if not (isinstance(first, type) and isinstance(second, type)) or first is second:
        return False
    layout = vars(first).get("_cxx_layout_")
    if layout is None or first.__qualname__ != second.__qualname__:
        return False
    return bool(layout == vars(second).get("_cxx_layout_"))


def completed(first: type, second: type) -> type:
    """``first`` with the members that only ``second``'s source defines."""
    missing = set(vars(first).get(ELSEWHERE, ()))
    undefined = set(vars(second).get(ELSEWHERE, ()))
    for name, value in list(vars(second).items()):
        if name in OWN or name == ELSEWHERE or name in undefined:
            continue
        if name in missing or name not in vars(first):
            setattr(first, name, value)
            missing.discard(name)
    setattr(first, ELSEWHERE, tuple(sorted(missing)))
    return first


def one_class_each(module: dict[str, Any]) -> None:
    """Have the ``class`` statements run in ``module`` complete a class it has already,
    rather than make another: what a later source makes before it ends is of it too."""
    build = builtins.__build_class__

    def built(body: Any, name: str, *bases: Any, **keywords: Any) -> Any:
        made = build(body, name, *bases, **keywords)
        held = module.get(name)
        if held is None or not same_class(held, made):
            return made
        return completed(held, made)

    module["__builtins__"] = {**vars(builtins), "__build_class__": built}
