"""C++'s overloadable operators as the methods Python calls for them.

A class's ``operator+`` is Python's ``__add__``, its ``operator()`` is
``__call__``, its ``operator double`` is ``__float__``. The same names are
used where a macro calls an operator by name, ``obj.operator()(1)`` or
``Vector::operator+(a, b)``.
"""

from __future__ import annotations

from .ctype import FLOATING as FLOATING
from .ctype import INTEGRAL as INTEGRAL
from .ctype import builtin_name as builtin_name
from .ctype import canonical as canonical

__all__ = ["DUNDERS", "python_operator", "conversion", "_dunder_of"]

#: Each operator as the method Python calls for it: with an argument, and without one.
DUNDERS = {
    "operator+": ("__add__", "__pos__"),
    "operator-": ("__sub__", "__neg__"),
    "operator*": ("__mul__", "_deref"),
    "operator/": ("__truediv__", None),
    "operator%": ("__mod__", None),
    "operator==": ("__eq__", None),
    "operator!=": ("__ne__", None),
    "operator<": ("__lt__", None),
    "operator>": ("__gt__", None),
    "operator<=": ("__le__", None),
    "operator>=": ("__ge__", None),
    "operator[]": ("__getitem__", None),
    "operator()": ("__call__", "__call__"),
    "operator+=": ("__iadd__", None),
    "operator-=": ("__isub__", None),
    "operator*=": ("__imul__", None),
    "operator/=": ("__itruediv__", None),
    "operator%=": ("__imod__", None),
    "operator&": ("__and__", None),
    "operator|": ("__or__", None),
    "operator^": ("__xor__", None),
    "operator&=": ("__iand__", None),
    "operator|=": ("__ior__", None),
    "operator^=": ("__ixor__", None),
    "operator~": (None, "__invert__"),
    "operator<<": ("__lshift__", None),
    "operator>>": ("__rshift__", None),
    "operator<<=": ("__ilshift__", None),
    "operator>>=": ("__irshift__", None),
    "operator&&": ("_land", None),
    "operator||": ("_lor", None),
    "operator!": (None, "_lnot"),
    "operator,": ("__comma__", None),
    "operator new": ("_op_new", "_op_new"),
    "operator new[]": ("_op_new_array", "_op_new_array"),
    "operator delete": ("_op_delete", "_op_delete"),
    "operator delete[]": ("_op_delete_array", "_op_delete_array"),
    "operator=": ("_assign", None),
    "operator++": ("_postinc", "_preinc"),
    "operator--": ("_postdec", "_predec"),
    "operator->": (None, "_arrow"),
    "operator bool": (None, "__bool__"),
    "operator double": (None, "__float__"),
    "operator float": (None, "__float__"),
    "operator int": (None, "__int__"),
    "operator const char*": (None, "__str__"),
    "operator char*": (None, "__str__"),
}


def python_operator(name: str) -> str:
    """The Python method for the C++ member ``name``: a dunder for an operator, else ``name``."""
    names = DUNDERS.get(name)
    if names is None:
        return name
    binary, unary = names
    return binary or unary or name


def conversion(name: str) -> str | None:
    """The method Python asks a class for in place of the C++ conversion ``name`` - an
    ``operator unsigned int``, an ``operator id_type`` of a typedef of a number - if it
    converts to a number: ``__int__`` or ``__float__``. ``operator bool`` is a
    :data:`DUNDERS` entry of its own."""
    if not name.startswith("operator ") or name in DUNDERS:
        return None
    raw = name[len("operator") :]
    if "".join(raw.split()) in ("constchar*", "char*"):
        return "__str__"
    target = canonical(builtin_name(raw.split()))
    if target in INTEGRAL and target != "bool":
        return "__int__"
    return "__float__" if target in FLOATING else None


def _dunder_of(name: str) -> str | None:
    """The dunder one C++ conversion operator's name is, the plain spellings - ``operator int``,
    ``operator bool`` - as :data:`DUNDERS` keeps them, the wider ones (``operator unsigned
    int``, a typedef's) as :func:`conversion` reads them."""
    if name in DUNDERS:
        one, other = DUNDERS[name]
        return one or other
    return conversion(name)
