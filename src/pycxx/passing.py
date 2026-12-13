"""What a call's numbers become on their way into the program's own functions.

C++ converts an argument to its parameter's type before the body runs: ``void Set(Float_t x)``
handed ``gRandom->Rndm()`` has that number to single precision, and ``int whole(int n)``
handed 2.7 has 2. Python hands over what it was given, so the conversion is written at the call
- where what is passed is known, and nothing is written for the ``double`` that a ``double``
parameter takes, which is nearly every argument there is.
"""

from __future__ import annotations

from .ctype import INTEGRAL, CType
from .nodes import Expr, Function, Literal

__all__ = ["needs_converting", "parameter_kinds"]


def parameter_kinds(funcs: list[Function], given: list[CType | None]) -> list[CType | None]:
    """The type of number each of the ``given`` arguments is passed as: what every one of
    ``funcs`` that could be the one called declares there, and ``None`` for anything but a
    number by value - or where two of an overload set would have it differently."""
    able = [func for func in funcs if _takes(func, given)]
    return [_agreed(able, index) for index in range(len(given))]


def _takes(func: Function, given: list[CType | None]) -> bool:
    """Could ``func`` be the one called - enough parameters, and no object for a number?"""
    params = func.params
    if len(params) < len(given) or any(one.default is None for one in params[len(given):]):
        return False
    return all(one is None or not one.scalar or param.ctype.scalar
               for param, one in zip(params, given, strict=False))  # fmt: skip


def _agreed(funcs: list[Function], index: int) -> CType | None:
    kinds = [func.params[index].ctype for func in funcs]
    if not kinds or not all(kind.scalar and not kind.reference for kind in kinds):
        return None
    return kinds[0] if len({kind.name for kind in kinds}) == 1 else None


def needs_converting(kind: CType, source: CType | None, arg: Expr) -> bool:
    """Is an argument of type ``source`` another number once it is a ``kind``?

    Of an argument whose type is not known only a ``float`` parameter's is converted, since
    any number at all has a nearest one; a whole number and a ``bool`` might be handed an
    address, which is a Python object here.
    """
    if kind.name == "float":
        return source is None or (source.scalar and source.name != "float" and source.floating)
    if source is None or not source.scalar or source.name == kind.name:
        return False
    if kind.is_bool:
        return True
    return kind.integral and (source.floating or _narrows(kind, source, arg))


def _narrows(kind: CType, source: CType, arg: Expr) -> bool:
    """Can a whole number of type ``source`` lie outside what ``kind`` holds? One written out
    that is small and not negative does not."""
    if isinstance(arg, Literal):
        return not 0 <= int(arg.value) < 1 << (INTEGRAL[kind.name] - 1)
    unsigned = kind.name.startswith("unsigned")
    if INTEGRAL[source.name] < INTEGRAL[kind.name]:
        return unsigned and not source.name.startswith("unsigned") and not source.is_bool
    return True
