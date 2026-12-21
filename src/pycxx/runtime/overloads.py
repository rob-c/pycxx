"""A session's functions: one overload set a name, whichever programs its functions are from.

C++ has one set of functions a name, and the arguments of a call choose among them; an
interpreter that runs one program after another has them in one set too. ``int one()`` typed at
its prompt and ``void one(int)`` of the program run next are both there for either to call, and
for a line run while the program is. A function with the parameters of one defined before takes
its place.

A translation says what each of its functions takes, in
:attr:`~pycxx.translation.Translation.functions`, since the Python does not:
:func:`declare_functions` puts that on the functions, and them in the sets
:data:`~.namespace.DECLARED` holds. ``main`` is in no set, as C++ lets no one overload it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import update_wrapper
from typing import Any

from pycxx.std.objects import AN_OBJECT, INTEGRAL, REAL, Overloaded

from .namespace import DECLARED

__all__ = ["Signature", "declare_functions", "forget_functions", "overloaded_elsewhere",
           "refresh_functions"]  # fmt: skip

#: What Python types each kind of argument is checked against, by the emitter's names.
KINDS: dict[str, Any] = {
    "INTEGRAL": INTEGRAL, "REAL": REAL, "str": str, "AN_OBJECT": AN_OBJECT, "None": None,
}  # fmt: skip

#: The attribute a translated function keeps its :class:`Signature` in.
SIGNATURE = "__cpp_signature__"

#: What a translation says of one function: its Python name, the fewest and the most arguments
#: it takes, the kinds of them and the types of those that are objects, and its parameters.
Note = Iterable[Any]


@dataclass(frozen=True)
class Signature:
    """What a function takes, as an :class:`~pycxx.std.objects.Overloaded` chooses by it."""

    fewest: int
    most: int
    kinds: tuple[str, ...]
    declared: tuple[str | None, ...]
    #: The parameters' types, which two functions of one set cannot both have.
    parameters: str
    #: Old library entries carry only the identity key and lack a selectable prototype.
    prototype: str | None = None
    #: Return type spelling for runtime executor hooks.
    returns: str | None = None

    def rank(self) -> tuple[int, ...]:
        """Functions of integers are tried before those of any number."""
        return tuple(int(kind != "INTEGRAL") for kind in self.kinds)

    def candidate(self, function: Callable[..., Any]) -> Any:
        kinds = tuple(KINDS[kind] for kind in self.kinds)
        return function, self.fewest, self.most, kinds, self.declared


def declare_functions(module: dict[str, Any], functions: Mapping[str, Iterable[Note]]) -> None:
    """Keep the functions a program has just defined, and give it the sets they are now in.

    A name whose functions are all known from before was not defined again, and is left as it
    is: a prompt's translation says what all its inputs defined, and only the last one's is new.
    """
    for name, notes in functions.items():
        if name in module and _signed(module, notes):
            module[name] = DECLARED[name] = joined(name, DECLARED.get(name), module[name])


def refresh_functions(module: dict[str, Any]) -> None:
    """Give a program that goes on, as a prompt's does, the sets its functions are in now:
    with those that the programs run since it last did have defined."""
    for name in [name for name, value in module.items() if functions_of(value)]:
        if functions_of(DECLARED.get(name)):
            module[name] = DECLARED[name]


def overloaded_elsewhere(module: Mapping[str, Any]) -> frozenset[str]:
    """The functions ``module`` defines that another program has an overload of."""
    return frozenset(
        name for name, value in module.items() if functions_of(value)
        and any(each.__globals__ is not module for each in functions_of(DECLARED.get(name)))
    )  # fmt: skip


def _signed(module: dict[str, Any], notes: Iterable[Note]) -> bool:
    """Say on each function what it takes; whether any of them is new."""
    fresh = False
    for python, fewest, most, kinds, declared, parameters, *extra in notes:
        function = module[python]
        if not isinstance(function, Overloaded) and not hasattr(function, SIGNATURE):
            signature = Signature(
                fewest, most, tuple(kinds), tuple(declared), parameters, *extra[:2]
            )
            setattr(function, SIGNATURE, signature)
            if signature.returns:
                function.__cpp_return__ = signature.returns
            fresh = True
    return fresh


def joined(name: str, earlier: Any, later: Any) -> Any:
    """What ``name`` is once ``later`` is defined beside ``earlier``: the functions of both,
    but for the earlier ones that a later one has the parameters of."""
    new, old = functions_of(later), functions_of(earlier)
    taken = {getattr(function, SIGNATURE).parameters for function in new}
    left = [each for each in old if getattr(each, SIGNATURE).parameters not in taken]
    return _set(name, [*new, *left])


def functions_of(value: Any) -> list[Callable[..., Any]]:
    """The functions a name stands for: one, a set's, or none that says what it takes."""
    found = [one[0] for one in value.candidates] if isinstance(value, Overloaded) else [value]
    return found if all(hasattr(each, SIGNATURE) for each in found) else []


def _set(name: str, functions: list[Callable[..., Any]]) -> Any:
    """One function as it is, and several as a set - one that is asked for its name or its
    parameters, as a library asks a function it is handed, answering as the newest, the first."""
    if len(functions) == 1:
        return functions[0]
    ordered = sorted(functions, key=lambda each: getattr(each, SIGNATURE).rank())
    prototypes = [getattr(each, SIGNATURE).prototype for each in ordered]
    signatures = tuple((text, False) for text in prototypes) if None not in prototypes else ()
    made = Overloaded(
        name, *(getattr(each, SIGNATURE).candidate(each) for each in ordered), signatures=signatures
    )
    update_wrapper(made, functions[0], updated=())
    made.__name__ = name  # the first's own may be ``f__1``
    return made


def forget_functions(name: str, file: str) -> None:
    """Take the functions the program in ``file`` defined out of the set ``name`` is - and the
    name away, if that leaves none, or if it is of no function that says what it takes."""
    left = [each for each in functions_of(DECLARED.get(name))
            if os.path.abspath(each.__globals__["__file__"]) != os.path.abspath(file)]  # fmt: skip
    if left:
        DECLARED[name] = _set(name, left)
    else:
        DECLARED.pop(name, None)
