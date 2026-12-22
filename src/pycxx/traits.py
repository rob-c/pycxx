"""``<type_traits>`` asked of types that are known: ``std::is_same_v<T, int>`` as a constant.

In an instance of a template every type is known, and so is every trait of
one; the translation writes ``True`` or ``False`` where C++ has the trait,
and ``if constexpr`` keeps only the branch the constant chooses - the other
is not even instantiated in C++, and need not make sense for these types.

A type an alias of the standard's stands for is the type it stands for, by
either spelling C++ gives it - ``std::remove_const_t<const int>`` and
``typename std::remove_const<const int>::type`` - so a trait asked of one is
answered through the alias, as C++ answers before the trait ever sees the
spelling. A standard type answers for its constant members too:
``std::integral_constant<int, 2>::value`` and ``std::ratio<2, 4>::num`` are
constants a template's arguments give, which the translation writes as the
numbers they are.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from dataclasses import replace as replace
from math import gcd as gcd
from typing import Any as Any

from .ctype import FLOATING as FLOATING
from .ctype import INTEGRAL as INTEGRAL
from .ctype import CType as CType
from .errors import Where as Where
from .nodes import Name as Name

__all__ = ["trait", "is_trait"]


def _unsigned(ctype: CType) -> bool:
    return ctype.integral and (ctype.name.startswith("unsigned") or ctype.name == "bool")


def _plain(ctype: CType) -> bool:
    return not (ctype.pointer or ctype.dims or ctype.reference)


def _number(ctype: CType) -> bool:
    """A number held by value - not an enum, which is no arithmetic type, though held as one."""
    return _plain(ctype) and ctype.enum is None and ctype.arithmetic


def _class(ctype: CType, program: Any) -> bool | None:
    """A class of the program's - not a number or pointer - or unknown: a library's."""
    if not _plain(ctype) or ctype.arithmetic or ctype.enum is not None or ctype.is_void:
        return False
    return True if ctype.name in program.classes or ctype.is_string else None


def _enum(ctype: CType, program: Any) -> bool | None:
    """An enum of the program's, or unknown: a library's name may be one."""
    if ctype.enum is not None:
        return _plain(ctype)
    return False if _class(ctype, program) is not None else None


#: Each one-type trait, by name, as a test of the type: ``None`` when it cannot tell.
UNARY: dict[str, Callable[[CType, Any], bool | None]] = {
    "is_floating_point": lambda c, p: _number(c) and c.name in FLOATING,
    "is_integral": lambda c, p: _number(c) and c.name in INTEGRAL,
    "is_arithmetic": lambda c, p: _number(c),
    "is_signed": lambda c, p: _number(c) and (c.floating or not _unsigned(c)),
    "is_unsigned": lambda c, p: _number(c) and _unsigned(c),
    "is_pointer": lambda c, p: c.is_pointer and not c.reference,
    "is_reference": lambda c, p: c.reference,
    "is_lvalue_reference": lambda c, p: c.reference,
    "is_array": lambda c, p: bool(c.dims) and not c.reference,
    "is_const": lambda c, p: c.const and not c.pointer and not c.reference,
    "is_void": lambda c, p: c.is_void,
    "is_enum": _enum,
    "is_class": _class,
    "is_fundamental": lambda c, p: _number(c) or (_plain(c) and c.name in ("void", "nullptr_t")),
    "is_scalar": lambda c, p: not c.reference and not c.dims and (c.arithmetic or c.pointer > 0),
    #: A copy of a number or a pointer is `noexcept`; of a library's class nothing is
    #: known here, so it answers as C++'s own default does - not nothrow.
    "is_nothrow_copy_constructible": lambda c, p: (
        True if c.arithmetic or c.pointer > 0 or c.is_void else False
    ),
}


def _spelling(ctype: CType) -> tuple[Any, ...]:
    """What makes two types one type: their name, arguments, and every qualifier."""
    args = tuple(_spelling(arg) if isinstance(arg, CType) else repr(arg) for arg in ctype.args)
    shape = (ctype.pointer, ctype.reference, ctype.const, tuple(map(str, ctype.dims)))
    return ctype.enum or ctype.name, args, shape


def _derives(derived: CType, base: CType, program: Any) -> bool:
    """``std::is_base_of<B, D>``: ``D`` is ``B``, or a class of the program's derived from it."""
    if derived.name == base.name:
        return derived.name in program.classes
    info = program.classes.get(derived.name)
    bases = [parent.ctype for parent in info.decl.bases] if info is not None else []
    return any(_derives(parent, base, program) for parent in bases)


#: Each two-type trait, by name.
BINARY: dict[str, Callable[[CType, CType, Any], bool]] = {
    "is_same": lambda one, other, p: _spelling(one) == _spelling(other),
    "is_base_of": lambda base, derived, p: _derives(derived, base, p),
}

# -- the types the aliases stand for ------------------------------------------


def aliased(ctype: Any) -> bool:
    """Is this type one the standard's aliases spell - ``std::conditional_t<C, A, B>``,
    ``std::remove_const_t<T>`` - whose declaration declares the type it stands for?"""
    return isinstance(ctype, CType) and _alias_name(ctype) in ALIASES


def resolved(ctype: Any, program: Any = None) -> Any:
    """The type a type alias of the standard's stands for, at any depth of ``ctype`` -
    or ``ctype`` itself when no alias names it.

    A trait is asked of a type as a template spelled it, and C++ had answered
    through the alias before the trait ever saw the type; a translation that
    compares what the types are has to look through the spellings too, or
    ``is_same_v<std::remove_const_t<const int>, int>`` - one type, twice -
    answers as two. ``program`` is what a condition of a trait's is asked of,
    which only ``std::is_base_of`` needs.
    """
    if not isinstance(ctype, CType):
        return ctype
    inner = [resolved(arg, program) for arg in ctype.args]
    scoped = [resolved(arg, program) for arg in ctype.scope_args]
    made = replace(ctype, args=inner) if inner else ctype
    rule = ALIASES.get(_alias_name(made))
    if rule is None:
        return made
    return rule(scoped if made.name.endswith("::type") else inner, program)


def _alias_name(ctype: CType) -> str:
    """The alias a type's name asks for - ``std::remove_const_t`` and the nested
    ``std::remove_const<..>::type`` both name ``remove_const`` - or nothing: a name
    another library qualifies in a namespace of its own is not the standard's, however
    it is spelled, and an inline namespace (``std::__1::``) is part of ``std``'s.
    """
    name = ctype.name[: -len("::type")] if ctype.name.endswith("::type") else ctype.name
    if "::" in name and not name.startswith("std::"):
        return ""
    tail = name.rsplit("::", 1)[-1]
    return tail[: -len("_t")] if tail.endswith("_t") else tail


def _without_const(arg: Any) -> Any:
    """``remove_const_t<T>``: ``T``, whose top-level ``const`` is not part of the type.
    The ``const`` a pointer's pointee or an array's elements have is part of the
    type the alias was given, and stays.
    """
    if not isinstance(arg, CType):
        return None
    return arg if arg.pointer else replace(arg, const=False)


def _without_reference(arg: Any) -> Any:
    """``remove_reference_t<T>``: ``T``, which a reference to a type is not.

    ``decay_t`` strips the reference first, as a by-value copy has no reference to
    give - and no top-level ``const``, which the copy is free to write.
    """
    if not isinstance(arg, CType):
        return None
    return replace(arg, reference=False) if arg.reference else arg


def _decayed(arg: Any) -> Any:
    """``decay_t<T>``: what a function's argument keeps of ``T`` - the reference and
    the ``const`` gone, an array the pointer to what it holds.
    """
    plain = _without_reference(arg)
    if not isinstance(plain, CType):
        return None
    if plain.dims:
        return replace(plain, pointer=plain.pointer + 1, dims=[])
    return _without_const(plain)


def _underlying(args: list[Any], program: Any = None) -> Any:
    """``underlying_type_t<E>``: the integer type an enum of the program's is held in.

    C++ makes that the type written after the enum's ``:``, and ``int`` where none is
    written - which is also the type this engine gives an enum's values, so the range
    a program asks of the underlying type is the range of the values it takes. An
    ``E`` that is no enum, or an enum whose declaration is not at hand, is not guessed
    at: ``underlying_type`` of anything else is ill-formed in C++.
    """
    if len(args) != 1 or not isinstance(args[0], CType):
        return None
    arg = args[0]
    if arg.enum is None or arg.pointer or arg.dims or arg.reference:
        return None
    decl = program.enums.get(arg.enum) if program is not None else None
    if decl is None:
        return None
    return CType(decl.underlying.name) if decl.underlying is not None else CType("int")


def _chosen(args: list[Any], program: Any = None) -> Any:
    """``conditional_t<C, A, B>``: ``A`` when the constant condition ``C`` is true,
    ``B`` when it is not - a condition that is not a constant this engine can read
    names a type this engine cannot say.
    """
    if len(args) != 3:
        return None
    condition = _constant(args[0], program)
    if condition is None:
        return None
    return args[1] if condition else args[2]


#: ``make_unsigned_t<T>``: the unsigned type of ``T``'s width, as libc++ spells them - a
#: ``char`` has no signedness of its own, and libc++ makes its unsigned type the plain one.
UNSIGNED_OF: dict[str, str] = {
    "char": "unsigned char", "signed char": "unsigned char", "unsigned char": "unsigned char",
    "short": "unsigned short", "unsigned short": "unsigned short",
    "int": "unsigned int", "unsigned int": "unsigned int",
    "long": "unsigned long", "unsigned long": "unsigned long",
    "long long": "unsigned long long", "unsigned long long": "unsigned long long",
}  # fmt: skip

#: ``make_signed_t<T>``: the signed type of ``T``'s width, ``char``'s being ``signed char``.
SIGNED_OF: dict[str, str] = {
    "char": "signed char", "signed char": "signed char", "unsigned char": "signed char",
    "short": "short", "unsigned short": "short",
    "int": "int", "unsigned int": "int",
    "long": "long", "unsigned long": "long",
    "long long": "long long", "unsigned long long": "long long",
}  # fmt: skip


def _resigned(args: list[Any], unsigned: bool) -> Any:
    """``make_unsigned_t<T>`` and ``make_signed_t<T>``: the type of ``T``'s width of the
    signedness asked for, which is ``T`` itself where it has that one already.

    ``sizeof`` of such an alias is the width it was made from, which is what a header
    converting a packed column by the width of its own template parameter asks - ROOT's
    ``RColumnElement.hxx`` writes ``sizeof(std::make_unsigned_t<T>)`` - and a type that is
    no integer of this platform's, ``bool`` as much as a class, is not guessed at.
    """
    if len(args) != 1 or not isinstance(args[0], CType):
        return None
    plain = args[0]
    if plain.pointer or plain.dims or plain.reference or plain.is_bool:
        return None
    other = (UNSIGNED_OF if unsigned else SIGNED_OF).get(plain.name)
    if other is None:
        return None
    return plain if other == plain.name else CType(other, written=plain.written)


def _constant(arg: Any, program: Any = None) -> Any:
    """The constant a template argument is, or ``None`` when this engine cannot read it.

    A trait's constant is written two ways in C++ and read two ways by the parser:
    ``std::is_same<T, U>::value`` and ``is_same_v<T, U>`` are a name, and inside a template
    argument list the first is read as a type-id whose last part is ``value`` with the types
    it is asked of beside it - which is the same trait, asked of the same types.
    """
    if isinstance(arg, CType):
        return _trait_of_type(arg, program)
    if isinstance(arg, Name):
        return trait(arg, program) if is_trait(arg) else None
    return getattr(arg, "value", None)


def _trait_of_type(ctype: CType, program: Any = None) -> Any:
    """The trait a type-id asks for, read as the type a condition looks like, or ``None`` for
    one that asks no trait.

    ``std::is_same<A, B>::value`` is read as a type named ``std::is_same::value`` with the
    types it is asked of beside it, and ``std::is_same_v<A, B>`` as one named
    ``std::is_same_v`` with them as arguments: the same trait either way, and its value is
    what the condition is.
    """
    if ctype.pointer or ctype.dims or ctype.reference:
        return None
    parts = ctype.name.split("::")
    if parts[-1] == "value":
        asked = Name(Where("<trait>", 0), parts, scope_targs=list(ctype.scope_args))
    else:
        asked = Name(Where("<trait>", 0), parts, targs=list(ctype.args))
    return trait(asked, program) if is_trait(asked) else None


#: Where each arithmetic type stands in C++'s usual arithmetic conversions: values of two
#: types convert to the one of the greater rank, and a floating type converts every integer.
RANKS = {
    "bool": 0, "char": 1, "signed char": 1, "unsigned char": 1, "short": 2,
    "unsigned short": 2, "int": 3, "unsigned int": 3, "long": 4, "unsigned long": 4,
    "long long": 5, "unsigned long long": 5, "float": 6, "double": 7, "long double": 8,
}  # fmt: skip


def _common(args: list[Any]) -> Any:
    """``common_type_t<A, B>``: the one type values of both convert to - the same type
    when they are the same, and of arithmetic types the one the usual conversions make,
    where a rank settles it and an unsigned tie breaks it. Other types this engine
    cannot convert are not guessed at.
    """
    if not args or any(not isinstance(arg, CType) for arg in args):
        return None
    plain = [replace(arg, reference=False, const=False) for arg in args]
    if all(_spelling(one) == _spelling(plain[0]) for one in plain[1:]):
        return plain[0]
    if any(not one.arithmetic or not _plain(one) for one in plain):
        return None
    widened = [one if RANKS[one.name] >= RANKS["int"] else CType("int") for one in plain]
    if any(one.name not in RANKS for one in widened):
        return None
    return max(widened, key=lambda one: (RANKS[one.name], one.name.startswith("unsigned")))


#: Each type alias of ``<type_traits>``, by the name either of its spellings gives it, as
#: the type its arguments stand for - which is ``None`` when they are not all known here.
ALIASES: dict[str, Callable[[list[Any], Any], Any]] = {
    "remove_const": lambda args, p: _without_const(args[0]) if len(args) == 1 else None,
    "remove_reference": lambda args, p: _without_reference(args[0]) if len(args) == 1 else None,
    "decay": lambda args, p: _decayed(args[0]) if len(args) == 1 else None,
    "conditional": _chosen,
    "underlying_type": _underlying,
    "common_type": lambda args, p: _common(args),
    "make_unsigned": lambda args, p: _resigned(args, unsigned=True),
    "make_signed": lambda args, p: _resigned(args, unsigned=False),
}

# -- the constant members a standard type answers for --------------------------


def _the_value(args: list[Any]) -> Any:
    """``std::integral_constant<T, V>::value``: the constant ``V``, which a template's
    condition reads as a static member of the type. ``V`` that is not a constant this
    engine can read is not guessed at.
    """
    if len(args) != 2 or isinstance(args[1], (CType, Name)):
        return None
    return getattr(args[1], "value", None)


def _fraction(args: list[Any]) -> tuple[int, int] | None:
    """``std::ratio<N, D>`` as C++ keeps it: the fraction in its lowest terms, which a
    ``D`` of one may be left unwritten - ``std::ratio<2, 4>`` is one half.
    """
    if not args or len(args) > 2 or any(isinstance(arg, (CType, Name)) for arg in args):
        return None
    top = getattr(args[0], "value", None)
    bottom = getattr(args[1], "value", None) if len(args) == 2 else 1
    if not all(isinstance(one, int) and not isinstance(one, bool) for one in (top, bottom)):
        return None
    if bottom <= 0:
        return None
    whole = gcd(top, bottom)
    return top // whole, bottom // whole


def _numerator(args: list[Any]) -> Any:
    """``std::ratio<N, D>::num``: the numerator of the fraction, reduced."""
    fraction = _fraction(args)
    return None if fraction is None else fraction[0]


def _denominator(args: list[Any]) -> Any:
    """``std::ratio<N, D>::den``: the denominator of the fraction, reduced and positive."""
    fraction = _fraction(args)
    return None if fraction is None else fraction[1]


#: The members a type of the standard's has as constants, worked out from the template
#: arguments it was given: the value an ``integral_constant`` stands for, and the terms
#: of the fraction a ``ratio`` is.
CONSTANT_MEMBERS: dict[str, dict[str, Callable[[list[Any]], Any]]] = {
    "integral_constant": {"value": _the_value},
    "ratio": {"num": _numerator, "den": _denominator},
}


def is_trait(name: Name) -> bool:
    """Is ``name`` one of the traits here: ``std::is_same_v``, ``std::is_integral<T>::value``?"""
    found = _named(name)
    if found is not None and (found in UNARY or found in BINARY):
        return True
    return _member(name) is not None


def _member(name: Name) -> tuple[str, str] | None:
    """The standard type and member a name asks a constant of, if it is one:
    ``std::integral_constant<int, 2>::value``, ``std::ratio<2, 4>::num``. A program's
    own names never reach here, and a class of another library's namespace is not
    the standard's however it is spelled.
    """
    parts = name.parts[1:] if name.parts[0] == "std" else name.parts
    if len(parts) == 2 and parts[1] in CONSTANT_MEMBERS.get(parts[0], {}):
        return parts[0], parts[1]
    return None


def _named(name: Name) -> str | None:
    """The trait ``name`` asks for, or ``None``: ``is_same_v`` and ``is_same<...>::value``."""
    parts = name.parts[1:] if name.parts[0] == "std" else name.parts
    if len(parts) == 1 and parts[0].endswith("_v"):
        return parts[0][:-2]
    if len(parts) == 2 and parts[1] == "value":
        return parts[0]
    return None


def trait(name: Name, program: Any) -> Any | None:
    """The value of the trait ``name``, or of the constant member it asks for - or
    ``None`` when its types are not all known."""
    asked = _member(name)
    if asked is not None:
        args = name.targs or name.scope_targs or []
        return CONSTANT_MEMBERS[asked[0]][asked[1]](args)
    kinds = _types(name)
    found = _named(name) or ""
    if kinds is not None:
        kinds = [resolved(kind, program) for kind in kinds]
    if kinds is not None and len(kinds) == 1 and found in UNARY:
        return UNARY[found](kinds[0], program)
    test = BINARY.get(found) if kinds is not None and len(kinds) == 2 else None
    return test(kinds[0], kinds[1], program) if test is not None and kinds else None


def _types(name: Name) -> list[CType] | None:
    """The types a trait is asked of - ``None`` if a value is among them."""
    args = (name.scope_targs if name.parts[-1] == "value" else name.targs) or []
    kinds = [arg for arg in args if isinstance(arg, CType)]
    return kinds if len(kinds) == len(args) else None
