"""Calls, and the stores C converts: where a program meets its library and itself.

A call to one of the program's functions is a Python call, with a variable
handed to a ``double&`` parameter handed as its cell. A call to a library
method is ``obj.Method(args)`` - the library's names are kept exactly - with
the variables the dialect says it writes through handed as cells. The
standard library's calls that have no Python counterpart are rewritten:
``std::string``'s members become Python's, ``std::make_unique<T>(a)`` is
``T(a)``, ``std::sort(v.begin(), v.end())`` sorts ``v`` in place.

:meth:`CallEmitter.store` is C's conversion on assignment, written out: an
``int`` stored from a ``double`` is truncated, a ``float`` rounded, an
``unsigned`` wrapped, an object copied.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from typing import Any as Any
from typing import ClassVar as ClassVar

from .base import Out as Out
from .base import P as P
from .ctype import SMART as SMART
from .ctype import STD_TYPEDEFS as STD_TYPEDEFS
from .ctype import STRINGS as STRINGS
from .ctype import CType as CType
from .cursor import looks_like_type as looks_like_type
from .dialect import active as active
from .emit_expr import ExprEmitter as ExprEmitter
from .emit_expr import _copy_store as _copy_store
from .emit_expr import _is_atomic as _is_atomic
from .emit_expr import _is_null as _is_null
from .emit_expr import _lvalue as _lvalue
from .emit_expr import is_container as is_container
from .emit_expr import zero as zero
from .errors import Refusal as Refusal
from .limits import FUNCTIONS as LIMIT_FUNCTIONS
from .limits import is_limit as is_limit
from .literals import suffixes as suffixes
from .nodes import (
    Assign as Assign,
)
from .nodes import (
    Binary as Binary,
)
from .nodes import (
    Call as Call,
)
from .nodes import (
    Cast as Cast,
)
from .nodes import (
    Expr as Expr,
)
from .nodes import (
    Function as Function,
)
from .nodes import (
    Index as Index,
)
from .nodes import (
    InitList as InitList,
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
    Unary as Unary,
)
from .operators import _dunder_of as _dunder_of
from .operators import conversion as conversion
from .passing import needs_converting as needs_converting
from .passing import parameter_kinds as parameter_kinds
from .program import ClassInfo as ClassInfo
from .program import _same_type as _same_type
from .program import by_reference as by_reference
from .sizes import member_offsets as member_offsets
from .sizes import size_of as size_of
from .symbols import Symbol as Symbol

__all__ = ["CallEmitter", "WRAPS"]

#: The integer types a store must wrap to their width, and the runtime helper that does.
#: The wrap a plain integer narrows by, for the widths no spelling of theirs already names:
#: a value from a wider integer keeps its low bits, as C++'s conversion does.
NARROWING = {"int": "i32", "long": "i64", "long long": "i64", "unsigned long": "u64",
             "unsigned long long": "u64"}  # fmt: skip

WRAPS = {
    "unsigned int": "u32",
    "unsigned long": "u64",
    "unsigned long long": "u64",
    "unsigned short": "u16",
    "unsigned char": "u8",
    "short": "i16",
    "char": "i8",
    "signed char": "i8",
}

#: How a class's conversion makes a whole number, by the dunder that is the conversion, in the
#: order they are preferred.
WHOLE_BY = {
    "__int__": "int({})",
    "__float__": "int(float({}))",
    "__bool__": "int(bool({}))",
}

#: ``std::max_element`` and ``std::min_element``, and the Python of what the one found holds.
EXTREMES = {"max_element": "max", "min_element": "min"}

#: C's functions that write text into character arrays, and the index their first such
#: argument has: a scan writes into each of its targets, ``fgets`` into the buffer it fills,
#: ``fread`` into the ``data()`` of a ``std::string`` whose length its caller resized.
TEXT_TARGETS = {"fgets": 0, "scanf": 1, "fscanf": 2, "sscanf": 2, "fread": 0}

#: A container's iterator functions, and the index each stands for in a slice.
ITERATOR_ENDS = {"begin": "0", "cbegin": "0", "end": "None", "cend": "None"}

#: ``std::begin(x)`` and ``std::end(x)``, the free functions a range is written with, as
#: the two positions ``x.begin()`` and ``x.end()`` are.
FREE_ENDS: dict[str, str] = {"begin": "0", "end": "None"}
#: The names of them, for the check above.
FREE_ENDS_NAMES = frozenset(FREE_ENDS)

def _tuple(items: list[str]) -> str:
    """Python's spelling of a tuple of ``items``: ``()``, ``(a,)``, ``(a, b)``."""
    return f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"


def _not_by_value(ctype: CType) -> bool:
    """Is ``ctype`` anything but a class held by value - a pointer, a reference, a callable?"""
    held = ctype.pointer or ctype.is_smart or ctype.reference or ctype.callable
    return bool(held or not ctype.is_class or ctype.dims or ctype.is_auto)


def _takes_a_value(node: Expr) -> bool:
    """Is ``node`` a lambda of one parameter that is no cell - ``(int x)``, ``(const TH1F &h)``?

    Such a lambda reads the element and never writes it back through its
    parameter, so ``std::for_each`` hands it the element itself rather than a
    reference to it: an object is then the object, whose own methods a call
    on it reaches. ``auto`` says nothing of how the element is used, and keeps
    the reference a writing lambda would need.
    """
    if not isinstance(node, Lambda) or len(node.params) != 1:
        return False
    ctype = node.params[0].ctype
    return not ctype.is_auto and not by_reference(ctype)


def _plain(node: Expr) -> bool:
    """An argument evaluated twice to the same effect: a name, a literal, arithmetic on them."""
    if isinstance(node, Binary):
        return _plain(node.left) and _plain(node.right)
    return isinstance(node, (Name, Literal))


#: The methods that add the one element they are given to a container: a braced list given
#: to one is an element, built as the container's element type.
PUSHES = frozenset({"push_back", "push_front"})
#: The methods that answer an element a container goes on holding.
ELEMENTS = frozenset({"at", "front", "back"})


def _piecewise(args: list[Expr]) -> bool:
    """Does a constructor call open with ``std::piecewise_construct``?"""
    return (bool(args) and isinstance(args[0], Name)
            and args[0].parts == ["std", "piecewise_construct"])


def _tuple_pieces(given: Call) -> list[Expr] | None:
    """The pieces a ``forward_as_tuple`` or ``make_tuple`` call gathers, if it is one."""
    if (isinstance(given.func, Name) and given.func.parts[0] == "std"
            and given.func.parts[-1] in ("forward_as_tuple", "make_tuple")):
        return list(given.args)
    return None


class CallEmitter(ExprEmitter):
    """The emitter's layer for calls and converting stores."""

    # -- arguments -------------------------------------------------------------

    def arguments(self, node: Call) -> str:
        """A call's arguments, with those passed by reference passed as something writable, a
        braced list built as the parameter of the program's own it is given to, a number
        as the number that parameter holds, and a string as the text-built class it fills."""
        types = self._parameter_types(node)
        built = {
            **self._converted_arguments(node.args, self._callees(node.func)),
            **self._braced_arguments(node.args, types),
            **self._text_arguments(node.args, types),
        }
        return self.argument_list(node.args, self.program.reference_positions(node), built)

    def constructor_arguments(self, ctype: CType, args: list[Expr]) -> str:
        """Arguments to a constructor of the macro's own, references passed as writable and
        a braced list built as the parameter - or, of an aggregate, the field - it fills."""
        text = self._text_of_characters(ctype, args)
        if text is not None:
            return text
        if _piecewise(args):
            return self._piecewise_arguments(ctype, args)
        clauses = self._one_list_of_fields(ctype, args)
        if clauses is not None:
            args = clauses
        positions = self.program.constructor_positions(ctype.name, len(args))
        types = self.program.braced_types(self.own_class(ctype) or "", len(args))
        built = {
            **self._converted_arguments(args, self._built_by(ctype)),
            **self._braced_arguments(args, types),
            **self._text_arguments(args, types),
        }
        return self.argument_list(args, positions, built)

    def _built_by(self, ctype: CType) -> list[Function]:
        """The constructors of the program's class ``ctype`` is, or is an instance of."""
        info = self.program.classes.get(self.own_class(ctype) or "")
        return [] if info is None else info.methods.get(info.name, [])

    def _callees(self, func: Expr) -> list[Function]:
        """The program's own functions a call of ``func`` may reach: an overload set, a class's
        constructors, or the methods of that name the object's class - or a base of it - has."""
        if isinstance(func, Member):
            owner = self.typeof(func.obj)
            held = owner.args[0] if owner is not None and owner.is_smart and owner.args else owner
            return self._methods_named(held, func.name) if isinstance(held, CType) else []
        symbol = self.symbol(func) if isinstance(func, Name) else None
        if symbol is None:
            return []
        if symbol.kind == "class":
            return self._built_by(CType(symbol.name))
        if symbol.kind in ("method", "member", "static"):
            return self._methods_named(CType(symbol.owner or ""), symbol.name)
        if symbol.kind != "function" or symbol.name in self.shared:
            return []  # no function of the program's, or one overloaded out of its sight
        return self.program.overloads(symbol.name)

    def _methods_named(self, ctype: CType, name: str) -> list[Function]:
        """The methods ``name`` of the nearest class with any: ``ctype``'s own, or a base's."""
        info = self.program.classes.get(self.own_class(ctype) or "")
        if info is None or name in info.methods:
            return [] if info is None else info.methods[name]
        found = (self._methods_named(base.ctype, name) for base in info.decl.bases)
        return next(filter(None, found), [])

    def _converted_arguments(self, args: list[Expr], funcs: list[Function]) -> dict[int, str]:
        """The numbers among ``args`` that are others once passed, by index: what is given for a
        ``Float_t`` to single precision, 2.7 for an ``int`` as 2."""
        kinds = parameter_kinds(funcs, [self.typeof(arg) for arg in args]) if funcs else []
        return {
            index: self._arithmetic_store(kind, arg)
            for index, (kind, arg) in enumerate(zip(kinds, args, strict=False))
            if kind is not None and needs_converting(kind, self.typeof(arg), arg)
        }

    def _one_list_of_fields(self, ctype: CType, args: list[Expr]) -> list[Expr] | None:
        """The clauses of a braced list given as the only argument of an aggregate of the
        macro's, which C++ initialises field by field from it - or ``None``.

        A braced list handed to a class with no constructor of its own is not one value the
        constructor takes but the fields one after another, so ``P({1, 2.0})`` is
        ``P(1, 2.0)`` here: the arguments the class's member-wise ``__init__`` takes. One
        clause per field it is, and more than one field, since a lone clause is the one
        field's own value, built from the list by the caller's own rules.
        """
        if len(args) != 1 or not isinstance(args[0], InitList) or args[0].ctype is not None:
            return None
        name = self.own_class(ctype)
        info = None if name is None else self.program.classes.get(name)
        if info is None or info.methods.get(name) or len(info.fields) < 2:
            return None
        clauses = list(args[0].items)
        return clauses if len(clauses) == len(info.fields) else None

    def _piecewise_arguments(self, ctype: CType, args: list[Expr]) -> str:
        """``pair<A, B> p(piecewise_construct, forward_as_tuple(x), forward_as_tuple(y, z))``:
        each element built of its own tuple's pieces - the types known here, which a
        runtime call handed the pieces alone would not be."""
        built = []
        for given, kind in zip(args[1:], ctype.args, strict=False):
            pieces = _tuple_pieces(given) if isinstance(given, Call) else None
            if pieces is None:
                built.append(self.value(given))
            else:
                spelled = ", ".join(self.value(each) for each in pieces)
                built.append(f"{self.class_expr(kind)}({spelled})")
        return ", ".join(built)

    def _text_of_characters(self, ctype: CType, args: list[Expr]) -> str | None:
        """``TString s('a')``, ``s('a', 3)`` and ``s(3, 'a')`` of one of the dialect's string
        classes: the text C++ fills it with, where the character alone is a number like any
        other here.  The standard's two-argument forms are the character ``n`` times and,
        the other way round, the character repeated ``n`` times.
        """
        if not 1 <= len(args) <= 2 or ctype.pointer:
            return None
        if ctype.name not in active().string_classes and not ctype.is_string:
            return None
        found = self.typeof(args[0])
        if found is None:
            return None
        if not found.is_char:
            # ``std::string(count, c)``: ``c`` written out ``count`` times.
            if len(args) != 2:
                return None
            repeated = self.typeof(args[1])
            counted = self.typeof(args[0])
            if repeated is None or not repeated.is_char or counted is None or not counted.integral:
                return None
            return f"chr({self.value(args[1])}) * {self.at(args[0], P.MUL + 1)}"
        times = f" * {self.at(args[1], P.MUL + 1)}" if len(args) == 2 else ""
        return f"chr({self.value(args[0])}){times}"

    def _parameter_types(self, node: Call) -> list[CType]:
        """What each argument of ``node`` is given to, where the program says: its own
        function's parameters, its own class's method's, or the element of a container an
        element is pushed onto."""
        func = node.func
        owner = self.typeof(func.obj) if isinstance(func, Member) else None
        if owner is None or owner.pointer:
            return self.program.parameter_types(node)
        assert isinstance(func, Member)
        if is_container(owner):
            first = owner.args[0] if owner.args and func.name in PUSHES else None
            return [first] if isinstance(first, CType) else []
        klass = self.own_class(owner) or ""
        return self.program.method_types(klass, func.name, len(node.args))

    def _braced_arguments(self, args: list[Expr], types: list[CType]) -> dict[int, str]:
        """The braced lists among ``args`` that C++ builds an object of: each as the class of
        the program's, or the container, its parameter is - by index, for the others to be
        passed as they are."""
        found = {}
        for index, (arg, kind) in enumerate(zip(args, types, strict=False)):
            wanted = (
                self.builds_own(kind)
                or (is_container(kind) and not kind.pointer)
                or (self._is_text(kind) and not kind.pointer)
                or self.braced_library_class(kind)
            )
            if isinstance(arg, InitList) and arg.ctype is None and wanted:
                found[index] = self.braced(kind, arg)
            elif kind.name == "bool" and not (kind.pointer or kind.reference or kind.dims):
                # Standard conversion from a C++ expression permits every non-zero number.
                given = self.typeof(arg)
                if given is not None and given.scalar and given.name != "bool":
                    found[index] = f"bool({self.value(arg)})"
        return found

    def _text_arguments(self, args: list[Expr], types: list[CType]) -> dict[int, str]:
        """The strings among ``args`` given where the parameter is one of the dialect's
        text-built classes, by index: ``f("x > 1")`` of a ``TCut`` parameter builds the cut.

        C++ converts the character array with the class's constructor, and no library class
        is inferred from a ``str`` here, so a bare string would reach the callee as the text
        itself - where ``c1 || c2`` of two such parameters is the class's own operator.
        """
        names = active().text_built
        if not names:
            return {}
        found = {}
        for index, (arg, kind) in enumerate(zip(args, types, strict=False)):
            if kind.pointer or kind.dims or kind.name not in names:
                continue
            given = self.typeof(arg)
            if given is None or not given.is_string:
                continue
            found[index] = f"{self.class_expr(kind)}({self.value(arg)})"
        return found

    def own_class(self, ctype: CType) -> str | None:
        """The class of the program's that ``ctype`` names, by the name it is kept under."""
        name = "::".join(self._unqualified(ctype.name.split("::")))
        name = self.nested(name) or name
        return name if name in self.program.classes else None

    def _is_text(self, ctype: CType) -> bool:
        """Is ``ctype`` a string class, which a braced list of one text fills with that text?"""
        return ctype.is_string or ctype.name in active().string_classes

    def _string_of_items(self, ctype: CType, items: list[Expr]) -> str | None:
        """``std::string s{"abc"}``, ``TString t{"a", "b"}``: the text a braced list spells.

        One string is the class's own constructor of it, and characters are the text they
        spell - C++ fills the string from its ``initializer_list<char>``. A list of anything
        else fills no string class, and ``None`` leaves it to the caller.
        """
        if not self._is_text(ctype) or not items:
            return None
        given = [self.typeof(item) for item in items]
        if len(items) == 1 and given[0] is not None and given[0].is_string:
            return f"cstr({self.value(items[0])})"
        if all(one is not None and one.is_char for one in given):
            return " + ".join(f"chr({self.value(item)})" for item in items)
        return None

    def braced_library_class(self, ctype: CType) -> bool:
        """Is ``ctype`` a library class a braced list builds by its constructor?"""
        if ctype is None or ctype.pointer or ctype.dims or ctype.callable:
            return False
        if ctype.scalar or ctype.is_string or ctype.enum is not None:
            return False
        return not is_container(ctype) and not self.builds_own(ctype)

    def builds_own(self, ctype: CType | None) -> bool:
        """Is ``ctype`` a class of the program's held by value, or a container of such: what
        a braced list has to be built into here, since no library knows the class?"""
        if ctype is None or ctype.pointer:
            return False
        if is_container(ctype):
            return any(isinstance(arg, CType) and self.builds_own(arg) for arg in ctype.args)
        return self.own_class(ctype) is not None

    def braced(self, ctype: CType, node: Expr) -> str:
        """``node`` where a ``ctype`` is wanted - an element, an argument, a field. A braced
        list is what C++ builds of it there: a container of its items, or the program's class
        its items are the constructor's arguments of - and each item in its turn."""
        if not isinstance(node, InitList) or node.ctype is not None:
            return self.value(node)
        text = self._string_of_items(ctype, node.items)
        if text is not None:
            return text
        if is_container(ctype):
            return self._container_of(ctype, self.braced_items(ctype, node.items))
        return f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, node.items)})"

    def filled_container(self, ctype: CType, items: list[Expr]) -> str:
        """A container made of a braced list: filled with the items - or, for the one item that
        is such a container already, ``return {v};``, a copy of it, as C++ reads that."""
        found = self.typeof(items[0]) if len(items) == 1 else None
        if found is not None and not found.dims and _same_type(found.value(), ctype.value()):
            return f"value_copy({self.value(items[0])})"
        return self._container_of(ctype, self.braced_items(ctype, items))

    def braced_items(self, ctype: CType, items: list[Expr]) -> str:
        """The items of a braced list that fills a container: each built as the element, where
        the element is - or holds - a class of the program's, and as written otherwise."""
        first = ctype.args[0] if len(ctype.args) == 1 else None
        element = first if isinstance(first, CType) and self.builds_own(first) else None
        return ", ".join(
            self.value(item) if element is None else self.braced(element, item) for item in items
        )

    def argument_list(self, args: list[Expr], at: tuple[int, ...],
                      replaced: dict[int, str] | None = None) -> str:
        """``args``, with those at ``at`` passed as something writable and those ``replaced``
        - by index - passed as what the caller worked out instead."""
        positions = set(at)
        items = []
        for index, arg in enumerate(args):
            if replaced is not None and index in replaced:
                items.append(replaced[index])
            elif index in positions and _lvalue(arg) and not self._object(arg):
                items.append(self.reference(arg))
            else:
                items.append(self._argument(arg))
        return ", ".join(items)

    def _argument(self, arg: Expr) -> str:
        """An argument as the callee receives it.

        A pointer cast from a null is a null pointer *to the class it was cast to* - ``(T *)0`` -
        and that class is an argument's type like any other: C++ chooses between the overloads
        taking ``T *`` and ``U *`` by it, where a bare ``None`` fits both and the first
        declaration would take the call.
        """
        if isinstance(arg, Cast) and _is_null(arg.operand):
            pointed = arg.ctype.element()
            if arg.ctype.pointer == 1 and pointed is not None and pointed.is_class:
                return f"null_of({self.null_class(pointed)!r})"
        return self.value(arg)

    def null_class(self, pointed: CType) -> str:
        """The class a null cast points at, with the ``const`` the cast wrote on it.

        ``(const T *)0`` and ``(T *)0`` name the same class, and C++ still tells them apart:
        ``g(T *)`` is an exact match for the second and a conversion at best for the first, so
        the class the dispatcher ranks keeps the qualification the cast spelled.
        """
        spelled = self.spelled(pointed)
        return f"const {spelled}" if pointed.const else spelled

    def _object(self, arg: Expr) -> bool:
        """An object, or an array: what a callee writes into is already what is handed over."""
        found = self.typeof(arg)
        if found is not None and found.dims:
            return True
        return found is not None and found.is_class and not found.pointer

    # -- the calls -------------------------------------------------------------

    def call(self, node: Call) -> Out:
        func = node.func
        if isinstance(func, Name):
            return self.named_call(func, node)
        if isinstance(func, Member):
            moved = self._moved_in(func, node)
            return (moved, P.POSTFIX) if moved is not None else self.method_call(func, node)
        return f"{self.at(func, P.POSTFIX)}({self.arguments(node)})", P.POSTFIX

    def _moved_in(self, func: Member, node: Call) -> str | None:
        """``v.push_back(T())``: an object made for the call, which C++ moves into the container
        where ``T`` says how it moves - so that a copy constructor that prints, or counts, is
        not run. A class with a copy constructor alone is copied, as C++ copies it."""
        if func.name not in PUSHES or len(node.args) != 1:
            return None
        arg, kinds = node.args[0], self._parameter_types(node)
        if not kinds or not self._has_default_move(kinds[0]) or not self._made_here(arg, kinds[0]):
            return None
        return f"moved_in({self.at(func, P.POSTFIX)}, {self.braced(kinds[0], arg)})"

    def _has_default_move(self, ctype: CType) -> bool:
        """Has the program's class ``ctype`` a move constructor it leaves to the compiler,
        ``T(T &&) = default``?"""
        for func in [] if ctype.pointer else self._built_by(ctype):
            given = func.params[0].ctype if len(func.params) == 1 else None
            if given is not None and given.reference and not given.const:
                return func.special == "default"
        return False

    def _made_here(self, node: Expr, ctype: CType) -> bool:
        """Is ``node`` a ``ctype`` made where it is written - ``T(1)``, ``T{1}`` or ``{1}``?"""
        if isinstance(node, InitList):
            return node.ctype is None or _same_type(node.ctype, ctype)
        if not isinstance(node, Call) or not isinstance(node.func, Name):
            return False
        named = self.own_class(CType("::".join(node.func.parts)))
        return named is not None and named == self.own_class(ctype)

    def _decltype_call(self, func: Name, node: Call) -> Out | None:
        """``decltype(T() - T())()`` of an instantiated template: the type the expression has.

        A class template's ``using Delta_t = decltype(T() - T())`` is substituted for the
        instance's argument as a name the runtime has not got; the call builds a ``double`` or an
        ``int``, as the resolved type's own default does. A type still depending on an
        uninstantiated parameter is left to the stand-in's refusal.
        """
        if len(func.parts) != 1 or func.parts[0] != "decltype" or not func.targs:
            return None
        resolved = self.worked_out(CType("decltype", list(func.targs)))
        if resolved.name in ("decltype", "auto"):
            return None
        if not node.args and (resolved.scalar or resolved.pointer):
            return zero(resolved), P.ATOM
        if len(node.args) == 1 and (resolved.scalar or resolved.pointer):
            return self.store(resolved, node.args[0]), P.POSTFIX
        built = self.constructor_arguments(resolved, node.args)
        return f"{self.class_expr(resolved)}({built})", P.POSTFIX

    def named_call(self, func: Name, node: Call) -> Out:
        declared = self._decltype_call(func, node)
        if declared is not None:
            return declared
        symbol = self.symbol(func)
        instance = self._instance_call(func, node, symbol)
        if instance is not None:
            return instance, P.POSTFIX
        if symbol is not None:
            return self._named_symbol_call(func, node, symbol), P.POSTFIX
        if is_limit(func.parts, func.targs) and func.last in LIMIT_FUNCTIONS:
            return self.limit(func, node, "()"), P.ATOM
        member = self._own_member_call(func, node)
        if member is not None:
            return member, P.POSTFIX
        if self._smart_alias(func):
            return self._pointer_held(node)
        return self._outside_call(func, node)

    def _of_float(self, node: Call) -> bool:
        """Is ``node``'s first argument a ``float``, whose sine is ``sinf``'s?"""
        found = self.typeof(node.args[0])
        return found is not None and found.name == "float"

    def _outside_call(self, func: Name, node: Call) -> Out:
        """A call of what the program did not declare: the language's library's, or the host's."""
        if node in self.paired and not self._of_float(node):
            return f"paired_sin({self.value(node.args[0])})", P.POSTFIX
        special = self._special(func)
        if special is not None:
            found = special(self, func, node)
            if found is not None:
                return found
        return self.library_call(func, node)

    def _named_symbol_call(self, func: Name, node: Call, symbol: Symbol) -> str:
        """A call of a name the program declared: a member function named through its class is
        called on the object C++ gives it implicitly, ``Base::Init()`` in a method being
        ``Base.Init(self)``, because the plain function is bound to nothing.

        A class's name called - ``P(1, 2.0)``, or ``P({1, 2.0})`` of an aggregate - is its
        constructor, which is asked for its arguments the way any constructed object is: a
        braced list given as the only one of those is the fields one after another.
        """
        if symbol.kind == "class":
            built = self.constructor_arguments(CType(symbol.name), node.args)
            return f"{self.use(symbol)[0]}({built})"
        own = ["self"] if symbol.kind == "member" else []
        if not own and self.program.reference_positions(node):
            # ``fill(*val, seed)`` of the program's own function: what the callee writes through
            # has to be given back the way a library call's is.
            return self._write_back(self.use(symbol)[0], node)
        given = [*own, self.arguments(node), self._template_values(func, symbol)]
        return f"{self.use(symbol)[0]}({', '.join(filter(None, given))})"

    def _own_member_call(self, func: Name, node: Call) -> str | None:
        """``size()`` in a method of a class derived from a standard container: the object's own
        member, which C++ finds in the class before the namespace. The predicate that decides is
        pure, so nothing is emitted while inference is asking for a type."""
        if not self.is_sequence_member(func):
            return None
        return f"getattr(self, {func.last!r})({self.arguments(node)})"

    def library_call(self, func: Name, node: Call) -> Out:
        """A function the program did not declare: an inherited member's, a C text writer's
        that has to give its character array its text back, or the library's own call."""
        cast = self._typedef_cast(func, node)
        if cast is not None:
            return cast, P.POSTFIX
        alias = self._alias_call(func, node)
        if alias is not None:
            return alias, P.POSTFIX
        inherited = self.inherited_call(func)
        if inherited is not None:
            return f"{inherited}({self.arguments(node)})", P.POSTFIX
        written = self.text_written(func, node)
        if written is not None:
            return written, P.POSTFIX
        if func.parts in (["string"], ["std", "string"]) and len(node.args) > 1:
            return self._string_of(node.args), P.MUL
        text = self._text_of_characters(CType(func.last), node.args)
        if text is not None:
            return f"{self.library(func)[0]}({text})", P.POSTFIX
        return self._given_back(func, node), P.POSTFIX

    def _given_back(self, func: Name, node: Call) -> str:
        """A call of a library function the runtime dispatches among overloads, where one of
        them may write through an argument, with what it writes given back."""
        return self._write_back(self.library(func)[0], node)

    def _write_back(self, name: str, node: Call) -> str:
        """The call of ``name``, its writable arguments given back after it.

        Which overload runs is known only once it has, so a variable that no cell holds cannot
        be handed over as itself: it goes in a cell of its own and is given the cell's value
        after the call - ``written_after(fill(ref := Cell(val), seed), val := ref.value)``.
        A class object is written in place and needs none of this, and a variable a cell
        already holds is that cell, as :meth:`argument_list` passes it.

        ``*p`` of a pointer to a ``std::string`` writes through the string the pointer holds,
        which is the text itself here - so the variable given back is ``p``'s, and the text
        the cell collected becomes what it points at.
        """
        positions = self.program.reference_positions(node)
        replaced: dict[int, str] = {}
        given_back: list[str] = []
        for index in positions:
            arg = node.args[index] if index < len(node.args) else None
            if arg is None or self._object(arg):
                continue
            live = self.reader_reference(arg)
            if live is not None:
                # A dialect reader's element is a pointer into the buffer the reader reads -
                # ``*value`` of a ``TTreeReaderValue<T>`` is that branch's own storage, which
                # reads and writes the entry. A cell of the number it holds now is a copy, and
                # the callee's write would reach nothing.
                replaced[index] = live
                continue
            variable = self._given_back_target(arg)
            if variable is None:
                continue
            held = self.fresh("ref")
            replaced[index] = f"{held} := Cell({self.value(arg)})"
            given_back.append(variable(held))
        given = self.argument_list(node.args, positions, replaced or None)
        call = f"{name}({given})"
        return f"written_after({call}, {', '.join(given_back)})" if given_back else call

    def _given_back_target(self, arg: Expr) -> Callable[[str], str] | None:
        """How what a writable argument writes through takes the cell's value back: the
        variable itself, or the element a ``*p`` of a number or character pointer is at -
        which no assignment of Python's may name, so a call stores it. The object a pointer
        to a class points at is the variable."""
        if not isinstance(arg, Unary) or arg.op != "*":
            name = self.local_name(arg) if isinstance(arg, Name) else None
            return None if name is None else lambda held: f"{name} := {held}.value"
        operand = arg.operand
        if not isinstance(operand, Name):
            return None
        named = self.local_name(operand)
        if named is None:
            return None
        if self._dereference_names_itself(operand):
            return lambda held: f"{named} := {held}.value"
        return lambda held: f"set_item({named}, 0, {held}.value)"

    def _string_of(self, args: list[Expr]) -> str:
        """``std::string(n, c)``, ``n`` of ``c``; ``std::string(p, n)``, ``n`` characters from
        ``p``; ``std::string(istreambuf_iterator<char>(f), {})``, the rest of the stream ``f``."""
        stream = _streambuf(args[0])
        if stream is not None:
            return f"stream_rest({self.value(stream)})"
        found = self.typeof(args[0])
        if found is not None and (found.is_string or found.pointer or found.dims):
            return f"chars_of({', '.join(self.value(arg) for arg in args)})"
        count, char = (self.value(arg) for arg in args[:2])
        return f"chr({char}) * {count}"

    def _alias_call(self, func: Name, node: Call) -> str | None:
        """``cv_milli_t(end - start)``: a name ``typedef`` or ``using`` gave a type *is* that type.

        C++ makes one of it there, so the call is that type's own construction - and a template
        instance's name is the runtime's call of the template with the arguments a declaration
        writes (``std::chrono::duration<double, std::milli>`` is ``duration['double',
        'std::milli']``). A smart pointer's alias is the pointer it holds and is
        :meth:`_smart_alias`'s, so it is left alone here. A function's own ``using`` is
        :meth:`~xrdroot.pycxx.program.Program.alias_in`'s, asked for the function whose body
        this call is written in, since two functions may give one name two types.

        This reads the arguments, so it belongs where a *value* is emitted: a type question about
        the same call must not write into the macro being built.
        """
        if len(func.parts) != 1:
            return None
        alias = self._alias_in_scope(func.last) or self.program.aliases.get(func.last)
        if alias is None or alias.name in SMART or alias.is_pointer:
            return None
        return f"{self.class_expr(alias)}({self.arguments(node)})"

    def _alias_in_scope(self, name: str) -> CType | None:
        """The local alias ``name`` names where the call is, innermost function first."""
        scope = self.scope
        while scope is not None:
            own = self.program.function_aliases.get(id(scope.function)) if scope.function else None
            if own is not None and name in own:
                return own[name]
            scope = scope.parent
        return self.program.local_aliases.get(name)

    def _typedef_cast(self, func: Name, node: Call) -> str | None:
        """``std::size_t(1)`` or ``uint8_t(x)``: written as a call, a standard typedef's name
        is the scalar cast it is in C++ - ``int(1)`` here - and not a name of the runtime."""
        name = "::".join(func.parts)
        if func.targs or len(node.args) != 1 or name not in STD_TYPEDEFS:
            return None
        return self.store(CType(STD_TYPEDEFS[name]), node.args[0])

    def text_written(self, func: Name, node: Call) -> str | None:
        """``sscanf(line, "%s %d", name, &n)`` where ``name`` is a ``char[]`` the translation
        holds as a ``str``: C writes the field into that array's memory, which Python cannot
        write into, so a cell takes its place in the call and the variable is given the text
        once the call has run - by :func:`~xrdroot.cppstd.cstdio.written_after`, whose value
        is the call's own: the fields stored, or the buffer ``fgets`` filled."""
        start = self._text_start(func)
        if start is None:
            return None
        targets = [(index, arg) for index, arg in enumerate(node.args)
                   if index >= start and self._text_target(arg)]
        if not targets:
            return None
        cells = {index: self.fresh("text") for index, _ in targets}
        replaced = {index: f"{cells[index]} := Cell({self.value(arg)})" for index, arg in targets}
        positions = self.program.reference_positions(node)
        given = self.argument_list(node.args, positions, replaced)
        assigned = [f"{self.value(arg)} := {cells[index]}.value" for index, arg in targets]
        return f"written_after({self.library(func)[0]}({given}), {', '.join(assigned)})"

    def _text_start(self, func: Name) -> int | None:
        """Where the character arrays a C function writes into start among its arguments, if
        the call is C's own function: a library's ``scanf`` is not this one."""
        return TEXT_TARGETS.get(func.last) if len(func.parts) == 1 else None

    def _text_target(self, arg: Expr) -> bool:
        """Is ``arg`` a ``char[]`` variable the translation holds as a ``str``, or the ``data()``
        of a ``std::string`` one - a place a callee writing text into it has to give the text
        back to through the variable? An array handed to a library to write into is memory,
        which is written in place, and a parameter's array belongs to the caller, who is the
        one to give it its text. A ``std::string`` is a ``str`` here as a ``char[]`` is, so
        ``str.resize(n); fread(str.data(), 1, n, f)`` - ROOT's own way of reading a file into
        a string - is the same question asked of the string's own characters."""
        if isinstance(arg, Call) and not arg.args and isinstance(arg.func, Member):
            if arg.func.name == "data" and self._string_variable(arg.func.obj):
                return True
        if not isinstance(arg, Name):
            return False
        symbol = self.symbol(arg)
        if symbol is None or symbol.kind != "local" or len(arg.parts) != 1:
            return False
        found = self.typeof(arg)
        if found is None or found.name != "char" or len(found.dims) != 1:
            return False
        return arg.last not in self.program.buffers

    def _string_variable(self, node: Expr) -> bool:
        """Is ``node`` a ``std::string`` variable of the program's own - not a buffer a
        library was handed, whose characters are that library's to write?"""
        if not isinstance(node, Name) or len(node.parts) != 1:
            return False
        symbol = self.symbol(node)
        if symbol is None or symbol.kind != "local" or symbol.ctype is None:
            return False
        found = self.typeof(node)
        return bool(found is not None and found.is_string and not found.pointer
                    and not found.dims)

    def _instance_call(self, func: Name, node: Call, symbol: Symbol | None) -> str | None:
        """A call of a function template's instance, a member template's handed ``self``."""
        instance, written = self.function_instance(func, node, symbol) or (None, None)
        if instance is None:
            return None
        own = "self" if symbol is not None and symbol.kind in ("method", "member") else ""
        assert written is not None
        arguments, given_back = self.instance_arguments(node, written)
        call = f"{instance}({', '.join(filter(None, (own, arguments)))})"
        return f"written_after({call}, {given_back})" if given_back else call

    def instance_arguments(self, node: Call, written: Function) -> tuple[str, str]:
        """The call's arguments, a parameter of the instance's that is a reference passed as
        something writable - which for a variable the caller keeps by value means a cell of its
        own, given back to that variable once the call has run: those assignments, and the
        arguments."""
        positions = tuple(
            index for index, param in enumerate(written.params) if by_reference(param.ctype))
        replaced = self._converted_arguments(node.args, [written])
        given_back: list[str] = []
        for index in positions:
            arg = node.args[index] if index < len(node.args) else None
            if (isinstance(arg, Call) and isinstance(arg.func, Name)
                    and arg.func.parts == ["std", "ref"] and not self.symbol(arg.func)
                    and len(arg.args) == 1 and isinstance(arg.args[0], Name)):
                # ``std::ref(a)``: the reference named, which a bare ``a`` already is
                arg = arg.args[0]
            variable = self._given_back_target(arg) if arg is not None else None
            if variable is None:
                continue
            held = self.fresh("ref")
            replaced[index] = f"{held} := Cell({self.value(arg)})"
            given_back.append(variable(held))
        return self.argument_list(node.args, positions, replaced), ", ".join(given_back)

    def method_instance(self, owner: CType | None, func: Member, node: Call) -> str | None:
        """The instance of a member template a call of a method calls, if it is one."""
        raise NotImplementedError

    def function_instance(
        self, func: Name, node: Call, symbol: Symbol | None
    ) -> tuple[str, Function | None] | None:
        """The instance of a function template a call calls, if it is one - and the instance's
        declaration, whose parameters say which of the arguments it writes through."""
        raise NotImplementedError

    def _special(self, func: Name) -> Callable[[CallEmitter, Name, Call], Out | None] | None:
        """How a library function is written when it is not a plain call: the standard's,
        a user-defined literal's, or one the dialect writes - each by its unqualified name, or
        qualified by ``std`` or one of the dialect's classes."""
        dialect = active()
        if len(func.parts) > 1 and func.parts[0] != "std":
            if func.parts[0] not in dialect.call_classes:
                return None
        name = func.last
        found = self._LIBRARY.get(name) or dialect.calls.get(name)
        if found is None and name.startswith('operator""') and name[10:] in suffixes():
            return CallEmitter._suffixed
        return found

    def _template_values(self, func: Name, symbol: Symbol) -> str:
        """``f<3>(a)``: the value template arguments, as the keywords the function takes."""
        chosen = self._valued(symbol) if func.targs else None
        if chosen is None:
            return ""
        values = {str(param.name) for param in chosen.values}
        pairs = zip(chosen.template or [], func.targs or [], strict=False)
        return ", ".join(self._keyword(name, arg) for name, arg in pairs if name in values)

    def _keyword(self, name: str, arg: Any) -> str:
        """``N=3`` for a value argument; a type, written where a value is, passes nothing."""
        return "" if isinstance(arg, CType) else f"{name}={self.value(arg)}"

    def _valued(self, symbol: Symbol) -> Function | None:
        """The function template with value parameters that ``symbol`` names, if it is one."""
        if symbol.kind not in ("function", "static", "method", "member"):
            return None
        return next((f for f in self.function_named(symbol) if f.values), None)

    def _make(self, func: Name, node: Call) -> Out | None:
        """``std::make_shared<T>(args)``: a ``T`` built - a number in a cell, which ``*p``
        reads and writes through, as it does the number a smart pointer holds."""
        kind = func.targs[0] if func.targs else None
        if not isinstance(kind, CType):
            return None
        if kind.scalar:
            first = self.store(kind, node.args[0]) if node.args else zero(kind)
            return f"Cell({first}, {kind.name!r})", P.POSTFIX
        if kind.dims:
            # ``std::make_unique<A[]>(n)``: n default-built objects, which the pointer owns and
            # destroys as its scope ends - the array ``A a[n]`` is, built the same way.
            count = self.value(node.args[0]) if node.args else "1"
            element = kind.element()
            if element.scalar:
                return f"array({element.name!r}, {count})", P.POSTFIX
            made = self.class_expr(element)
            return f"array({self.spelled(element)!r}, {count}, make={made})", P.POSTFIX
        return f"{self.class_expr(kind)}({self.arguments(node)})", P.POSTFIX

    def _smart_alias(self, func: Name) -> bool:
        """Is ``func`` a name ``using`` or ``typedef`` gave a smart pointer - ``Upvd_t(p)``?"""
        alias = (
            self.program.aliases.get(func.last)
            if len(self._unqualified(func.parts)) == 1
            else None
        )
        return alias is not None and (alias.name in SMART or alias.is_pointer)

    def _smart(self, func: Name, node: Call) -> Out | None:
        """``std::unique_ptr<T>(p)``: the pointer it holds, which is all a Python name is."""
        return self._pointer_held(node)

    def _pointer_held(self, node: Call) -> Out:
        if not node.args:
            return "None", P.ATOM
        return self.expr(node.args[0])

    def _exit(self, func: Name, node: Call) -> Out | None:
        return f"c_exit({self.arguments(node)})", P.POSTFIX

    def _suffixed(self, func: Name, node: Call) -> Out | None:
        """``0.1_normal``, ``100us``: the value the library's ``operator""`` makes of a number."""
        suffix = func.last[len('operator""') :]
        return f"user_literal({suffix!r}, {self.value(node.args[0])})", P.POSTFIX

    def _getline_value(self, func: Name, node: Call) -> Out | None:
        """``while (std::getline(in, line))``: the line stored, and the stream, to be tested."""
        if len(node.args) < 2:
            raise self.refuse("std::getline without a string to read into", node)
        stream = self._stream(node.args[0])
        delimiter = "".join(self.value(arg) for arg in node.args[2:3])
        stored = self.store_expression(node.args[1], f"{stream}.getline({delimiter})")[0]
        return f"stream_after({stream}, {stored})", P.POSTFIX

    def extraction(self, node: Binary) -> Out:
        """``while (in >> a >> b)``: each value read and stored in turn, then the stream."""
        targets: list[Expr] = []
        root: Expr = node
        while isinstance(root, Binary) and root.op == ">>":
            targets.insert(0, root.right)
            root = root.left
        stream = self._stream(root)
        stores = []
        for target in targets:
            stores.append(self.store_expression(target, self.read_expression(stream, target))[0])
        return f"stream_after({stream}, {', '.join(stores)})", P.POSTFIX

    def read_expression(self, stream: str, target: Expr) -> str:
        """``extracted(stream, target, 'kind')``: the next value, or the one ``target`` holds
        where the stream has failed - C++ stores nothing through a failed extraction - of the
        class the target is, when that is one of the dialect's string classes, since an
        extraction alone gives the plain ``str`` a ``TString`` is not.
        """
        kind = self.typeof(target)
        name = kind.name if kind is not None else "double"
        read = f"extracted({stream}, {self.value(target)}, {name!r})"
        if kind is not None and not kind.pointer and name in active().string_classes:
            return f"{self.class_expr(kind.value())}({read})"
        return read

    def _stream(self, node: Expr) -> str:
        """The stream a read in an expression reads from, which the Python names twice."""
        if not isinstance(node, Name):
            why = "reading inside an expression from a stream that is not a variable"
            raise self.refuse(why, node)
        return self.value(node)

    def _find_if(self, func: Name, node: Call) -> Out | None:
        """``std::find_if(first, last, pred)`` - and ``find_if_not``, its test turned -
        over library iterators: what it finds, or None; over a container's range: the
        Position at the first element the test answers for."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        try:
            container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        except Refusal:
            args = ", ".join(self.value(arg) for arg in node.args)
            return f"find_if({args})", P.POSTFIX
        expect = "True" if func.last == "find_if" else "False"
        return (f"find_if_range({container}, {start}, {stop}, "
                f"{self.value(node.args[2])}, {expect})"), P.POSTFIX

    def _regex_iterator(self, func: Name, node: Call) -> Out | None:
        """``std::sregex_iterator(text.begin(), text.end(), re)``: the iterator over the
        matches, handed the text and its two positions instead of library iterators -
        the same rewrite the range algorithms get.  A call not written over a range
        stays a call the namespace takes as it is."""
        if len(node.args) < 3:
            return None
        try:
            container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        except Refusal:
            return None
        rest = ", ".join(self.value(arg) for arg in node.args[2:])
        iterator = self.at(func, P.POSTFIX)
        return f"{iterator}({container}, {start}, {stop}, {rest})", P.POSTFIX

    def _unsupported(self, func: Name, node: Call) -> Out | None:
        raise self.refuse(f"{func.text}() where its result is used", node)

    def extreme_element(self, operand: Expr) -> str | None:
        func = operand.func if isinstance(operand, Call) else None
        if not isinstance(func, Name) or func.last not in EXTREMES or self.symbol(func):
            return None
        assert isinstance(operand, Call)
        if len(operand.args) != 2:
            raise self.refuse(f"std::{func.last} with a comparison of its own", operand)
        container, start, stop = self.iterator_range(operand.args[0], operand.args[1], operand)
        which = "min" if func.last == "min_element" else "max"
        return f"extreme_range({container}, {start}, {stop}, {which!r})"

    def _sort(self, func: Name, node: Call) -> Out | None:
        helper = "sort_range" if func.last in ("sort", "stable_sort") else "reverse_range"
        if len(node.args) < 2:
            raise self.refuse(f"std::{func.last} without a range", node)
        own = self._begun_name(node.args[0])
        if own is not None:
            text = self.value(own)
            # A name a walrus can assign to: an attribute is no assignment target in Python.
            if (text.isidentifier()
                    and self._container_end(node.args[0]) == (text, "0")
                    and self._container_end(node.args[1]) == (text, "None")):
                extra = "".join(f", {self.value(arg)}" for arg in node.args[2:3])
                return f"({text} := {helper}({text}, 0, None{extra}))", P.POSTFIX
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        extra = "".join(f", {self.value(arg)}" for arg in node.args[2:3])
        return f"{helper}({container}, {start}, {stop}{extra})", P.POSTFIX

    def _replace(self, func: Name, node: Call) -> Out | None:
        """``std::replace(first, last, old, new)``: every ``old`` in the range made ``new``.

        A container's range is written where it lies. A ``std::string`` is Python's
        ``str``, which no write reaches in place, so the variable keeps the text the call
        leaves - as it does for a ``strcpy`` into a ``char`` array - and the range has to
        be the whole of it.
        """
        if len(node.args) != 4:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        old, new = self._as_char(node.args[2]), self._as_char(node.args[3])
        owner = self._whole_string(node.args[0], node.args[1], node)
        if owner is not None:
            return f"({owner} := {owner}.replace({old}, {new}))", P.POSTFIX
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return f"replace_range({container}, {start}, {stop}, {old}, {new})", P.POSTFIX

    def _as_char(self, expr: Expr) -> str:
        """A value of ``char`` type as the one-character string a ``str`` takes."""
        found = self.typeof(expr)
        if found is not None and found.is_char:
            return f"chr({self.value(expr)})"
        return self.value(expr)

    def _whole_string(self, first: Expr, last: Expr, node: Expr) -> str | None:
        """``s.begin(), s.end()`` of one string variable: its name, which keeps the text.

        Only the whole of a string can be replaced this way - the text the call leaves goes
        back into the variable - so any other range of one is refused rather than left to
        fail as a write into a ``str``.
        """
        own = self._string_owner(first)
        if own is None:
            return None
        text = self.value(own)
        if self._container_end(first) != (text, "0") or self._container_end(last) != (text, "None"):
            raise self.refuse("a range of a std::string that is not the whole of it", node)
        return text

    def _begun_name(self, first: Expr) -> Expr | None:
        """The name a ``.begin()`` is called on, whatever its type."""
        while isinstance(first, Binary) and first.op in ("+", "-"):
            first = first.left
        if not isinstance(first, Call) or not isinstance(first.func, Member):
            return None
        own = first.func.obj
        return own if isinstance(own, Name) else None

    def _string_owner(self, first: Expr) -> Expr | None:
        """The ``std::string`` variable a ``.begin()`` is called on, when that is what it is.

        ``s.begin() + 1`` is still a place in ``s``, so the arithmetic is looked through.
        """
        while isinstance(first, Binary) and first.op in ("+", "-"):
            first = first.left
        if not isinstance(first, Call) or not isinstance(first.func, Member):
            return None
        own = first.func.obj
        return own if isinstance(own, Name) and self._own_string(own) else None

    def _own_string(self, expr: Expr) -> bool:
        """Does ``expr`` hold a ``std::string``, which Python's ``str`` stands for?"""
        kind = self.typeof(expr)
        return kind is not None and kind.is_string and not kind.pointer and not kind.dims

    def _sorted(self, func: Name, node: Call) -> Out | None:
        """``std::is_sorted(begin, end[, less])``: whether the range is in order, as C++ asks it
        - no element less than the one before it - which a range of this kit answers in one pass."""
        if len(node.args) not in (2, 3):
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        extra = "".join(f", {self.value(arg)}" for arg in node.args[2:3])
        return f"sorted_range({container}, {start}, {stop}{extra})", P.POSTFIX

    def _offset_of(self, func: Name, node: Call) -> Out | None:
        """``offsetof(T, member)``: where the member sits in the class, worked out here.

        A macro's second argument is a *member designator*, which C++ never evaluates - it
        is the name of a member, not a value, which is why ``offsetof(MyStruct, myShort)``
        is written without a variable of the class to name one from. The layout the
        translation already works out for ``_cxx_offsets_`` answers the number, so the
        call is the constant C++ would have compiled.
        """
        if len(node.args) != 2:
            raise self.refuse(f"offsetof with {len(node.args)} arguments", node)
        owner, member = node.args
        if not isinstance(owner, Name) or not isinstance(member, Name) or len(member.parts) != 1:
            raise self.refuse("offsetof of what is not a class and one of its members", node)
        info = self.program.classes.get(owner.last)
        found = None if info is None else member_offsets(info, self.program)
        if found is None or member.last not in found:
            raise self.refuse(
                f"offsetof of {member.last} in {owner.last}, whose layout this translator "
                "does not work out", node
            )
        return str(found[member.last]), P.ATOM

    def _size(self, func: Name, node: Call) -> Out | None:
        """``std::size(x)``: how many elements ``x`` holds - a container, an array, a string."""
        if len(node.args) != 1:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        return f"size_of({self.value(node.args[0])})", P.POSTFIX

    def _equal(self, func: Name, node: Call) -> Out | None:
        """``std::equal(first1, last1, first2[, pred])``: two ranges compared element by element."""
        if len(node.args) not in (3, 4):
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        other, begin = self._iterator(node.args[2], node, "first")
        extra = "".join(f", {self.value(arg)}" for arg in node.args[3:4])
        return f"equal_ranges({container}, {start}, {stop}, {other}, {begin}{extra})", P.POSTFIX

    def _accumulate(self, func: Name, node: Call) -> Out | None:
        """``std::accumulate(first, last, init[, op])``: the sum, or the fold ``op`` makes."""
        if len(node.args) not in (3, 4):
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        stop_text = "" if stop == "None" else stop
        items = f"{container}[{start}:{stop_text}]"
        first = self.value(node.args[2])
        if len(node.args) == 4:
            return f"accumulate_op({items}, {first}, {self.value(node.args[3])})", P.POSTFIX
        return f"sum({items}, {first})", P.POSTFIX

    def _for_each(self, func: Name, node: Call) -> Out | None:
        """``std::for_each(first, last, f)``: ``f`` over the range, and ``f`` back."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        by_value = _takes_a_value(node.args[2]) or self._functor_takes_a_value(node.args[2])
        values = ", False" if by_value else ""
        return (f"for_each_range({container}, {start}, {stop}, {self.value(node.args[2])}{values})",
                P.POSTFIX)

    def _functor_takes_a_value(self, node: Expr) -> bool:
        """Is ``node`` an object of the program's own class whose every ``operator()`` takes
        its one element by value - ``bool operator()(Base *x)`` - and so wants the element?"""
        ctype = self.typeof(node)
        info = None if ctype is None else self.program.classes.get(ctype.name)
        calls = [] if info is None else info.methods.get("operator()", [])
        calls = [call for call in calls if len(call.params) == 1 and not call.template]
        kinds = [call.params[0].ctype for call in calls]
        return bool(kinds) and not any(kind.is_auto or by_reference(kind) for kind in kinds)

    def _count_if(self, func: Name, node: Call) -> Out | None:
        """``std::count_if(first, last, pred)``: how many the predicate answers true for."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        predicate = self.value(node.args[2])
        return f"count_if_range({container}, {start}, {stop}, {predicate})", P.POSTFIX

    def _quantifier(self, func: Name, node: Call) -> Out | None:
        """``std::all_of``/``any_of``/``none_of(first, last, pred)``: one question of the range."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        predicate = self.value(node.args[2])
        return f"{func.last}_range({container}, {start}, {stop}, {predicate})", P.POSTFIX

    def _bound(self, func: Name, node: Call) -> Out | None:
        """``std::lower_bound``/``upper_bound(first, last, value)``: where the sorted range
        keeps the value - the index ``find_range`` answers, of C++'s iterator."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        value = self.value(node.args[2])
        return f"{func.last}_range({container}, {start}, {stop}, {value})", P.POSTFIX

    def _binary_search(self, func: Name, node: Call) -> Out | None:
        """``std::binary_search(first, last, value)``: whether the sorted range holds it."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        value = self.value(node.args[2])
        return f"binary_search_range({container}, {start}, {stop}, {value})", P.POSTFIX

    def _remove(self, func: Name, node: Call) -> Out | None:
        """``std::remove(first, last, value)``: the equals compacted away, the new length
        answered - and ``std::remove(path)`` with its one argument the file removal the
        host has, untouched."""
        if len(node.args) == 1:
            return None
        if len(node.args) != 3:
            raise self.refuse(f"std::remove with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return f"remove_range({container}, {start}, {stop}, {self.value(node.args[2])})", P.POSTFIX

    def _remove_if(self, func: Name, node: Call) -> Out | None:
        """``std::remove_if(first, last, pred)``: the elements the test holds of compacted
        away, the new length answered - one pass, as ``std::remove``'s value test is."""
        if len(node.args) != 3:
            raise self.refuse(f"std::remove_if with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return (f"remove_if_range({container}, {start}, {stop}, {self.value(node.args[2])})",
                P.POSTFIX)

    def _unique(self, func: Name, node: Call) -> Out | None:
        """``std::unique(first, last)``: the equal neighbours compacted, the new length answered."""
        if len(node.args) != 2:
            raise self.refuse(f"std::unique with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return f"unique_range({container}, {start}, {stop})", P.POSTFIX

    def _reference(self, func: Name, node: Call) -> Out | None:
        """``std::ref(a)``: ``a`` itself, the reference C++ names - which for a variable
        held in a cell is the cell the callee writes, not the value it holds."""
        if len(node.args) != 1 or not isinstance(node.args[0], Name):
            return None
        symbol = self.symbol(node.args[0])
        if symbol is not None and symbol.cell:
            return symbol.py, P.ATOM
        return None

    def _forward_as_tuple(self, func: Name, node: Call) -> Out | None:
        """``std::forward_as_tuple(a, b)``: the arguments as one tuple, for the call it is
        handed to - a tuple kept to write through is the reference-tuple design item."""
        gathered = ", ".join(self.value(arg) for arg in node.args)
        return f"forward_as_tuple({gathered})", P.POSTFIX

    def _step(self, func: Name, node: Call) -> Out | None:
        """``std::next(it, n)``/``std::prev(it, n)``: a container's iterator stepped
        along - and the array-pointer form the Position it is, at ``n`` from the start
        the array's own decay gives."""
        if not node.args:
            if func.parts[0] != "std":
                return None
            raise self.refuse(f"std::{func.last} of nothing", node)
        if self._container_end(node.args[0]) is not None:
            count = self.value(node.args[1]) if len(node.args) > 1 else "1"
            stepped = f"-{count}" if func.last == "prev" else count
            return f"stepped_iterator({self.value(node.args[0])}, {stepped})", P.POSTFIX
        try:
            container, at = self._iterator(node.args[0], node, "begin")
        except Refusal:
            raise self.refuse(
                f"std::{func.last} of an iterator this translator cannot step", node
            ) from None
        count = self.value(node.args[1]) if len(node.args) > 1 else "1"
        moved = f"{at} - {count}" if func.last == "prev" else f"{at} + {count}"
        return f"Position({container}, {moved})", P.POSTFIX

    def _extreme(self, func: Name, node: Call) -> Out | None:
        """``std::min_element``/``max_element(first, last)``: the Position at the least
        or the greatest of the range."""
        if len(node.args) < 2:
            raise self.refuse(f"std::{func.last} without a range", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        which = "min" if func.last == "min_element" else "max"
        return f"extreme_range({container}, {start}, {stop}, {which!r})", P.POSTFIX

    def _count(self, func: Name, node: Call) -> Out | None:
        """``std::count(first, last, value)``: how many elements of the range equal it."""
        if len(node.args) != 3:
            raise self.refuse(f"std::count with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return f"count_range({container}, {start}, {stop}, {self.value(node.args[2])})", P.POSTFIX

    def _distance(self, func: Name, node: Call) -> Out | None:
        """``std::distance(first, last)``: how far the two iterators are apart.

        The runtime counts it, since a range's end is its length for a container but a walk
        for a range object that only steps forward, as ROOT 7's do.
        """
        if len(node.args) != 2:
            raise self.refuse(f"std::distance with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return f"distance_range({container}, {start}, {stop})", P.POSTFIX

    def _begin_or_end(self, func: Name, node: Call) -> Out | None:
        """``std::begin(c)``/``std::end(c)``: the Position at the container's front, or
        past its back."""
        if len(node.args) != 1 or not isinstance(node.args[0], (Name, Member)):
            raise self.refuse(f"std::{func.last} of what is not a container", node)
        one = self.value(node.args[0])
        if func.last == "begin":
            return f"Position({one}, 0)", P.POSTFIX
        return f"Position({one}, len({one}))", P.POSTFIX

    def _replace_if(self, func: Name, node: Call) -> Out | None:
        """``std::replace_if(first, last, pred, value)``: each element the predicate
        answers for, made the value."""
        if len(node.args) != 4:
            raise self.refuse(f"std::replace_if with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return (f"replace_if_range({container}, {start}, {stop}, "
                f"{self.value(node.args[2])}, {self.value(node.args[3])})"), P.POSTFIX

    def _clamp(self, func: Name, node: Call) -> Out | None:
        """``std::clamp(v, lo, hi)``: the value, or the nearer bound."""
        if len(node.args) != 3:
            raise self.refuse(f"std::clamp with {len(node.args)} arguments", node)
        return "clamp(" + ", ".join(self.value(arg) for arg in node.args) + ")", P.POSTFIX

    def _find(self, func: Name, node: Call) -> Out | None:
        """``std::find(first, last, value)``: the index it stopped at - ``last`` for no match."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return (f"find_range({container}, {start}, {stop}, {self.value(node.args[2])})",
                P.POSTFIX)

    def _fill_n(self, func: Name, node: Call) -> Out | None:
        """``std::fill_n(first, n, value)``: ``n`` elements set, and the index past them."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start = self._iterator(node.args[0], node, "begin")
        count, value = self.value(node.args[1]), self.value(node.args[2])
        return f"fill_n_at({container}, {start}, {count}, {value})", P.POSTFIX

    def _fill(self, func: Name, node: Call) -> Out | None:
        """``std::fill(first, last, value)``: every element between the two set."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        value = self.value(node.args[2])
        return f"fill_range({container}, {start}, {stop}, {value})", P.POSTFIX

    def _advance(self, func: Name, node: Call) -> Out | None:
        """``std::advance(it, n)``: the iterator moved ``n`` along, in place."""
        if len(node.args) != 2:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        return f"advance({self.value(node.args[0])}, {self.value(node.args[1])})", P.POSTFIX

    def _generate(self, func: Name, node: Call) -> Out | None:
        """``std::generate(first, last, gen)``: each slot given ``gen()``'s next value."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return (f"generate_range({container}, {start}, {stop}, {self.value(node.args[2])})",
                P.POSTFIX)

    def _iota(self, func: Name, node: Call) -> Out | None:
        """``std::iota(first, last, value)``: the range filled with counting numbers."""
        if len(node.args) != 3:
            raise self.refuse(f"std::{func.last} with {len(node.args)} arguments", node)
        container, start, stop = self.iterator_range(node.args[0], node.args[1], node)
        return (f"iota_range({container}, {start}, {stop}, {self.value(node.args[2])})",
                P.POSTFIX)

    def iterator_range(self, first: Expr, last: Expr, node: Expr) -> tuple[str, str, str]:
        """``v.begin(), v.end()`` or ``a, a + n``: the container, start and stop they mean."""
        container, start = self._iterator(first, node, "begin")
        other, stop = self._iterator(last, node, "end")
        if other != container:
            raise self.refuse("a range whose two ends are in different containers", node)
        return container, start, stop

    def _iterator(self, it: Expr, node: Expr, end: str) -> tuple[str, str]:
        ends = self._container_end(it)
        if ends is not None:
            return ends
        if isinstance(it, Binary) and it.op == "+":
            base, start = self._iterator(it.left, node, end)
            moved = self.value(it.right)
            return base, moved if start == "0" else f"{start} + {moved}"
        addressed = self._element_pointer(it)
        if addressed is not None:
            return addressed
        if isinstance(it, Unary) and it.op == "&" and isinstance(it.operand, Call):
            raise self.refuse(
                "an iterator this translator cannot follow back to its container", node
            )
        found = self.typeof(it)
        if found is not None and (found.is_array or found.is_pointer):
            return self.value(it), "0"
        raise self.refuse("an iterator this translator cannot follow back to its container", node)

    def _free_end(self, it: Expr) -> tuple[str, str] | None:
        """``std::begin(v)``/``std::end(v)`` as ``(v, 0)``/``(v, None)``, or nothing.

        The standard's free functions are the two positions ``v.begin()`` and ``v.end()``
        are, and a one-argument call that is not one of them is no range at all.
        """
        if not (isinstance(it, Call) and isinstance(it.func, Name) and len(it.args) == 1):
            return None
        if it.func.last not in FREE_ENDS_NAMES:
            return None
        if len(it.func.parts) != 1 and it.func.parts[0] != "std":
            return None
        return self.value(it.args[0]), FREE_ENDS[it.func.last]

    def _element_pointer(self, it: Expr) -> tuple[str, str] | None:
        """``&v[i]`` and ``&v.front()`` as the range end they are: the vector, and the offset.

        C++ hands an algorithm the pointer into the vector's own buffer, and the
        algorithm writes back through it, so the range names the vector and an
        index rather than a copy of the elements from there on.
        """
        if not isinstance(it, Unary) or it.op != "&":
            return None
        target = it.operand
        if isinstance(target, Index):
            return self.value(target.obj), self.value(target.index)
        if isinstance(target, Call) and isinstance(target.func, Member):
            return self._element_call_end(target)
        return None

    def _element_call_end(self, call: Call) -> tuple[str, str] | None:
        """``&v.front()`` as ``(v, 0)`` and ``&v.at(i)`` as ``(v, i)``."""
        assert isinstance(call.func, Member)
        first = self.value(call.func.obj)
        if call.func.name == "front" and not call.args:
            return first, "0"
        if call.func.name == "at" and len(call.args) == 1:
            return first, self.value(call.args[0])
        return None

    def _container_end(self, it: Expr) -> tuple[str, str] | None:
        """``v.begin()`` as ``(v, 0)`` and ``v.end()`` as ``(v, None)``: where a range starts.

        The standard's free functions are the same two positions: ``std::begin(v)`` is
        ``v.begin()`` and ``std::end(v)`` is ``v.end()``, which is what ROOT's own
        ``for_each(std::begin(c), std::end(c), f)`` writes. ``std::back_inserter(v)`` is
        the end too, and the one place an algorithm may write past - which is how the
        runtime is told to append rather than to overwrite.
        """
        free = self._free_end(it)
        if free is not None:
            return free
        inserted = self._back_inserter(it)
        if inserted is not None:
            return inserted
        if not isinstance(it, Call) or it.args or not isinstance(it.func, Member):
            return None
        position = ITERATOR_ENDS.get(it.func.name)
        return (self.value(it.func.obj), position) if position is not None else None

    def _back_inserter(self, it: Expr) -> tuple[str, str] | None:
        """``std::back_inserter(v)`` as ``(v, None)``: the container, and its end.

        A range's two ends are where a range is read from and to; this is where an
        algorithm writes, and ``None`` is the end that a copy grows rather than fills.
        """
        if not (isinstance(it, Call) and isinstance(it.func, Name) and len(it.args) == 1):
            return None
        if it.func.last != "back_inserter":
            return None
        if len(it.func.parts) != 1 and it.func.parts[0] != "std":
            return None
        return self.value(it.args[0]), "None"

    _LIBRARY: ClassVar[dict[str, Callable[[CallEmitter, Name, Call], Out | None]]] = {
        "unique_ptr": _smart,
        "shared_ptr": _smart,
        "make_unique": _make,
        "make_shared": _make,
        "exit": _exit,
        "abort": _exit,
        "sort": _sort,
        "stable_sort": _sort,
        "reverse": _sort,
        "replace": _replace,
        "size": _size,
        "equal": _equal,
        "accumulate": _accumulate,
        "generate": _generate,
        "iota": _iota,
        "is_sorted": _sorted,
        "for_each": _for_each,
        "count_if": _count_if,
        "find": _find,
        "find_if_not": _find_if,
        "count": _count,
        "distance": _distance,
        "begin": _begin_or_end,
        "end": _begin_or_end,
        "sregex_iterator": _regex_iterator,
        "regex_iterator": _regex_iterator,
        "fill": _fill,
        "fill_n": _fill_n,
        "advance": _advance,
        "sprintf": _unsupported,
        "snprintf": _unsupported,
        "strcpy": _unsupported,
        "strcat": _unsupported,
        "swap": _unsupported,
        "replace_if": _replace_if,
        "min_element": _extreme,
        "max_element": _extreme,
        "find_if": _find_if,
        "all_of": _quantifier,
        "any_of": _quantifier,
        "none_of": _quantifier,
        "lower_bound": _bound,
        "upper_bound": _bound,
        "binary_search": _binary_search,
        "remove": _remove,
        "remove_if": _remove_if,
        "unique": _unique,
        "clamp": _clamp,
        "next": _step,
        "prev": _step,
        "forward_as_tuple": _forward_as_tuple,
        "ref": _reference,
        "cref": _reference,
        "getline": _getline_value,
        "offsetof": _offset_of,
    }

    # -- methods -----------------------------------------------------------------

    def method_call(self, func: Member, node: Call) -> Out:
        if node is self.vector_draw:  # the draw a fill loop takes all at once (see counted)
            given = ", ".join(filter(None, (self.arguments(node), f"n={self.vector_count}")))
            return f"{self.value(func)}({given})", P.POSTFIX
        owner = self.typeof(func.obj)
        instance = self.method_instance(owner, func, node)
        if instance is not None:
            written = self.program.templates.functions[instance]
            arguments, given_back = self.instance_arguments(node, written)
            own = "" if written.static else f"{self.value(func.obj)}, "
            call = f"{instance}({own}{arguments})"
            return (f"written_after({call}, {given_back})" if given_back else call), P.POSTFIX
        written = self._written_method(func, node)
        if written is not None:  # a dialect's own writing of this method call
            return written
        special = (
            self._typed_method(owner, func, node)
            if owner is not None
            else self._untyped_method(func, node)
        )
        if special is not None:
            return special
        return f"{self.value(func)}({self.arguments(node)})", P.POSTFIX

    def _written_method(self, func: Member, node: Call) -> Out | None:
        """A method call the dialect writes itself, as it may write a function call: one whose
        answer is not the library object's - ``gInterpreter->ToString(t, v)``, ROOT's value
        printing, which reads a value rather than asking the interpreter anything."""
        hook = active().member_calls.get(func.name)
        if hook is None:
            return None
        found = hook(self, func, node)
        return None if found is None else found

    def _untyped_method(self, func: Member, node: Call) -> Out | None:
        """A method of an object whose type is not known, that only one kind of object has."""
        if node.args or func.arrow:
            return None
        if func.name == "c_str":
            # Only a std::string has c_str(), and a std::string is a str here, whoever made it.
            return f"cstr({self.value(func.obj)})", P.POSTFIX
        if func.name in ("release", "get"):
            # A unique_ptr's: what it holds, unless the object has a method of its own by name.
            return f"pointee({self.value(func.obj)}, {func.name!r})", P.POSTFIX
        if func.name in ("empty", "size", "length"):
            # A std::string or container a library handed back is a str or a list here.
            return f"std_member({self.value(func.obj)}, {func.name!r})", P.POSTFIX
        if func.name == "what":
            return f"what_of({self.value(func.obj)})", P.POSTFIX
        return None

    def _typed_method(self, owner: CType, func: Member, node: Call) -> Out | None:
        """A member of a string, a smart pointer or an exception, rewritten as Python's.

        ``e.what()`` is asked of whatever was caught, and a library's error is caught as the
        Python exception it raised, which has a message and no ``what``: so it is asked
        through the runtime, whatever class the ``catch`` named.
        """
        if owner.is_string and not owner.dims:
            return self._string_method(func, node)
        if owner.pointer == 1 and owner.name in STRINGS and not owner.dims:
            # ``p->size()`` of a ``std::string *``: the kit keeps the string in the cell ``p``
            # is, so the member is asked of the cell's value.
            return self._string_method(func, node, f"{self.value(func.obj)}.value")
        if owner.is_smart and not func.arrow:
            return self._smart_method(func, node)
        if func.name == "what" and not node.args and not func.arrow:
            return f"what_of({self.value(func.obj)})", P.POSTFIX
        if _is_atomic(owner) and func.name in ("compare_exchange_strong", "compare_exchange_weak"):
            return self._compare_exchange(func, node)
        found = self._nonvirtual(owner, func, node)
        return found if found is not None else self._pointed_get(owner, func, node)

    def _pointed_get(self, owner: CType, func: Member, node: Call) -> Out | None:
        """``p.get()`` of a pointer to a class: what the pointer designates, which is the
        object itself - a dialect's field maker hands back the object a field holds, and a
        program writes a record into that memory through ``get``.
        """
        if func.name != "get" or func.arrow or node.args or owner.pointer != 1:
            return None
        if self.program.classes.get(owner.name) is None:
            return None
        return self.expr(func.obj)

    def _compare_exchange(self, func: Member, node: Call) -> Out | None:
        """``a.compare_exchange_strong(expected, desired)``: C++ takes ``expected`` by
        reference and, when the exchange fails, writes the value the atomic was seen to
        hold into it, as libc++ does. Python hands the call a copy of the variable's
        value, so the variable's place in the call is taken by a cell and the variable
        takes the cell's value once the call has run - the arrangement
        :meth:`text_written` makes for the text a ``sscanf`` writes into a ``char[]``.
        """
        if not node.args:
            return None
        name = self.local_name(node.args[0])
        if name is None:
            return None
        held = self.fresh("ref")
        cell = f"{held} := Cell({self.value(node.args[0])})"
        given = self.argument_list(node.args, (), {0: cell})
        return f"written_after({self.value(func)}({given}), {name} := {held}.value)", P.POSTFIX

    def _nonvirtual(self, owner: CType, func: Member, node: Call) -> Out | None:
        """A pointer or reference calls the declared class's non-virtual member.

        A method overriding a virtual remains virtual even if the override omits
        the keyword. Python's ordinary bound method then does the right thing.
        """
        info = self.program.classes.get(owner.name)
        if info is None or func.name not in info.methods:
            return None
        own = info.methods[func.name]
        if any(f.static or f.body is None or f.template for f in own):
            return None
        if any(f.virtual for c in self._lineage(info) for f in c.methods.get(func.name, [])):
            return None
        # A reference's type is its referent in an expression. Leave ordinary
        # calls alone when no derived class hides this particular member.
        if not any(
            func.name in other.methods and info in self._lineage(other)[1:]
            for other in self.program.classes.values()
        ):
            return None
        symbol = self._class_member(owner.name, func.name)
        assert symbol is not None
        args = ", ".join(filter(None, (self.value(func.obj), self.arguments(node))))
        return f"{symbol.py}({args})", P.POSTFIX

    def _lineage(self, info: ClassInfo) -> list[ClassInfo]:
        """``info`` and the macro's classes it derives from, nearest first."""
        found = [info]
        for base in info.decl.bases:
            other = self.program.classes.get(base.ctype.name)
            if other is not None and other not in found:
                found.extend(self._lineage(other))
        return found

    def _string_method(self, func: Member, node: Call, obj: str | None = None) -> Out:
        obj = self.value(func.obj) if obj is None else obj
        args = [self.value(arg) for arg in node.args]
        rewrite = STRING_METHODS.get(func.name) or active().string_methods.get(func.name)
        if rewrite is None:
            raise self.refuse(f"std::string::{func.name}()", node)
        return rewrite(obj, args), P.POSTFIX

    def _smart_method(self, func: Member, node: Call) -> Out:
        """A member of a smart pointer: what it holds - and for ``release()``, that given
        up, which C++ answers while emptying the holder in the one call.

        The holder is the variable itself here, so ``release()`` takes the value first and
        then empties it, as the one expression the call is: :func:`~.runtime.cstdio.written_after`
        carries the assignment, the same wrapping a reference parameter's cell is given
        back with.  A holder no walrus can assign - a member of another object - keeps the
        value alone, since the translation has no expression that empties it.
        """
        if func.name == "release":
            holder = self.local_name(func.obj)
            if holder is not None:
                return f"written_after({holder}, ({holder} := None))", P.POSTFIX
        if func.name == "use_count":
            return f"getattr({self.value(func.obj)}, '_cxx_use_count', 1)", P.POSTFIX
        if func.name in ("get", "release", "operator->"):
            return self.expr(func.obj)
        raise self.refuse(f"the smart pointer's {func.name}() where its result is used", node)

    # -- assigning through a returned reference ------------------------------------

    def call_assignment(self, node: Assign, result: bool = True) -> str:
        """``f(i) = v``: what the call returns a reference to, written through the runtime."""
        target = node.target
        assert isinstance(target, Call)
        if node.op != "=" and not all(_plain(arg) for arg in target.args):
            return self._compound_call(node, target, result)
        func = target.func
        into = isinstance(func, Name) and self._names_class(func)
        value = self._called_value(node, into)
        args = _tuple([self.value(arg) for arg in target.args])
        if isinstance(func, Member):
            return self._method_assignment(func, target, args, value)
        self._own_reference(func, "its operator()", node)
        if into:
            # ``Column(a, 0) = 1.0``: a temporary built, and assigned into.
            return f"assign_into({self.value(target)}, {value})"
        if isinstance(func, Name) and func.parts == ["std", "tie"] and not self.symbol(func):
            return self._tie_assignment(func, target, value)
        if isinstance(func, Name) and func.parts == ["std", "get"] and not self.symbol(func):
            written = self._through_reference_tuple(func, target)
            if written is not None:
                call = f"assign_call({self.at(func, P.POSTFIX)}, {args}, {value})"
                return f"written_after({call}, {written})"
        return f"assign_call({self.at(func, P.POSTFIX)}, {args}, {value})"

    def _through_reference_tuple(self, func: Name, target: Call) -> str | None:
        """``std::get<0>(t) = v`` where ``t`` was made by ``std::forward_as_tuple``: the
        declared name the tuple's cell stands for takes the value once the call has
        written it, which is the reference C++'s tuple keeps."""
        if len(target.args) != 1 or not isinstance(target.args[0], Name):
            return None
        held = self.reference_tuples.get(self.value(target.args[0]))
        if held is None or not func.targs:
            return None
        index = func.targs[0]
        if isinstance(index, CType) or index is None:
            return None
        at = int(getattr(index, "value", index))
        name = held.get(at)
        if name is None:
            return None
        return f"{name} := {self.value(target.args[0])}[{at}].value"

    def _tie_assignment(self, func: Name, target: Call, value: str) -> str:
        """``std::tie(a, b) = pair``: the targets take their parts. The callee is handed a
        cell in each plain name's place and the name takes the cell's value back once the call
        has run - the one way Python can hand a callee a place to write, and the same idiom
        the text writers and the atomic exchanges use. A member of an object cannot be a
        walrus target, so its :class:`~.std.cells.AttrRef` writes the member itself.
        A name the program did not declare (``std::ignore``) goes as it is."""
        cells, given_back = [], []
        for index, arg in enumerate(target.args):
            held = f"tie_{index}"
            name = self.local_name(arg) if isinstance(arg, Name) else None
            if name is not None:
                cells.append(f"{held} := Cell({self.value(arg)})")
                given_back.append(f"{name} := {held}.value")
                continue
            reference = self._name_reference(arg) if isinstance(arg, Name) else None
            cells.append(reference if reference is not None else self.value(arg))
        call = f"assign_call({self.at(func, P.POSTFIX)}, ({', '.join(cells)}), {value})"
        return f"written_after({call}, {', '.join(given_back)})" if given_back else call

    def _called_value(self, node: Assign, into: bool) -> str:
        """What ``f(i) = v`` stores. ``Column(a, 0) = x`` - ``into`` a temporary - goes to the
        temporary's own operator=, which takes ``x`` as it is (a vector written into a matrix's
        column), so ``x`` is not first made into the temporary's class."""
        if into and node.op == "=":
            return self.value(node.value)
        return self.assigned_value(node)

    def _compound_call(self, node: Assign, target: Call, result: bool) -> str:
        """``v(v.GetUpb()) += 1``: the call's arguments evaluated once, not once to read and
        again to write - through a reference to what it returns, which the runtime reads and
        writes back. The right side goes first, as C++17 sequences ``E1 op= E2``."""
        reference = self._call_reference(target, node)
        return self.assigned_reference(node, reference) + (".value" if result else "")

    def _call_reference(self, target: Call, node: Assign) -> str:
        """What reads and writes, as ``.value``, the reference ``target`` returns."""
        func = target.func
        args = _tuple([self.value(arg) for arg in target.args])
        if isinstance(func, Member):
            self._own_reference(func.obj, f"its method {func.name}", target)
            obj = self.value(func.obj)
            at = self._element_at(func, target)
            if at is not None:
                return f"ItemRef({obj}, {at})"
            return f"CallRef({obj}, {args}, {func.name!r})"
        self._own_reference(func, "its operator()", node)
        if isinstance(func, Name) and self._names_class(func):
            return f"HeldRef({self.value(target)})"
        return f"CallRef({self.at(func, P.POSTFIX)}, {args})"

    def _method_assignment(self, func: Member, target: Call, args: str, value: str) -> str:
        """``obj.m(args) = v``: an element for ``at``, else through the runtime's ``Set``/copy."""
        self._own_reference(func.obj, f"its method {func.name}", target)
        obj = self.value(func.obj)
        at = self._element_at(func, target)
        if at is not None:
            return f"set_item({obj}, {at}, {value})"
        return f"assign_method({obj}, {func.name!r}, {args}, {value})"

    def _element_method(self, func: Member, target: Call) -> bool:
        """``v.at(i)`` or a reader's ``At(i)``: an element of the object, stored as one."""
        return self._element_at(func, target) is not None

    def _element_at(self, func: Member, target: Call) -> str | None:
        """The element an accessor names, as an index: ``at(i)``, and ``front()``/``back()``.

        C++'s ``front`` and ``back`` answer the element itself, so ``v.front() = x`` writes
        into the vector - which is what ROOT's own snapshot test does to the first of the
        differences it compares - and so does a compound assignment through either.
        """
        reader = self.reader_method(func, "array")
        at_reader = func.name == "At" and reader is not None and reader.scalar
        if (func.name == "at" or at_reader) and len(target.args) == 1:
            return self.value(target.args[0])
        if target.args:
            return None
        return {"front": "0", "back": "-1"}.get(func.name)

    def _names_class(self, func: Name) -> bool:
        symbol = self.symbol(func)
        if symbol is not None:
            return symbol.kind == "class"
        return looks_like_type(func.parts, set(self.program.classes))

    def _own_reference(self, obj: Expr, what: str, node: Expr) -> None:
        """Refuse a reference one of the macro's own classes returns: Python returns a value."""
        found = self.typeof(obj)
        if found is not None and found.name in self.program.classes:
            why = f"assigning to what the macro's class {found.name} returns from {what}"
            raise self.refuse(why, node)

    # -- converting stores ---------------------------------------------------------

    def store(self, ctype: CType | None, node: Expr) -> str:
        """``node`` as stored into a ``ctype``: converted as C converts on assignment."""
        if ctype is None or ctype.is_array:
            return self.value(node)
        if isinstance(node, InitList) and node.ctype is None:
            if is_container(ctype):
                # ``fVec = {17., 18.}`` where ``fVec`` is a ``std::vector``: C++ picks the
                # container's ``initializer_list`` assignment, so the target stays one.
                return self.filled_container(ctype, node.items)
            if ctype.scalar:
                return self.store(ctype, node.items[0]) if node.items else zero(ctype)
        if ctype.scalar:
            return self._arithmetic_store(ctype, node)
        return self._object_store(ctype, node)

    def _object_store(self, ctype: CType, node: Expr) -> str:
        """``node`` stored into an object: a string class made of a C string, built to be
        converted, copied - which Python would otherwise share - or shared as it is; a pointer
        to an object set to ``0`` is null, which ``if (p)`` then finds it to be."""
        streamed = self._rest_of_a_stream(ctype, node)
        if streamed is not None:
            return streamed
        built = self._built_from(ctype, node)
        if built is not None:
            return built
        if self._copied(ctype, node):
            return f"value_copy({self.value(node)})"
        if ctype.is_object_pointer and isinstance(node, Name) and self.symbol(node) is None:
            # ``TDirectory *d = gDirectory;``: the pointer as it is now, not a library global
            # that follows what is current.
            return f"pointer_now({self.value(node)})"
        return self.value(node)

    def _rest_of_a_stream(self, ctype: CType, node: Expr) -> str | None:
        """``s = std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>())``:
        the rest of the stream, which is what the two iterators mean and what the *declaration*
        form of the same construction already answered (``emit_vars._string_of``)."""
        if ctype.pointer or not ctype.is_string or not isinstance(node, Call) or not node.args:
            return None
        stream = _streambuf(node.args[0])
        return None if stream is None else f"stream_rest({self.value(stream)})"

    def _built_from(self, ctype: CType, node: Expr) -> str | None:
        """``node`` as the object ``ctype`` builds of it, or ``None`` when it builds none."""
        braced = self._from_a_braced_list(ctype, node)
        if braced is not None:
            return braced
        if _is_null(node) and (ctype.pointer or node.kind == "null"):
            # ``char *p = 0`` is the null pointer as much as ``TObject *o = 0`` is: ROOT's own
            # MainEvent.C leaves an unused argument null and asks ``if (arg)`` before using it.
            # The null keyword is null whatever it is stored into - a holder the kit keeps as
            # the object a pointer holds is null by it, and ``None`` is what a later
            # ``writer.reset()`` and the scope's end ask it for. A zero is not: into a class it
            # is that class's own value, ``TVectorT::operator=(Element)``, which portfolio.C
            # sets a whole vector through, and only a pointer converts it to null.
            return "None"
        if self._made_string(ctype, node):
            held = self.constructor_arguments(ctype, [node])
            return f"{self.host_name(ctype.name.split('::'))}({held})"
        if self._converted_from_pointer(ctype, node) or self._converted_from_class(ctype, node):
            return f"{self.class_expr(ctype)}({self.value(node)})"
        if self._built_from_a_value(ctype, node):
            return f"{self.class_expr(ctype)}({self.value(node)})"
        return None

    def _from_a_braced_list(self, ctype: CType, node: Expr) -> str | None:
        """``p = {1, 2}`` of a class: C++ builds a ``P`` from the braced list and assigns it, so
        the variable keeps its class where a Python list would have taken its place."""
        if not isinstance(node, InitList) or node.ctype is not None or ctype.pointer:
            return None
        return f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, node.items)})"

    def _made_string(self, ctype: CType, node: Expr) -> bool:
        """Is a C string stored into one of the dialect's string classes - ``TString s;
        s = "a"`` - which builds one of the class rather than make the variable a ``str``? What
        a library's method answers may be one too, and a class built of its own is the copy that
        C++ assigns."""
        if ctype.pointer or ctype.name not in active().string_classes:
            return False
        found = self.typeof(node)
        return found is None or found.is_string or found.is_char

    def _converted_from_pointer(self, ctype: CType, node: Expr) -> bool:
        """Is ``T x = p`` - or ``x = p`` - an object built from a pointer by ``T``'s converting
        constructor or assignment? A pointer can be nothing else to an object held by value."""
        if _not_by_value(ctype):
            return False
        found = self.typeof(node)
        return found is not None and found.is_object_pointer and not found.is_smart

    def _converted_from_class(self, ctype: CType, node: Expr) -> bool:
        """Is ``T x = v`` a ``T`` built out of a class that is neither ``T`` nor one of its bases?

        C++ copy-initialisation of a ``T`` from another class type is ``T``'s converting
        constructor - ``TMatrixD m = THaarMatrixD(order)``, which forces the lazy matrix into
        the one built here - or no C++ at all, so building the ``T`` is what the macro meant;
        sharing the object, which Python would do, is neither.
        """
        if _not_by_value(ctype):
            return False
        found = self.typeof(node)
        if found is None or found.pointer or not found.is_class:
            return False
        return not self._same_class(ctype, found)

    def _same_class(self, ctype: CType, found: CType) -> bool:
        """Is ``found`` the class ``ctype`` names, or one the program derives from it?

        The walk goes up ``found``'s first bases, which ends because C++ has no cycle of them.
        """
        tail = ctype.name.split("::")[-1]
        name: str | None = found.name
        while name is not None:
            if name.split("::")[-1] == tail:
                return True
            name = self._first_base(name)
        return False

    def _built_from_a_value(self, ctype: CType, node: Expr) -> bool:
        """Is ``T x = v`` a ``T`` of a wrapper class the dialect builds from a value of any type
        at all - a result holding what a function answered?

        C++ picks the wrapper's constructor from ``v``'s own type, which nothing here infers, so
        the wrapper is built of the value itself: a plain number standing in for it would leave
        ``x.Inspect()`` asking a number, and ``x`` still unchecked.
        """
        if _not_by_value(ctype) or active().wrapped_values.match(ctype.name) is None:
            return False
        found = self.typeof(node)
        return found is None or not self._same_class(ctype, found)

    def _first_base(self, name: str) -> str | None:
        """The class ``name``'s first base, or ``None`` when the program declares none."""
        info = self.program.classes.get(name.split("::")[-1])
        bases = [base.ctype.name for base in info.decl.bases] if info is not None else []
        return bases[0] if bases else None

    def _copied(self, ctype: CType, node: Expr) -> bool:
        """Is ``T b = a`` a copy of an object - which Python would otherwise share, not copy?"""
        return _copy_store(ctype, node, self.typeof(node)) or self._held_by_value(ctype, node)

    def _held_by_value(self, ctype: CType, node: Expr) -> bool:
        """Is ``node`` an element - ``v[0]``, ``v.at(0)``, ``v.front()`` - of a container of the
        program's class ``ctype``? The container has the element still, so a variable made of
        it is another object."""
        if isinstance(node, Call) and isinstance(node.func, Member):
            holder = node.func.obj if node.func.name in ELEMENTS else None
        else:
            holder = node.obj if isinstance(node, Index) else None
        owner = self.typeof(holder) if holder is not None else None
        if owner is None or owner.pointer or owner.dims or not is_container(owner):
            return False
        kind = owner.args[-1 if owner.name.endswith("map") else 0] if owner.args else None
        if not isinstance(kind, CType) or kind.pointer or ctype.pointer or ctype.reference:
            return False
        named = self.own_class(kind)
        return named is not None and named == self.own_class(ctype)

    def _arithmetic_store(self, ctype: CType, node: Expr) -> str:
        source = self.typeof(node)
        if ctype.is_bool:
            return self._bool_store(source, node)
        if ctype.integral:
            return self._integral_store(ctype, source, node)
        if ctype.name == "float":
            value = self.value(node)
            return value if self.single(node) else f"f32({value})"
        return self._double_store(source, node)

    def _bool_store(self, source: CType | None, node: Expr) -> str:
        if source is not None and source.is_bool:
            return self.value(node)
        return f"bool({self.condition(node)})"

    def _double_store(self, source: CType | None, node: Expr) -> str:
        if isinstance(node, Literal) and node.kind in ("int", "char"):
            return repr(float(node.value))
        if source is not None and (source.integral or self._converts(source)):
            return f"float({self.value(node)})"
        return self.value(node)

    def _converts(self, source: CType) -> bool:
        """Is ``source`` a class of the program's that converts itself to a number?"""
        info = self.program.classes.get(source.name) if not source.pointer else None
        return info is not None and any(conversion(name) for name in info.methods)

    def _integral_store(self, ctype: CType, source: CType | None, node: Expr) -> str:
        if source is not None and source.name == ctype.name and source.scalar:
            return self.value(node)
        if isinstance(node, Literal) and node.kind in ("int", "char", "bool"):
            return str(_wrapped(int(node.value), ctype))
        return self._narrowed(ctype, self._whole(ctype, source, node), source)

    def _whole(self, ctype: CType, source: CType | None, node: Expr) -> str:
        """``node`` as a whole number, which its type's width may narrow yet."""
        if source is None:
            whole = "integer_cast({})" if self._may_be_address(node) else "int({})"
        elif not source.pointer and source.name in self.program.classes:
            return self._converted(ctype, source, node)
        else:
            whole = "{}" if _plain_integer(source) else "int({})"
        # What narrows a number makes a whole one of it first
        narrows = ctype.name in WRAPS and whole == "int({})"
        return self.value(node) if narrows else whole.format(self.value(node))

    def _converted(self, ctype: CType, source: CType, node: Expr) -> str:
        """An object of a class of the program's as the whole number its ``operator`` makes.

        The class converts to a number only by an operator of its own (or one it inherits):
        C++ refuses the cast outright where there is none, so the translation says so rather
        than leaving Python's ``int()`` to fail at run. The conversion makes the whole number
        first - by whatever operator the class has - and the target's width narrows it after,
        as C++ narrows a converted value.
        """
        dunders = self._number_conversions(source)
        for dunder, whole in WHOLE_BY.items():
            if dunder in dunders:
                return whole.format(self.value(node))
        raise self.refuse(
            f"a conversion of {source.name} to {ctype.name}, which the class does not "
            f"declare - no operator of its own or of a base converts to a number, and "
            f"C++ refuses the same cast; cast a member, or give the class an "
            f"operator {ctype.name}",
            node,
        )

    def _narrowed(self, ctype: CType, whole: str, source: CType | None = None) -> str:
        """The whole number ``whole`` as a ``ctype`` keeps it."""
        wrap = WRAPS.get(ctype.name) or self._narrowing(ctype, source)
        return whole if wrap is None else f"{wrap}({whole})"

    def _narrowing(self, ctype: CType, source: CType | None) -> str | None:
        """The wrap storing a value of ``source`` into ``ctype`` makes where the source's width
        is the greater: C++ keeps the low bits of a ``long`` stored in an ``int``, which a NumPy
        array of that width refuses outright rather than truncating."""
        if source is None or not source.integral or source.pointer or not ctype.integral:
            return None
        wrap = NARROWING.get(ctype.name)
        if wrap is None:
            return None
        given, kept = size_of(source, self.program), size_of(ctype, self.program)
        if given is None or kept is None or given <= kept:
            return None
        return wrap

    def _may_be_address(self, node: Expr) -> bool:
        """Is ``node`` a call of a library's method that answers a pointer as a number?"""
        return (
            isinstance(node, Call)
            and isinstance(node.func, Member)
            and node.func.name in active().addresses
        )

    def _number_conversions(self, source: CType) -> frozenset[str]:
        """The number conversions a class of the program's declares, its bases' inherited
        with its own: the dunders the translation gives them - ``__int__``, ``__float__``,
        ``__bool__``."""
        info = self.program.classes.get(source.name)
        if info is None:
            return frozenset()
        found = {dunder for name in info.methods if (dunder := _dunder_of(name)) is not None}
        for base in info.decl.bases:
            found |= self._number_conversions(base.ctype)
        return frozenset(found)


def _plain_integer(source: CType | None) -> bool:
    return source is not None and source.integral and not source.is_bool


def _wrapped(value: int, ctype: CType) -> int:
    bits = {"u8": 8, "i8": 8, "u16": 16, "i16": 16, "u32": 32, "u64": 64}
    wrap = WRAPS.get(ctype.name)
    if wrap is None:
        return value
    width = bits[wrap]
    value &= (1 << width) - 1
    if wrap.startswith("i") and value >> (width - 1):
        value -= 1 << width
    return value


def _runtime_method(name: str) -> Callable[[str, list[str]], str]:
    """A string member the runtime has a function of the same name for, the string first."""
    return lambda obj, args: f"{name}({', '.join([obj, *args])})"


def _streambuf(node: Expr) -> Expr | None:
    """The stream ``std::istreambuf_iterator<char>(f)`` iterates over, if ``node`` is one."""
    if not (isinstance(node, Call) and isinstance(node.func, Name) and len(node.args) == 1):
        return None
    return node.args[0] if node.func.last.split("<")[0] == "istreambuf_iterator" else None


#: ``std::string``'s members, as the Python over a ``str`` that does what each does.
STRING_METHODS: dict[str, Callable[[str, list[str]], str]] = {
    "c_str": lambda obj, args: f"cstr({obj})",
    "data": lambda obj, args: obj,
    "size": lambda obj, args: f"len({obj})",
    "capacity": lambda obj, args: f"capacity({obj})",
    "length": lambda obj, args: f"len({obj})",
    "empty": lambda obj, args: f"(len({obj}) == 0)",
    "substr": lambda obj, args: f"substr({', '.join([obj, *args])})",
    "find": lambda obj, args: f"find({', '.join([obj, *args])})",
    "rfind": lambda obj, args: f"rfind({', '.join([obj, *args])})",
    **{
        name: _runtime_method(name)
        for name in ("find_first_of", "find_last_of", "find_first_not_of", "find_last_not_of")
    },
    "compare": lambda obj, args: f"str_compare({', '.join([obj, *args])})",
    "at": lambda obj, args: f"char_at({obj}, {args[0]})",
    "front": lambda obj, args: f"char_at({obj}, 0)",
    "back": lambda obj, args: f"char_at({obj}, len({obj}) - 1)",
    "begin": lambda obj, args: "0",
    "cbegin": lambda obj, args: "0",
    "end": lambda obj, args: f"len({obj})",
    "cend": lambda obj, args: f"len({obj})",
    "starts_with": lambda obj, args: f"{obj}.startswith({args[0]})",
    "ends_with": lambda obj, args: f"{obj}.endswith({args[0]})",
    "contains": lambda obj, args: f"({args[0]} in {obj})",
}
