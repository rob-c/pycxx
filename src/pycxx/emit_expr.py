"""C++ operators as Python, with C's semantics written out where Python's differ.

The operators Python shares with C are written as they are, bracketed by
Python's precedence rather than C's. The ones that differ get the runtime's
help, chosen by the types :mod:`xrdroot.pycxx.infer` found: ``/`` of two
integers is ``idiv``, ``%`` is ``imod``, ``&&`` is ``and`` - wrapped in
``bool`` where its value, not its truth, is used - a pointer compared with
``0`` is compared with ``None``, ``p++`` inside an expression is a walrus.

Arithmetic C does in ``float`` - ``+``, ``-``, ``*`` and ``/`` of floats, or
of a float and an integer - is rounded to single precision after every
operation, as compiled C++ rounds it: ``pz = px*px + py*py`` of three
``float`` is ``f32(f32(px * px) + f32(py * py))``, not the sum in double
rounded once, which differs in the last bit a fifth of the time - and sums
of such values squared by more.
Python's double arithmetic on two single-precision values rounds exactly as
single precision would, so rounding each result is all it takes.

A product added to or taken from something in the same expression is one call,
``fmuladd(a, b, c)``, because clang contracts the two operations into a fused
multiply-add that rounds once - on the machines where it does, which the call
decides when it runs (:mod:`xrdroot.cppstd.contraction`). Where the translation
cannot type the operands - a library's call is among them - the call is
``fmuladd_any``, which fuses them if they turn out to be numbers.
"""

from __future__ import annotations

import keyword
from collections.abc import Callable as Callable
from typing import Any as Any
from typing import ClassVar as ClassVar

from .base import Out as Out
from .base import P as P
from .ctype import FLOATING as FLOATING
from .ctype import INTEGRAL as INTEGRAL
from .ctype import STRINGS as STRINGS
from .ctype import CType as CType
from .dialect import active as active
from .emit_names import NameEmitter as NameEmitter
from .errors import Refusal as Refusal
from .freeops import UNARY as FREE_UNARY
from .infer import is_elementwise as is_elementwise
from .infer import is_predicate as is_predicate
from .infer import pair_half as pair_half
from .instantiate import sequence_ints as sequence_ints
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
    Comma as Comma,
)
from .nodes import (
    Delete as Delete,
)
from .nodes import (
    Expr as Expr,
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
    New as New,
)
from .nodes import (
    SizeOf as SizeOf,
)
from .nodes import (
    Ternary as Ternary,
)
from .nodes import (
    This as This,
)
from .nodes import (
    Throw as Throw,
)
from .nodes import (
    TypeId as TypeId,
)
from .nodes import (
    Unary as Unary,
)
from .operators import DUNDERS as DUNDERS
from .operators import python_operator as python_operator
from .program import _same_type as _same_type
from .program import by_reference as by_reference
from .program import walk as walk
from .sizes import layout as layout
from .symbols import Scope as Scope
from .symbols import member_name as member_name
from .traits import resolved as resolved
from .typeids import polymorphic as polymorphic
from .typeids import qualified_names as qualified_names
from .typeids import spelled as spelled

#: An operand of a fused multiply-add, and whether it is negated.
Signed = tuple[Expr, bool]

__all__ = ["ExprEmitter", "COMPARISONS", "CONTAINERS", "is_container", "zero"]

#: The standard containers, which are built from a Python list of what a braced list holds - the
#: associative ones of the hashed and multi- families included, since C++ picks the
#: ``initializer_list`` constructor for a braced list whatever the container's ordering is.
CONTAINERS = (
    "vector",
    "list",
    "deque",
    "set",
    "array",
    "map",
    "unordered_map",
    "multiset",
    "multimap",
    "unordered_set",
    "unordered_multiset",
    "unordered_multimap",
    "forward_list",
    "initializer_list",
)
#: Those built of a list alone, as ``std::vector{a, b}``, by the type of what is in it.
DEDUCING = ("vector", "deque", "list", "set", "multiset")

#: C's comparison operators, which are Python's.
COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})

#: The runtime helper for ``/`` and ``%`` by what the operands are known to be.
DIVISIONS = {
    ("/", "integral"): "idiv",
    ("/", "unknown"): "div",
    ("%", "integral"): "imod",
    ("%", "floating"): "fmod",
    ("%", "unknown"): "mod",
}

#: The operators whose result in ``float`` is rounded to a float.
SINGLE = frozenset({"+", "-", "*", "/"})

#: The operators that change what they are applied to.
STEPS = frozenset({"++", "--"})

#: The shape of a multiply-add that ``fmuladd_any`` takes when told no other: its default.
PLAIN_FORM = "a*b+c"

#: The operators whose Python is C's own, and their Python precedence.
PLAIN = {
    "+": P.ADD,
    "-": P.ADD,
    "*": P.MUL,
    "&": P.BITAND,
    "|": P.BITOR,
    "^": P.XOR,
    "<<": P.SHIFT,
    ">>": P.SHIFT,
}


def _acts(node: Expr) -> bool:
    """Is there a call in ``node``, or anything else that may change what another reads?"""
    return any(
        isinstance(one, (Call, New, Assign)) or (isinstance(one, Unary) and one.op in STEPS)
        for one in walk(node)
    )


def _addend_leading(first: str, second: str, addend: str) -> list[str]:
    """A multiply-add's operands by name, which Python works out in the order written."""
    return [f"c={addend}", f"a={first}", f"b={second}"]


def is_container(ctype: CType) -> bool:
    """Is ``ctype`` a container, which a braced list fills element by element - C++ picks its
    ``initializer_list`` constructor over any other for ``T{a, b}``?"""
    last = ctype.name.split("::")[-1]
    return last in CONTAINERS or last in active().containers


#: The two members of a ``std::pair``, in the order of its template arguments.
HALVES = ("first", "second")


def _held_type(container: CType) -> CType | None:
    """What indexing a container gives: a map's value, any other's element."""
    at = 1 if container.name.split("::")[-1] in ("map", "unordered_map") else 0
    held = container.args[at] if len(container.args) > at else None
    return held if isinstance(held, CType) else None


#: The integers a pointer fits in, which a program casts one to: ``Long_t``, ``size_t``.
POINTER_WIDE = frozenset({"long", "unsigned long", "long long", "unsigned long long"})


def _addressing(ctype: CType | None) -> bool:
    """Is a value of this type a pointer, or an array that decays to one?"""
    return ctype is not None and (ctype.is_pointer or ctype.is_array)


def _takes_an_address(node: Expr) -> bool:
    """Is this expression ``&x`` itself, the address of a variable rather than its value?"""
    return isinstance(node, Unary) and node.op == "&"


def _into_numbers(ctype: CType | None) -> bool:
    """Is a value of this type a pointer into an array of numbers or characters, or such an
    array: what the runtime keeps as a view, whose own ``==`` and ``<`` ask about its elements?"""
    if ctype is None or not _addressing(ctype) or ctype.is_object_pointer:
        return False
    return ctype.element().scalar


def _c_string(ctype: CType) -> bool:
    """Is ``ctype`` a pointer to characters - a C string, which is a Python ``str`` here?"""
    chars = ctype.name in ("char", "signed char", "unsigned char")
    return chars and ctype.pointer == 1 and not ctype.dims


def _characters(ctype: CType) -> bool:
    """Does indexing an object of ``ctype`` give a ``char``: a string, or a string class of
    the dialect's - ``TString``?

    A ``char`` array is text here, held as a Python ``str``, so one element of it is read with
    ``char_at``: C's ``c[0]`` is a ``char`` - a number - and comparing it with ``'W'`` asks
    about that number. An array of anything else is indexed as the array it is, its element
    the object itself - ``TString myopt[6]`` holds six strings, so ``myopt[i]`` is one of them
    and not a character of one. A ``char`` array of two dimensions is no text either
    (:attr:`CType.is_string`), its element a row.
    """
    if ctype.is_string:
        return True
    return not ctype.pointer and not ctype.dims and ctype.name in active().string_classes


def _owner_of_data(node: Expr) -> Expr | None:
    """``v`` of ``v.data()``, whose elements the pointer is to; ``None`` of anything else."""
    if isinstance(node, Call) and isinstance(node.func, Member) and node.func.name == "data":
        return node.func.obj
    return None


def _product(operand: Expr) -> tuple[Binary, bool] | None:
    """The product ``operand`` is - looked through one ``-`` in front of it, as clang looks -
    and whether it was negated; ``None`` where it is not a product."""
    negated = isinstance(operand, Unary) and operand.op == "-" and not operand.postfix
    product = operand.operand if isinstance(operand, Unary) and negated else operand
    if not isinstance(product, Binary) or product.op != "*":
        return None
    return product, negated


def _constant(node: Expr) -> bool:
    """Is ``node`` a number written out - which clang folds with another before fusing?"""
    if isinstance(node, Unary) and node.op in ("-", "+") and not node.postfix:
        return _constant(node.operand)
    return isinstance(node, Literal)


def _whole_literal(node: Expr) -> tuple[bool, int] | None:
    """A whole number written out and whether it is negated, or ``None``: ``-1`` is ``(True, 1)``
    as much as a literal is ``(False, 1)``."""
    negated = False
    while isinstance(node, Unary) and node.op in ("-", "+") and not node.postfix:
        negated = negated != (node.op == "-")
        node = node.operand
    if isinstance(node, Literal) and node.kind == "int":
        return negated, node.value
    return None


def _is_null(node: Expr) -> bool:
    return isinstance(node, Literal) and (
        node.kind == "null" or (node.kind == "int" and node.value == 0)
    )


def _joins(ctype: CType | None) -> bool:
    """Is ``ctype`` a string object - a ``std::string``, or one of the dialect's string
    classes - whose ``+`` takes a character, and not a pointer to one or an array of them?"""
    if ctype is None or ctype.pointer or ctype.dims:
        return False
    return ctype.name in STRINGS or ctype.name in active().string_classes


def _single_float(ctype: CType | None) -> bool:
    """Is ``ctype`` a ``float``: the type C++'s conversions take an integer factor to?"""
    return ctype is not None and ctype.floating and ctype.name == "float" and not ctype.pointer


def _is_char(ctype: CType | None) -> bool:
    return ctype is not None and ctype.is_char


def _one_char_one_unknown(left: CType | None, right: CType | None) -> bool:
    """Is one of the two a ``char`` and the other of a type the translation cannot tell?"""
    return (left is None and _is_char(right)) or (_is_char(left) and right is None)


#: The casts that convert a value, which a comparison may make of the values themselves -
#: ``static_cast`` and C's ``(T)x``. A ``reinterpret_cast`` of a pointer, a ``dynamic_cast``
#: and a ``const_cast`` name something else entirely.
VALUE_CASTS = frozenset({"c", "static"})


#: The integral types whose values are a whole number here and nothing else - every one but
#: the ``char``s, of which a character read out of text may be the text itself, which only
#: the runtime's own conversion knows how to make a number of.
WHOLE_SOURCES = frozenset(
    {
        "bool",
        "short",
        "unsigned short",
        "int",
        "unsigned int",
        "long",
        "unsigned long",
        "long long",
        "unsigned long long",
    }
)


def _one_number_per_value(target: CType, source: CType | None) -> bool:
    """Does a cast to ``target`` give a different number to each ``source`` value?

    An integer converting to an integer of at least its width does: a wider type holds every
    value it could be given, and an unsigned one of its own width holds each of them as a
    different number. Narrower, the cast truncates and two values share one number, and a
    ``bool`` collapses every value but zero into one. Of a decimal, where C truncates toward
    zero, two values are one number as well, and of a pointer the cast is an address.
    """
    if source is None or target.pointer or source.pointer:
        return False
    if not (target.integral and source.integral) or target.is_bool:
        return False
    if source.name not in WHOLE_SOURCES:
        return False
    return INTEGRAL.get(target.name, 0) >= INTEGRAL.get(source.name, 0)


def _cast_type(node: Expr) -> CType | None:
    """The type a ``(T *)`` cast names, which is the type of the value it makes - the operand's own
    type is what went in."""
    return node.ctype if isinstance(node, Cast) else None


def _a_cells_address(source: CType | None) -> bool:
    """Is this the type of a **cell holding a pointer** - ``char **`` - whose value read out is an
    address? ``*(char **)proxy->At(i)`` is how a walker hands an object over, and the value is the
    object's address however the declaration spells it."""
    return source is not None and source.name == "char" and source.pointer > 1


def _an_address(source: CType | None) -> bool:
    """Is this type one ``(char *)`` may step by bytes: an object's own pointer, or a ``void *``,
    which is the same address - ``TTree::GetBranchAddress``-style code hands one to a filler that
    steps it by a member's offset. A ``char *`` of its own is already read as a string."""
    if source is None or source.is_string:
        return False
    return source.is_object_pointer or (source.pointer > 0 and source.is_void)


class ExprEmitter(NameEmitter):
    """The emitter's layer for expressions."""

    def _holding_an_address(self, expr: Expr) -> bool:
        """Does this ``char *`` hold an object's address, as the declaration that made it knew?"""
        found = self.symbol(expr) if isinstance(expr, Name) else None
        return found is not None and found.address

    def addressing(self, init: Expr) -> bool:
        """Does this initialiser give an object's **address** rather than text?

        Three shapes are an address: ``(char *)obj`` - of the object itself, a ``void *``, a
        member's pointer - a pointer read out of a cell (``*(char **)cell``, which is how ROOT's own
        ``TBuffer``-style walkers hand an object over), and a pointer that is already one. A call's
        answer, or a literal, is text and is not.
        """
        while isinstance(init, Cast):
            if not (init.ctype.is_string and init.ctype.pointer):
                return False
            init = init.operand
        if isinstance(init, Unary) and init.op == "*":
            return _a_cells_address(_cast_type(init.operand) or self.typeof(init.operand))
        return _an_address(self.typeof(init))

    def call(self, node: Call) -> Out:
        raise NotImplementedError

    def lambda_(self, node: Lambda) -> Out:
        raise NotImplementedError

    def constructor_arguments(self, ctype: CType, args: list[Expr]) -> str:
        raise NotImplementedError

    def filled_container(self, ctype: CType, items: list[Expr]) -> str:
        raise NotImplementedError

    def braced_items(self, ctype: CType, items: list[Expr]) -> str:
        raise NotImplementedError

    def expr(self, node: Any) -> Out:
        return self._EMIT[type(node)](self, node)

    # -- truth ---------------------------------------------------------------

    def cond(self, node: Expr) -> Out:
        """``node`` where C++ tests its truth: pointers against ``None``, ``&&`` as ``and``."""
        if isinstance(node, Binary) and node.op in ("&&", "||"):
            op, level = ("and", P.AND) if node.op == "&&" else ("or", P.OR)
            left = self._truth_at(node.left, level)
            right = self._truth_at(node.right, level + 1)
            return f"{left} {op} {right}", level
        if isinstance(node, Unary) and node.op == "!":
            return self._negation(node)
        if self._null_tested(node) and not isinstance(node, (Binary, Literal)):
            return f"{self.at(node, P.COMPARE + 1)} is not None", P.COMPARE
        return self.expr(node)

    def _null_tested(self, node: Expr) -> bool:
        """Is ``node``'s truth whether it is null: a pointer to an object - or to numbers, an
        array Python cannot take the truth of?"""
        if self.is_pointer(node):
            return True
        found = self.typeof(node)
        numbers = found is not None and found.pointer == 1 and found.arithmetic
        return numbers and found is not None and not found.dims and found.name != "char"

    def _truth_at(self, node: Expr, level: int) -> str:
        text, own = self.cond(node)
        return text if own >= level else f"({text})"

    def _negation(self, node: Unary) -> Out:
        """``!x``: the macro's own ``operator!`` where ``x`` is an object it takes, else C's."""
        if self._free_call(node) is not None:
            return self.expr(node)
        if is_predicate(self.typeof(node.operand)):
            return f"~{self.at(node.operand, P.UNARY)}", P.UNARY
        return self._negated(node.operand)

    def _negated(self, node: Expr) -> Out:
        if self._null_tested(node):
            return f"{self.at(node, P.COMPARE + 1)} is None", P.COMPARE
        return f"not {self._truth_at(node, P.NOT)}", P.NOT

    def condition(self, node: Expr) -> str:
        return self.cond(node)[0]

    # -- binary ----------------------------------------------------------------

    def _free_call(self, node: Binary | Unary) -> Out | None:
        """``a == b`` calling the macro's ``operator==`` defined outside a class, where the
        operands' types are ones it takes; ``None`` where the operator is C++'s own."""
        if "operator" + node.op not in self.free_ops:
            return None
        operands = [node.left, node.right] if isinstance(node, Binary) else [node.operand]
        if isinstance(node, Unary) and node.postfix and node.op in ("++", "--"):
            operands.append(Literal(node.where, "int", 0, "int"))
        chosen = self.free_operator(node.op, [self.typeof(operand) for operand in operands])
        if chosen is None:
            return None
        params = chosen.func.params
        written = tuple(index for index, param in enumerate(params) if by_reference(param.ctype))
        return f"{chosen.py}({self.argument_list(operands, written)})", P.POSTFIX

    def argument_list(self, args: list[Expr], at: tuple[int, ...]) -> str:
        raise NotImplementedError

    def _binary(self, node: Binary) -> Out:
        called = self._free_call(node)
        if called is not None:
            return called
        fused = self.contracted(node)
        if fused is not None:
            return fused
        if node.op in SINGLE and self.single(node):
            return f"f32({self._operation(node)[0]})", P.POSTFIX
        return self._untyped_single(node) or self._operation(node)

    def _untyped_single(self, node: Binary) -> Out | None:
        """``a * b`` with one factor a ``float`` and the other of a type the translation
        cannot name - a library's call, a dereferenced pointer into what it holds - as the
        product C++ makes of it, which :func:`float_product` is: an integer factor is
        converted to ``float``, so ``*i * 0.1f`` of an ``int`` is a ``float`` and not
        Python's product of a float and a double, which differs in the last digits.
        """
        if node.op != "*" or self.typeof(node) is not None:
            return None
        left, right = self.typeof(node.left), self.typeof(node.right)
        if not (_single_float(left) and right is None):
            if not (_single_float(right) and left is None):
                return None
        operands = [self.value(node.left), self.value(node.right)]
        return f"float_product({', '.join(operands)})", P.POSTFIX

    def contracted(self, node: Binary) -> Out | None:
        """``a * b + c`` as the one fused multiply-add clang contracts it into, or ``None``.

        Clang fuses a ``+`` or ``-`` of floating type with a product that is directly one of
        its operands - the left one first - of the same type: not a product converted on
        the way, nor one of two constants, which it folds first. ``a * b - c`` is
        ``fmuladd(a, b, -c)``, ``c - a * b`` is ``fmuladd(-a, b, c)``, and ``-(a * b)`` is
        looked through as clang looks through it. Whether the call fuses is the machine's
        (:mod:`xrdroot.cppstd.contraction`), so the translation is the same everywhere.
        """
        parts = self.contraction(node)
        if parts is None:
            return self._loosely_contracted(node)
        first, second, addend = parts
        found = self.typeof(node)
        call = "fmuladdf" if found is not None and found.name == "float" else "fmuladd"
        pick = self._doubled if call == "fmuladd" else self._signed
        operands = [pick(*first), pick(second, False), pick(*addend)]
        if self._addend_first(node, addend[0]):
            operands = _addend_leading(*operands)
        return f"{call}({', '.join(operands)})", P.POSTFIX

    def _loosely_contracted(self, node: Binary) -> Out | None:
        """A multiply-add the translation cannot type - a library's call among its operands -
        as the one call that fuses it if its operands turn out to be numbers, or ``None``.

        ``fmuladd_any(a, b, c)`` is told the shape the three were written in, where that is
        not ``a * b + c``, because what they are is only known when it runs: operands that
        are not numbers are multiplied and added exactly as they were written.
        """
        parts = self.loose_contraction(node)
        if parts is None:
            return None
        first, second, addend, form = parts
        operands = [self.value(first), self.value(second), self.value(addend)]
        if self._addend_first(node, addend):
            operands = [*_addend_leading(*operands), f'form="{form}"']
        elif form != PLAIN_FORM:
            operands.append(f'"{form}"')
        return f"fmuladd_any({', '.join(operands)})", P.POSTFIX

    def _addend_first(self, node: Binary, addend: Expr) -> bool:
        """Must the ``addend`` of a multiply-add be worked out before its factors? It is where
        it is written first, as clang goes from left to right, and where what the product
        calls may make a difference to it: ``r->Exp(t) + r->Rndm() * w`` takes two draws of
        one stream, and the first is the exponential's."""
        if node.compound or addend is not node.left or not _acts(node.right):
            return False
        return _acts(addend) or any(self._shared(one) for one in walk(addend))

    def _shared(self, node: object) -> bool:
        """Does ``node`` read what a function called may write: anything but a local's value?"""
        if isinstance(node, Name):
            symbol = self.lookup(node.last)
            return symbol is not None and symbol.kind not in ("local", "param")
        return isinstance(node, (Member, Index))

    def loose_contraction(self, node: Binary) -> tuple[Expr, Expr, Expr, str] | None:
        """The two factors, the addend and the shape of a multiply-add clang may have fused
        and the translation cannot tell: the sum's type is unknown, and nothing in it is
        known to be other than a number. The left product is the one taken, as clang takes
        it; ``None`` where there is no such product."""
        if node.op not in ("+", "-") or self.typeof(node) is not None:
            return None
        sides = ((node.left, node.right, "a*b{}c"), (node.right, node.left, "c{}a*b"))
        for operand, other, shape in sides:
            found = self._loose_factors(operand)
            if found is not None and self._may_be_double(other):
                form = shape.format(node.op)
                negated = form.replace("a*b", "-(a*b)")
                return found[0], found[1], other, negated if found[2] else form
        return None

    def _loose_factors(self, operand: Expr) -> tuple[Expr, Expr, bool] | None:
        """The two factors of ``operand`` where it is a product that may be one of doubles,
        and whether it is negated: C++'s own multiplication, not of two numbers written out,
        and either known to be a ``double`` or of factors that may each be one."""
        split = _product(operand)
        if split is None:
            return None
        product, negated = split
        if _constant(product.left) and _constant(product.right):
            return None
        if self._free_call(product) is not None:
            return None
        found = self.typeof(product)
        if found is not None:
            wide = found.floating and found.name != "float"
            return (product.left, product.right, negated) if wide else None
        if self._may_be_double(product.left, True) and self._may_be_double(product.right, True):
            return product.left, product.right, negated
        return None

    def _may_be_double(self, node: Expr, factor: bool = False) -> bool:
        """Might ``node`` be a number a ``double`` multiply-add takes? Anything untyped might;
        a number of a known type does, but for a ``float`` among the factors, whose product
        would be a ``float`` or a ``double`` by what the other factor is - which is not known,
        so it is left as it was written."""
        found = self.typeof(node)
        if found is None:
            return True
        return found.scalar and not (factor and found.name == "float")

    def contraction(self, node: Binary) -> tuple[Signed, Expr, Signed] | None:
        """The first factor, the second and the addend - each with whether it is negated - of
        the fused multiply-add ``node`` is, or ``None`` where clang would not fuse it."""
        result = self.typeof(node) if node.op in ("+", "-") else None
        if result is None or not result.floating:
            return None
        subtract = node.op == "-"
        found = self._factors(node.left, result)
        if found is not None:
            return (found[0], found[2]), found[1], (node.right, subtract)
        found = self._factors(node.right, result)
        if found is None:
            return None
        return (found[0], found[2] != subtract), found[1], (node.left, False)

    def _factors(self, operand: Expr, result: CType) -> tuple[Expr, Expr, bool] | None:
        """The two factors of ``operand`` where it is a product clang fuses into an add of
        ``result``'s type, and whether it is negated; ``None`` where it is not one."""
        split = _product(operand)
        if split is None or not self._fusable(split[0], result):
            return None
        return split[0].left, split[0].right, split[1]

    def _fusable(self, product: Binary, result: CType) -> bool:
        """Is ``product`` of ``result``'s own width, of numbers that are not both written out,
        and C++'s own multiplication rather than a class's?"""
        found = self.typeof(product)
        if found is None or not found.floating or FLOATING[found.name] != FLOATING[result.name]:
            return False
        if _constant(product.left) and _constant(product.right):
            return False
        return self._free_call(product) is None

    def _signed(self, node: Expr, negated: bool) -> str:
        return f"-{self.at(node, P.UNARY)}" if negated else self.value(node)

    def _doubled(self, node: Expr, negated: bool) -> str:
        """An operand of a ``double`` multiply-add: a whole number written out is the ``double``
        C++ converts it to.

        ``1 + rnd.Rndm() * 1000.`` of a ``double`` sum is three doubles at the fused call, and
        an ``int`` among them sends that call down its path for operands it cannot add a
        ``fma`` of - five times the cost of the one the three of them are.
        """
        whole = _whole_literal(node)
        if whole is None:
            return self._signed(node, negated)
        sign, value = whole
        return repr(-float(value) if sign != negated else float(value))

    def single(self, node: Expr) -> bool:
        """Is ``node`` an operation C does in ``float``, whose result the Python rounds?"""
        if not isinstance(node, Binary) or node.op not in SINGLE:
            return False
        found = self.typeof(node)
        return found is not None and found.floating and found.name == "float"

    def _operation(self, node: Binary) -> Out:
        op = node.op
        if op in ("&&", "||"):
            return self._logical(node)
        if op in COMPARISONS:
            return self._compare(node)
        if op in ("/", "%"):
            return self._divide(node)
        special = self._arithmetic_special(node)
        if special is not None:
            return special
        if op in PLAIN:
            level = PLAIN[op]
            return f"{self.at(node.left, level)} {op} {self.at(node.right, level + 1)}", level
        raise self.refuse(f"the operator {op}", node)

    def _logical(self, node: Binary) -> Out:
        """``&&`` and ``||``: of each element, ``&`` and ``|``, for an element-wise vector; else
        Python's."""
        result = self.typeof(node)
        if not is_elementwise(result) and not is_predicate(result):
            return f"bool({self.condition(node)})", P.POSTFIX
        level = P.BITAND if node.op == "&&" else P.BITOR
        bitwise = "&" if node.op == "&&" else "|"
        return f"{self.at(node.left, level)} {bitwise} {self.at(node.right, level + 1)}", level

    def _arithmetic_special(self, node: Binary) -> Out | None:
        """``+``, ``-``, ``<<`` whose Python is not Python's own: on pointers, strings, streams."""
        if node.op in ("+", "-"):
            moved = self._pointer_operation(node)
            if moved is not None:
                return moved
        if self._concatenation(node):
            right = f"cstr({self.value(node.right)})"
            return f"{self.at(node.left, P.ADD)} + {right}", P.ADD
        if self._decimal(node):
            return f"{self.at(node.left, P.ADD)} + str({self.value(node.right)})", P.ADD
        if node.op in ("<<", ">>") and self._streams(node):
            return self._shift(node)
        return self._character_joined(node)

    def _character_joined(self, node: Binary) -> Out | None:
        """``s + '/'`` and ``'/' + s``: a string object with one character joined to it, or
        ``None``.

        A ``char`` is a number here, as it is in C++, and joined to a string object it is the
        character that number names - a file's name, a slash and a tree's. Only an object
        joins one: a ``const char *`` plus a ``char`` is a pointer moved along.
        """
        if node.op != "+":
            return None
        left, right = self.typeof(node.left), self.typeof(node.right)
        if _joins(left) and _is_char(right):
            return f"{self.at(node.left, P.ADD)} + cstr({self.value(node.right)})", P.ADD
        if _is_char(left) and _joins(right):
            return f"cstr({self.value(node.left)}) + {self.at(node.right, P.ADD + 1)}", P.ADD
        if _one_char_one_unknown(left, right):
            # an element of a container, a library's call: text or a number, known at run
            return f"char_joined({self.value(node.left)}, {self.value(node.right)})", P.POSTFIX
        return None

    def _compare(self, node: Binary) -> Out:
        left, right = node.left, node.right
        if node.op in ("==", "!=") and self._null_test(left, right):
            subject = right if _is_null(left) else left
            return self._null_compared(subject, node.op), P.COMPARE
        if (
            node.op in ("==", "!=")
            and (_owner_of_data(left) is not None or _owner_of_data(right) is not None)
            and self._addresses_compared(left, right)
        ):
            same = f"same_address({self.value(left)}, {self.value(right)})"
            return (same if node.op == "==" else f"not {same}"), P.COMPARE
        if _into_numbers(self.typeof(left)) and _into_numbers(self.typeof(right)):
            return self._pointers_compared(node)
        if node.op in ("==", "!=") and self._addresses_compared(left, right):
            same = f"same_address({self.value(left)}, {self.value(right)})"
            return (same if node.op == "==" else f"not {same}"), P.COMPARE
        if node.op in ("<", ">", "<=", ">=") and self._addresses_compared(left, right):
            both = f"({self.value(left)}, {self.value(right)})"
            return f"address_order{both} {node.op} 0", P.COMPARE
        if node.op in ("==", "!="):
            kept = self._casts_compared(left, right)
            if kept is not None:
                return f"{kept[0]} {node.op} {kept[1]}", P.COMPARE
        level = P.COMPARE + 1
        return f"{self.at(left, level)} {node.op} {self.at(right, level)}", P.COMPARE

    def _casts_compared(self, left: Expr, right: Expr) -> tuple[str, str] | None:
        """The two values two integer casts were made of, as the whole numbers they are -
        or ``None`` where a cast is one two values share.

        ``(ULong64_t)a == (ULong64_t)b`` of two ``short``s is ``int(a) == int(b)``: C converts
        a whole number to a wider integer - or to an unsigned one of its own width - by
        giving a different number to each value it was given, so comparing the values answers
        the same and neither conversion is made. That is 220 ns a turned pair for the two
        conversions against 46 for the two whole numbers, ten million times a bulk read of
        ROOT's own benchmark: which is half of one such read's loop. A cast that narrows is
        not one of these - ``(char)300`` and ``(char)556`` are both 44 - nor is a cast of a
        decimal, whose truncation makes two values one.
        """
        kept: list[str] = []
        for side in (left, right):
            if not isinstance(side, Cast) or side.kind not in VALUE_CASTS:
                return None
            if not _one_number_per_value(side.ctype, self.typeof(side.operand)):
                return None
            kept.append(f"int({self.value(side.operand)})")
        return kept[0], kept[1]

    def _addresses_compared(self, left: Expr, right: Expr) -> bool:
        """Are both sides pointers, which C++ compares by address rather than by the values
        they point at - ``v[0].data() != v[1].data()`` of a container's elements, where
        Python's ``!=`` of the two arrays would answer every element's instead?"""
        return self._address_side(left) and self._address_side(right)

    def _address_side(self, node: Expr) -> bool:
        """Is ``node`` a pointer: a ``data()`` call, whose answer is an element's address
        whatever the container's type is, or a value of a pointer type - but not a C string,
        which is the text it points at here."""
        if _owner_of_data(node) is not None:
            return True
        found = self.typeof(node)
        return _addressing(found) and not (found is not None and _c_string(found))

    def _pointers_compared(self, node: Binary) -> Out:
        """``p != end`` and ``p < end`` of two pointers into arrays: of where they point."""
        both = f"({self.value(node.left)}, {self.value(node.right)})"
        if node.op == "==":
            return f"same_pointer{both}", P.POSTFIX
        if node.op == "!=":
            return f"not same_pointer{both}", P.NOT
        return f"pointer_order{both} {node.op} 0", P.COMPARE

    def _null_compared(self, subject: Expr, op: str) -> str:
        """``p == nullptr``: is ``p`` the ``None`` a null pointer is here - or, of an object
        that holds a result and has an ``operator==`` for ``nullptr``, what the object says.

        Such an object is never ``None``: one made with nothing to hold is an object still,
        and whether it is null is its own to answer.
        """
        text = self.at(subject, P.COMPARE + 1)
        found = self.typeof(subject)
        if found is not None and _is_held_result(found):
            return f"{text} {op} None"
        return f"{text} {'is' if op == '==' else 'is not'} None"

    def _null_test(self, left: Expr, right: Expr) -> bool:
        if isinstance(left, Literal) and left.kind == "null":
            return True
        if isinstance(right, Literal) and right.kind == "null":
            return True
        return (_is_null(right) and self._null_tested(left)) or (
            _is_null(left) and self._null_tested(right)
        )

    def _divide(self, node: Binary) -> Out:
        """``/`` and ``%``: C's integer ones where both sides are integers, Python's otherwise."""
        kind = self._division_kind(node)
        if node.op == "/" and kind == "floating" and isinstance(node.right, Literal):
            return f"{self.at(node.left, P.MUL)} / {self.at(node.right, P.MUL + 1)}", P.MUL
        if node.op == "/" and kind == "floating":  # by a value that may be zero: C's infinity
            return f"fdiv({self.value(node.left)}, {self.value(node.right)})", P.POSTFIX
        helper = DIVISIONS[node.op, kind]
        return f"{helper}({self.value(node.left)}, {self.value(node.right)})", P.POSTFIX

    def _division_kind(self, node: Binary) -> str:
        """``integral`` if both operands are, ``floating`` if either is, else ``unknown``."""
        left, right = self.typeof(node.left), self.typeof(node.right)
        if left is not None and right is not None and left.integral and right.integral:
            return "integral"
        if any(side is not None and side.floating for side in (left, right)):
            return "floating"
        return "unknown"

    def _pointer_operation(self, node: Binary) -> Out | None:
        """``q - p`` of two pointers, ``p + n`` and ``p - n`` of one: or ``None``."""
        if node.op == "-" and self._pointer_difference(node):
            return f"pointer_diff({self.value(node.left)}, {self.value(node.right)})", P.POSTFIX
        if self._pointer_arithmetic(node):
            return self._offset(node)
        return None

    def _pointer_difference(self, node: Binary) -> bool:
        """``q - p`` of two pointers into an array: how many elements apart they are. Of two
        pointers to objects it is refused; Python's ``-`` would do something else."""
        left, right = self.typeof(node.left), self.typeof(node.right)
        if not (_addressing(left) and _addressing(right)):
            return False
        assert left is not None
        if left.is_object_pointer and not left.is_string:
            raise self.refuse(f"the distance between two {_spelled(left)} pointers", node)
        return True

    def _pointer_arithmetic(self, node: Binary) -> bool:
        left = self.typeof(node.left)
        if left is None:
            return self._an_unknown_address(node.left)
        if not (left.is_pointer or left.is_array):
            return False
        if left.is_string:
            right = self.typeof(node.right)
            return right is not None and right.integral
        return not left.is_object_pointer or left.is_array

    def _an_unknown_address(self, node: Expr) -> bool:
        """Is ``node`` the address of a place whose type is not known?

        ``&(outputsBatch[0]) + begin`` is pointer arithmetic whatever ``outputsBatch`` is:
        C++ has no other meaning for a number added to an address. The vector came back
        from a lambda whose result is deduced, a type this translation cannot name, so the
        element is unknown while the address still points into that vector - and the span
        built from two such addresses must read the vector's own elements.
        """
        if isinstance(node, Unary) and node.op == "&":
            return self.typeof(node) is None
        if isinstance(node, Binary) and node.op in ("+", "-"):
            return self._an_unknown_address(node.left)
        return False

    def _concatenation(self, node: Binary) -> bool:
        """``"text" + s``: a C string joined to a string, which C++ does through ``s``'s class."""
        left, right = self.typeof(node.left), self.typeof(node.right)
        if node.op != "+" or left is None or not left.is_string or left.name == "std::string":
            return False
        return right is None or not right.is_string

    def _decimal(self, node: Binary) -> bool:
        """``std::string("a[") + n``: no ``std::string`` operator takes an ``int``, but a
        library's string class a ``std::string`` converts to may, writing ``n`` in decimal."""
        left, right = self.typeof(node.left), self.typeof(node.right)
        if node.op != "+" or left is None or left.name != "std::string" or left.pointer:
            return False
        return right is not None and right.integral and not right.is_char and not right.is_bool

    def _offset(self, node: Binary) -> Out:
        left = self.typeof(node.left)
        moved = self._object_bytes(node)
        if moved is not None:
            return moved, P.POSTFIX
        text = self._text_offset(node, left) if left is not None else None
        if text is not None:
            return text, P.POSTFIX
        back = node.op == "-"
        if left is not None and (
            (back and left.is_array) or left.is_string or not left.element().scalar
        ):
            raise self.refuse(f"pointer arithmetic on a {_spelled(left)}", node)
        count = f"-{self.at(node.right, P.UNARY)}" if back else self.value(node.right)
        return f"pointer_moved({self.value(node.left)}, {count})", P.POSTFIX

    def _text_offset(self, node: Binary, left: CType) -> str | None:
        """A ``char *`` moved by a number: the bytes, when it holds an object's address; the
        characters from there on, when it holds text and moves forward; ``None`` when it is
        neither, which is what the caller refuses.

        C++ keeps the two in one type. roottest's ``Dumper.h`` steps an address back to the base
        class's part, and a ``str`` has nothing behind it to step to, so that one is refused rather
        than guessed at.
        """
        if not left.is_string or left.dims:
            return None
        if self._holding_an_address(node.left):
            return self._addressed_offset(node)
        if node.op == "+":
            return f"{self.at(node.left, P.POSTFIX)}[{self.value(node.right)}:]"
        return None

    def _addressed_offset(self, node: Binary) -> str:
        """``ele -= offset`` on a ``char *`` holding an object's address: the bytes it lands on."""
        sign = "-" if node.op == "-" else ""
        right = self.value(node.right)
        return f"byte_offset({self.value(node.left)}, {sign}({right}))"

    def _object_bytes(self, node: Binary) -> str | None:
        """``(char*)obj - offset``: an object's address moved by bytes - to a base class's
        part, as ``GetBaseClassOffset`` gives it. Moved by none it is the object; by more,
        refused as it runs, as no other object is there (``byte_offset``)."""
        cast = node.left
        if not (isinstance(cast, Cast) and cast.ctype.is_string and cast.ctype.pointer):
            return None
        source = self.typeof(cast.operand)
        if not _an_address(source):
            return None
        sign = "-" if node.op == "-" else ""
        return f"byte_offset({self.value(cast.operand)}, {sign}({self.value(node.right)}))"

    def _streams(self, node: Binary) -> bool:
        root = node.left
        while isinstance(root, Binary) and root.op == node.op:
            root = root.left
        found = self.typeof(root)
        if isinstance(root, Name) and root.parts[0] == "std" and root.last in ("cout", "cerr"):
            return True
        if found is None:
            return False
        if node.op == ">>" and found.name.split("::")[-1] in active().extracting_classes:
            return True
        return "stream" in found.name

    def _shift(self, node: Binary) -> Out:
        if node.op == ">>":
            return self.extraction(node)
        writer = self.stream_writers.get(_written_as(self.typeof(node.right)))
        if writer is not None:
            return f"{writer}({self.value(node.left)}, {self.value(node.right)})", P.POSTFIX
        return f"{self.at(node.left, P.SHIFT)} << {self._inserted(node.right)}", P.SHIFT

    def _inserted(self, node: Expr) -> str:
        """What stands after a stream's ``<<``, in the helper its type needs, if it needs one."""
        found = self.typeof(node)
        if found is not None and found.is_char:
            return f"chr({self.value(node)})"
        if found is not None and found.is_string and found.dims:
            # A row of a ``char[N][M]`` is the buffer of a C string, not text itself.
            return f"cstr({self.value(node)})"
        if found is not None and _streamed_as_address(found):
            # The object is in the pointer's place here, and would be written by its own text.
            return f"pointer_text({self.value(node)})"
        return self.at(node, P.SHIFT + 1)

    # -- unary ---------------------------------------------------------------

    def _unary(self, node: Unary) -> Out:
        op = node.op
        called = self._free_call(node) if op in FREE_UNARY else None
        if called is not None:
            return called
        if op in ("++", "--"):
            return self.increment(node)
        if op == "!":
            return self._negation(node)
        if op == "...":
            return self._expansion(node.operand), P.POSTFIX
        if op == "*":
            return self.dereference(node.operand)
        if op == "&":
            return self.address(node.operand)
        if op == "+" and isinstance(node.operand, Lambda):
            return self.expr(node.operand)
        return f"{op}{self.at(node.operand, P.UNARY)}", P.UNARY

    def _expansion(self, pattern: Expr) -> str:
        """``pattern...``: the pattern written out for each argument of the packs it names -
        ``f(x)...`` is ``f(a), f(b)``, not ``f`` of them all."""
        text = self.value(pattern)
        found = [self.lookup(part.last) for part in walk(pattern) if isinstance(part, Name)]
        packs = sorted({symbol.py for symbol in found if symbol is not None and symbol.pack})
        if isinstance(pattern, Name) or not packs:
            return f"*{text}"
        if len(packs) == 1:
            return f"*({text} for {packs[0]} in {packs[0]})"
        names = ", ".join(packs)
        return f"*({text} for {names} in zip({names}, strict=True))"

    def dereference(self, operand: Expr) -> Out:
        """``*p``: the object itself for a pointer to one, element 0 for a pointer to numbers."""
        if isinstance(operand, This):
            return "self", P.ATOM
        extreme = self.extreme_element(operand)
        if extreme is not None:
            # The extreme is the Position at it; the deref reads the element it is at.
            return f"{extreme}.__deref__()", P.POSTFIX
        found = self.typeof(operand)
        if found is None:
            return f"deref({self.value(operand)})", P.POSTFIX
        own = self.own_operator(operand, "operator*", 0)
        if own is not None:
            return own, P.POSTFIX
        held = self._read_through(operand, found)
        if held is not None:
            return held, P.POSTFIX
        return self._pointee(operand, found)

    def _pointee(self, operand: Expr, found: CType) -> Out:
        """``*p`` of a plain pointer: the object it points at, the first character of a C
        string - 0 at its end - or the first of the numbers it points at."""
        if found.is_object_pointer:
            return self.expr(operand)
        if found.is_class and not found.pointer:
            # A template parameter may be an iterator class whose ``operator*`` is its
            # ``__deref__``; ``deref`` reads through one and returns anything else itself.
            return f"deref({self.value(operand)})", P.POSTFIX
        if _c_string(found):
            return f"char_at({self.value(operand)}, 0)", P.POSTFIX
        return f"{self.at(operand, P.POSTFIX)}[0]", P.POSTFIX

    def extreme_element(self, operand: Expr) -> str | None:
        """``*std::max_element(first, last)``: the largest element - the first of the largest,
        as Python's ``max`` gives it - or the least, of ``min_element``."""
        raise NotImplementedError

    def _read_through(self, operand: Expr, found: CType) -> str | None:
        """``*p`` of what holds a value rather than being it: a ``shared_ptr<int>`` - a number,
        or something holding one - a ``std::string*``, which may be the cell ``&s`` of a
        string is - or a library class that ``__deref__`` reads through."""
        if _holds_value(found) or (found.pointer == 1 and found.name in STRINGS):
            return f"deref({self.value(operand)})"
        if self.reader_element(found, "value") is not None:
            return f"{self.at(operand, P.POSTFIX)}.__deref__()"
        return None

    def address(self, operand: Expr) -> Out:
        """``&x``: the cell ``x`` lives in, a view of an array from an element, or the object."""
        if isinstance(operand, Name):
            return self._name_address(operand)
        if isinstance(operand, Index):
            return self._element_address(operand)
        if isinstance(operand, Member):
            return self._member_address(operand)
        borrowed = self._borrowed_address(operand)
        if borrowed is not None:
            return borrowed, P.POSTFIX
        if isinstance(operand, Unary) and operand.op == "*":
            return self.expr(operand.operand)
        return self.expr(operand)

    def _borrowed_address(self, operand: Expr) -> str | None:
        borrowed = self.borrowed_reference(operand) if isinstance(operand, Assign) else None
        if isinstance(operand, Unary) and operand.op in ("++", "--") and not operand.postfix:
            borrowed = self.borrowed_reference(operand)
        borrowed = borrowed if borrowed is not None else self.reader_reference(operand)
        borrowed = borrowed if borrowed is not None else self._element_call_address(operand)
        if borrowed is None and _is_unaddressable_update(operand):
            # An update whose destination has no reference at all has no address to take.
            raise Refusal(
                f"{operand.where}: taking the address of an assignment or increment only "
                "works when its destination is addressable; assign to a variable whose "
                "address is taken first"
            )
        return borrowed

    def _name_address(self, operand: Name) -> Out:
        symbol = self.symbol(operand)
        if symbol is None:
            return self._undeclared_address(operand)
        found = self.typeof(operand)
        if symbol.cell and symbol.alias is None and not _object_value(found):
            prefix = "self." if symbol.kind == "field" else ""
            return prefix + symbol.py, P.POSTFIX
        if symbol.kind == "field" and found is not None and (found.scalar or found.pointer):
            # A pointer's own address too, ``&fBranch``: whoever is given it sets the member.
            return f"AttrRef(self, {symbol.py!r})", P.POSTFIX
        return self.expr(operand)

    def _undeclared_address(self, operand: Name) -> Out:
        """``&x`` of a name that is none of the program's: the library's object - unless the
        library says it may be a variable, and writes what its address is."""
        written = active().undeclared_address
        text = written(self, operand) if written is not None else None
        return self.expr(operand) if text is None else (text, P.POSTFIX)

    def _member_address(self, operand: Member) -> Out:
        found = self.typeof(operand) or self._half(operand)
        if found is None or found.scalar or found.is_string or found.pointer:
            return f"AttrRef({self.value(operand.obj)}, {operand.name!r})", P.POSTFIX
        return self.expr(operand)

    def _half(self, operand: Member) -> CType | None:
        """What ``first`` or ``second`` of a ``std::pair`` is, the pair's type being known:
        its own, or that of the elements of the container it is indexed out of."""
        if operand.name not in HALVES:
            return None
        owner = self.typeof(operand.obj)
        if owner is None and isinstance(operand.obj, Index):
            held = self.typeof(operand.obj.obj)
            owner = _held_type(held) if held is not None and is_container(held) else None
        return pair_half(owner, operand.name) if owner is not None else None

    def _element_address(self, operand: Index) -> Out:
        borrowed = self.reader_reference(operand)
        if borrowed is not None:
            return borrowed, P.POSTFIX
        found = self.typeof(operand.obj)
        array = self.at(operand.obj, P.POSTFIX)
        index = self.value(operand.index)
        if found is not None and (found.is_array or found.is_pointer) and found.element().scalar:
            return f"{array}[{index}:]", P.POSTFIX
        return f"ItemRef({self.value(operand.obj)}, {index})", P.POSTFIX

    def _element_call_address(self, operand: Expr) -> str | None:
        """``&v.front()``: element 0 of the vector, which is what ``&v[0]`` is.

        ``v.front()`` on its own is that element's value; the address of it is a
        pointer into the vector, and a call given it - ``TGraph(n, &x.front(), ...)``
        - must see every element rather than the one value.
        """
        if not isinstance(operand, Call) or not isinstance(operand.func, Member):
            return None
        func = operand.func
        if func.name == "front" and not operand.args:
            return f"ItemRef({self.value(func.obj)}, 0)"
        if func.name == "at" and len(operand.args) == 1:
            return f"ItemRef({self.value(func.obj)}, {self.value(operand.args[0])})"
        return None

    def reference(self, target: Expr) -> str:
        """What reads and writes ``target`` as ``.value``: a cell, an ItemRef or an AttrRef."""
        borrowed = self.reader_reference(target)
        if borrowed is not None:
            return borrowed
        if isinstance(target, Index):
            return f"ItemRef({self.value(target.obj)}, {self.value(target.index)})"
        if isinstance(target, Member):
            return f"AttrRef({self.value(target.obj)}, {self.stored_name(target)!r})"
        found = self._name_reference(target) if isinstance(target, Name) else None
        if found is not None:
            return found
        if isinstance(target, Unary) and target.op == "*":
            # ``*p`` of a pointer to an object is the object itself, which a reference to it
            # already is - ``filled.push_back(*val)`` of a ``std::string *val`` passes the
            # string. Only a pointer into characters or numbers has an element 0 to refer to.
            pointee = self.typeof(target.operand)
            if pointee is not None and self._dereference_names_itself(target.operand):
                return self.dereference(target.operand)[0]
            return f"ItemRef({self.value(target.operand)}, 0)"
        raise self.refuse("changing this in the middle of an expression", target)

    def _dereference_names_itself(self, operand: Expr) -> bool:
        """Is ``*operand`` the object itself - what a pointer to a class, or to a std::string,
        points at - rather than an element of the numbers or characters a pointer walks?"""
        found = self.typeof(operand)
        if found is None:
            return False
        shared = found.pointer == 1 and found.name in STRINGS
        return found.is_object_pointer or (found.is_class and not found.pointer) or shared

    def reader_reference(self, target: Expr) -> str | None:
        if isinstance(target, Unary) and target.op == "*":
            inner = self.reader_element(self.typeof(target.operand), "value")
            if inner is not None and inner.scalar:
                return f"{self.at(target.operand, P.POSTFIX)}.Get()"
        if isinstance(target, Index):
            inner = self.reader_element(self.typeof(target.obj), "array")
            if inner is not None and inner.scalar:
                return f"{self.at(target.obj, P.POSTFIX)}._cint_ref({self.value(target.index)})"
        return self._reader_call_reference(target)

    def _reader_call_reference(self, target: Expr) -> str | None:
        if not isinstance(target, Call) or not isinstance(target.func, Member):
            return None
        func = target.func
        inner = self.reader_method(func, "array")
        if func.name != "At" or len(target.args) != 1 or inner is None or not inner.scalar:
            return None
        return f"{self.at(func.obj, P.POSTFIX)}._cint_ref({self.value(target.args[0])})"

    def borrowed_reference(self, source: Expr) -> str | None:
        # Bind once, including assignment/prefix lvalues; postfix remains a value.
        updated = self._borrowed_update(source)
        if updated is not None:
            return updated
        borrowed = self.reader_reference(source)
        if borrowed is not None:
            return borrowed
        if isinstance(source, Unary) and source.op == "*":
            found = self.typeof(source.operand)
            if found is not None and found.is_pointer and found.element().scalar:
                return self.reference(source)
        return None

    def _borrowed_update(self, source: Expr) -> str | None:
        if isinstance(source, Assign):
            reference = self._update_reference(source.target)
            if reference is not None:
                return self.assigned_reference(source, reference)
        if isinstance(source, Unary) and source.op in ("++", "--") and not source.postfix:
            reference = self._update_reference(source.operand)
            if reference is not None:
                delta = 1 if source.op == "++" else -1
                return f"increment_reference({reference}, {delta})"
        return None

    def _update_reference(self, target: Expr) -> str | None:
        reference = self.borrowed_reference(target)
        if reference is None and isinstance(target, Name):
            reference = self._name_reference(target)
        return reference

    def assigned_reference(self, node: Assign, reference: str) -> str:
        # Python arguments evaluate RHS first, then capture the destination only once.
        right = self.value(node.value)
        conversion = self._reference_conversion(node)
        compound = ", True" if node.op != "=" else ""
        return f"store_reference({right}, {reference}, {conversion}{compound})"

    def _reference_conversion(self, node: Assign) -> str:
        with self.scoped():
            left = self.declare("__reader_left", "local", self.typeof(node.target))
            right = self.declare("__reader_right", "local", self.typeof(node.value))
            lhs = Name(node.where, [left.name])
            rhs = Name(node.where, [right.name])
            value = rhs if node.op == "=" else Binary(node.where, node.op[:-1], lhs, rhs)
            converted = self.store(self.typeof(node.target), value)
        return f"lambda {left.py}, {right.py}: {converted}"

    def _name_reference(self, target: Name) -> str | None:
        symbol = self.symbol(target)
        if symbol is None:
            return None
        if symbol.cell:
            return ("self." if symbol.kind == "field" else "") + symbol.py
        # a class's static member, ``B.fg``, or a variable of a namespace that is an object
        if symbol.kind in ("static", "global") and symbol.ctype is not None and symbol.ctype.scalar:
            owner, _, name = symbol.py.rpartition(".")
            return f"AttrRef({owner}, {name!r})" if owner else None
        return f"AttrRef(self, {symbol.py!r})" if symbol.kind == "field" else None

    def local_name(self, target: Expr) -> str | None:
        """The Python name a walrus can assign, when ``target`` is a plain local or global."""
        if not isinstance(target, Name):
            return None
        symbol = self.symbol(target)
        if symbol is None or symbol.cell or symbol.alias is not None:
            return None
        if symbol.kind not in ("local", "param", "global") or not symbol.py.isidentifier():
            return None
        self.assigned(symbol)
        return symbol.py

    def assigned(self, symbol: Any) -> None:
        """Note that the function being written assigns ``symbol``: a global needs declaring."""

    def own_operator(self, operand: Expr, name: str, operands: int) -> str | None:
        """The method of the macro's class ``operand`` is, for its ``name`` operator, if it has one.

        ``operands`` is how many the method takes besides the object: ``it++``
        is ``operator++(int)``, ``++it`` and ``*it`` take none.
        """
        if not any(len(func.params) == operands for func in self._operators(operand, name)):
            return None
        binary, unary = DUNDERS[name]
        chosen = binary if operands else unary
        return f"{self.at(operand, P.POSTFIX)}.{chosen}({'0' if operands else ''})"

    def _operators(self, operand: Expr, name: str) -> list[Any]:
        """The ``name`` operators of the macro's class an object ``operand`` is of, if any."""
        found = self.typeof(operand)
        if found is None or found.pointer:
            return []
        info = self.program.classes.get(found.name)
        return info.methods.get(name, []) if info is not None else []

    def increment(self, node: Unary) -> Out:
        own = self.own_operator(node.operand, "operator" + node.op, int(node.postfix))
        if own is not None:
            return own, P.POSTFIX
        stepped = self._stepped(node)
        if stepped is not None:
            return stepped
        delta = "1" if node.op == "++" else "-1"
        moved = self._atomic_step(node) or self._pointer_step(node)
        if moved is not None:
            return moved
        name = self.local_name(node.operand)
        if name is not None:
            step = f"({name} := {name} + {delta})"
            return (f"({step} - {delta})", P.ADD) if node.postfix else (step, P.ATOM)
        if self._stepped_temporary(node):
            # Nothing else can read what the call built, so the value is the step itself,
            # prefix and postfix alike.
            here = self.at(node.operand, P.ADD)
            return f"({here} {node.op[0]} 1)", P.ADD
        helper = "postinc" if node.postfix else "preinc"
        return f"{helper}({self.reference(node.operand)}, {delta})", P.POSTFIX

    def _stepped_temporary(self, node: Unary) -> bool:
        """Is ``node``'s operand a temporary whose step is the value one on - an iterator a
        library's call built, as ``--(arr.begin() + 2)`` is?

        C++'s ``operator--`` is a member function, so it is callable on what a call built;
        the step of a temporary nobody else can read is the step's value and nothing more.
        A number is never stepped so, and a class of the program's own is left to
        :meth:`reference`, whose answer - a reference the operator's own step writes
        through - the translation has no way to keep.
        """
        if isinstance(node.operand, (Name, Index, Member)):
            return False
        if isinstance(node.operand, Unary) and node.operand.op == "*":
            return False
        if self.reader_reference(node.operand) is not None:
            return False
        found = self.typeof(node.operand)
        if found is None:
            # Nothing the program declares has a type here, so what the call built is the
            # library's - an iterator, or the position of one.
            if isinstance(node.operand, Binary):
                return True
            return isinstance(node.operand, Call) and (
                isinstance(node.operand.func, Member)
                or (isinstance(node.operand.func, Name) and node.operand.func.parts[0] == "std")
            )
        if found.arithmetic or found.pointer or found.dims:
            return False
        return found.name not in self.program.classes

    def _atomic_step(self, node: Unary) -> Out | None:
        """``n++`` of an atomic, where its value is used: one change of the value it keeps, which
        no other thread comes between, and the name still the atomic's; or ``None``."""
        if not _is_atomic(self.typeof(node.operand)):
            return None
        change, undone = ("fetch_add", "+") if node.op == "++" else ("fetch_sub", "-")
        before = f"{self.at(node.operand, P.POSTFIX)}.{change}(1)"
        return (before, P.POSTFIX) if node.postfix else (f"{before} {undone} 1", P.ADD)

    def _stepped(self, node: Unary) -> Out | None:
        """``(++c)--``, and ``++(i++)`` of an iterator: an increment of what an increment gave.

        A prefix ``++c`` is the variable itself - an lvalue - so what is done with it next is
        done to ``c`` once more, and the value read is the one before that second step
        (postfix) or after it (prefix). A postfix ``i++`` is a copy, and the step taken on
        the copy is thrown away: only where ``i`` is a class, which is what has an iterator,
        does that stay valid C++ at all, and what is left is ``++i``.
        """
        inner = node.operand
        if not isinstance(inner, Unary) or inner.op not in ("++", "--"):
            return None
        if self.own_operator(inner.operand, "operator" + inner.op, int(inner.postfix)):
            return None  # the macro's class has an operator of its own, which is used
        if inner.postfix:
            return self._copy_step(node, inner)
        return self._variable_step(node, inner)

    def _copy_step(self, node: Unary, inner: Unary) -> Out | None:
        """``++(i++)`` of a class: the copy's step is thrown away, and ``i`` is stepped once."""
        if inner.op != node.op:
            return None  # ``++(i--)`` steps each way, and is not ``--i``
        return self.increment(Unary(node.where, node.op, inner.operand))

    def _variable_step(self, node: Unary, inner: Unary) -> Out:
        """``(++c)--``: ``c`` stepped twice, read before the second step or after it."""
        first = 1 if inner.op == "++" else -1
        second = 1 if node.op == "++" else -1
        chosen = int(not node.postfix)
        name = self.local_name(inner.operand)
        if name is not None:
            both = f"({name} := {name} + {first}), ({name} := {name} + {second})"
            return f"({both})[{chosen}]", P.POSTFIX
        reference = self.reference(inner.operand)
        again = "postinc" if node.postfix else "preinc"
        both = f"preinc({reference}, {first}), {again}({reference}, {second})"
        return f"({both})[{chosen}]", P.POSTFIX

    def _walks(self, operand: Expr) -> bool:
        """Is ``operand`` a C string, which ``++`` and ``+=`` walk along?"""
        found = self.typeof(operand)
        return found is not None and _c_string(found)

    def _pointer_step(self, node: Unary) -> Out | None:
        """``p++`` in an expression, of a pointer into an array: the view one element on - not
        Python's ``+``, which adds to every element - and ``p--`` the one before it, refused of
        text, as a string has nothing behind it; ``None`` for anything else.

        The view a member or an element holds - ``_iter->ptr++`` of an iterator's own data - is
        written through that place, as a variable's is written through its name: C++'s
        ``Func_Next`` walks the characters of the collection it is a proxy for that way.
        """
        found = self.typeof(node.operand)
        if found is None or not found.is_pointer or found.is_object_pointer:
            return None
        if node.op == "--" and _c_string(found):
            raise self.refuse(f"moving a {_spelled(found)} back with --", node)
        name = self.local_name(node.operand)
        if name is None and isinstance(node.operand, (Member, Index)):
            reference = self.reference(node.operand)
            call = "poststep" if node.postfix else "prestep"
            return f"{call}({reference})", P.POSTFIX if node.postfix else P.ATOM
        if name is None:
            raise self.refuse(f"{_spelled(found)}++ of a pointer that is not a variable", node)
        step = f"({name} := pointer_moved({name}, {'-1' if node.op == '--' else '1'}))"
        return (f"({name}, {step})[0]", P.POSTFIX) if node.postfix else (step, P.ATOM)

    # -- assignment inside an expression -------------------------------------

    def call_assignment(self, node: Assign, result: bool = True) -> str:
        raise NotImplementedError

    def extraction(self, node: Binary) -> Out:
        raise NotImplementedError

    def _cast_target(self, target: Expr) -> Expr:
        """What an assignment's target is once a no-op cast is seen through.

        ``const_cast<std::string &>(filled) = temp.Data()`` writes the object ``filled`` is,
        not a copy of it: a cast to a reference names the operand itself, so the store has to
        be the operand's, and the machinery that stores into a name, an attribute or a
        borrowed reference must be handed it rather than the cast.
        """
        if isinstance(target, Cast) and target.ctype.reference and target.kind == "const":
            return target.operand
        return target

    def stored_through(self, node: Assign, result: bool = True) -> str | None:
        """``f(i) = v`` and ``*p = v`` of a pointer to an object or of unknown type, if it is one.

        What ``*p`` is cannot be rebound in Python, so the store goes through
        the runtime: into the cell ``p`` is (a smart pointer to a value that
        a library made, say), or into the object it points at.
        """
        target = self._cast_target(node.target)
        borrowed = self.reader_reference(target)
        if borrowed is not None:
            return self.assigned_reference(node, borrowed) + (".value" if result else "")
        numeric = self._numeric_vector_assignment(node)
        if numeric is not None:
            return numeric
        listed = self._container_list_assignment(node)
        if listed is not None:
            return self._assignment_value(node, listed, result)
        if isinstance(target, Call):
            return self.call_assignment(node, result)
        kept = self._kept_object_assignment(node) if node.op == "=" else None
        if kept is not None:
            return self._assignment_value(node, kept, result)
        if not self._held_through(target):
            return kept
        return self.store_expression(target, self.assigned_value(node))[0]

    def _assignment_value(self, node: Assign, call: str, result: bool) -> str:
        """What an assignment is worth: the target object, as a class ``operator=`` returns it."""
        if result and isinstance(node.target, Name):
            ctype = self.typeof(node.target)
            if ctype is not None and not _is_atomic(ctype):
                return f"({call}, {self.value(node.target)})[1]"
        return call

    def _kept_object_assignment(self, node: Assign) -> str | None:
        """``a = v`` of an object that takes the value and goes on being itself, if it is one."""
        target = node.target
        ctype = self.typeof(target)
        if _is_atomic(ctype):
            return f"{self.at(target, P.POSTFIX)}.assigned({self.value(node.value)})"
        if isinstance(target, Name) and (_is_variant(ctype) or _is_product(ctype)
                                         or _assigned_into(ctype)
                                         or _filled_with_number(ctype, self.typeof(node.value))):
            kept = self.value(node.value) if _is_variant(ctype) else self.store(ctype, node.value)
            return f"assign_into({self.value(target)}, {kept})"
        return None

    def _container_list_assignment(self, node: Assign) -> str | None:
        """``v = {1, 2, 3}`` and ``v = w`` where ``v`` is a container: C++'s
        ``operator=(initializer_list)`` and its copy assignment, which fill the container the
        variable already is rather than bind a new one - so a tree branch that holds ``v``'s
        address goes on reading what is filled into it."""
        target = node.target
        if node.op != "=" or not isinstance(target, Name):
            return None
        ctype = self.typeof(target)
        if ctype is None or ctype.pointer or not is_container(ctype):
            return None
        if isinstance(node.value, InitList):
            items = self.braced_items(ctype, node.value.items)
            return f"assign_into({self.value(target)}, [{items}])"
        found = self._value_type(node.value)
        if found is None or found.pointer or not _same_type(found, ctype):
            return None
        return f"assign_into({self.value(target)}, {self.value(node.value)})"

    def _value_type(self, node: Expr) -> CType | None:
        """What the value of an assignment is: an expression's own type, or - for an element
        taken out of a container, ``v = w[i]`` - what that container holds.

        The type pass leaves ``w[i]`` unsaid: it types what arithmetic needs, and an index
        into a container is used as the container it is, so the operator a container's own
        ``operator[]`` is only written down here, where a copy needs to know it."""
        found = self.typeof(node)
        if found is not None or not isinstance(node, Index):
            return found
        held = self.typeof(node.obj)
        return _held_type(held) if held is not None and is_container(held) else None

    def _numeric_vector_assignment(self, node: Assign) -> str | None:
        if node.op != "=":
            return None
        right = self._value_type(node.value)
        if not _vector_lvalue(node.value, right):
            return None
        destination, pointer = self._vector_destination(node.target)
        if destination is None:
            return None
        left = self.typeof(node.target)
        if left is None or not _numeric_vector_pair(left, right, self.program.classes):
            return None
        flag = _vector_copy_arguments(pointer, _copy_store(left, node.value, right))
        return f"assign_vector({self.value(destination)}, {self.value(node.value)}{flag})"

    def _vector_destination(self, target: Expr) -> tuple[Expr | None, bool]:
        if isinstance(target, Name):
            return target, False
        if isinstance(target, Unary) and self._held_through(target):
            return target.operand, True
        return None, False

    def _held_through(self, target: Expr) -> bool:
        """Is ``target`` ``*p`` of a pointer to an object, or to what this translator cannot say?"""
        if not (isinstance(target, Unary) and target.op == "*"):
            return False
        found = self.typeof(target.operand)
        inner = self.reader_element(found, "value")
        return found is None or found.is_object_pointer or (inner is not None and inner.scalar)

    def _free_compound_call(self, node: Assign) -> Out | None:
        if "operator" + node.op not in self.free_ops:
            return None
        return self._free_call(Binary(node.where, node.op, node.target, node.value))

    def _assign(self, node: Assign) -> Out:
        called = self._free_compound_call(node)
        if called is not None:
            return called
        stored = self.stored_through(node)
        if stored is not None:
            return stored, P.POSTFIX
        return self.store_expression(node.target, self.assigned_value(node))

    def store_expression(self, target: Expr, value: str) -> Out:
        """Python that stores ``value`` in ``target`` and is worth it, as C++'s ``=`` is."""
        name = self.local_name(target)
        if name is not None:
            return f"({name} := {value})", P.ATOM
        if isinstance(target, Index):
            obj, index = self.value(target.obj), self.value(target.index)
            return f"set_item({obj}, {index}, {value})", P.POSTFIX
        if isinstance(target, Member):
            obj, name = self.value(target.obj), self.stored_name(target)
            return f"set_attr({obj}, {name!r}, {value})", P.POSTFIX
        if self._held_through(target):
            assert isinstance(target, Unary)
            return f"store_through({self.value(target.operand)}, {value})", P.POSTFIX
        reference = self.reference(target)
        return f"set_attr({reference}, 'value', {value})", P.POSTFIX

    def assigned_value(self, node: Assign) -> str:
        """What an assignment stores, compound operators applied and C's conversion made."""
        value: Expr = node.value
        if node.op != "=":
            value = Binary(node.where, node.op[:-1], node.target, node.value, compound=True)
        elif _is_variant(self.typeof(node.target)):
            # ``v = x`` of a ``std::variant``: C++'s ``operator=(T&&)`` takes the value as the
            # alternative it is and copies it into the variant already there, so no second
            # variant is built for it - which would make the copy, and the throw C++ makes,
            # happen somewhere the target never learns of.
            return self.value(value)
        return self.store(self.typeof(node.target), value)

    def store(self, ctype: CType | None, node: Expr) -> str:
        raise NotImplementedError

    def _ternary(self, node: Ternary) -> Out:
        yes = self.at(node.yes, P.TERNARY + 1)
        test = self._truth_at(node.cond, P.TERNARY + 1)
        return f"{yes} if {test} else {self.at(node.no, P.TERNARY)}", P.TERNARY

    # -- postfix ---------------------------------------------------------------

    def _member(self, node: Member) -> Out:
        obj = "self" if isinstance(node.obj, This) else self.at(node.obj, P.POSTFIX)
        if node.name.startswith("~"):
            return self._destructor(node, obj), P.POSTFIX
        return self.attribute(obj, self.stored_name(node)) + self.targs(node.targs), P.POSTFIX

    def stored_name(self, node: Member) -> str:
        """The attribute the member ``node`` names is kept as: its own name, but the one its
        class was written with for a member of the program's called ``in`` or ``from``. A
        library's object has the names it has, which ``getattr`` reaches."""
        if not keyword.iskeyword(node.name):
            return node.name
        owner = self.typeof(node.obj)
        declared = owner is not None and self._has_member(owner.name, node.name)
        return member_name(node.name) if declared else node.name

    def _has_member(self, klass: str, name: str) -> bool:
        """Does the program's class ``klass``, or one it derives from, declare a member ``name``?"""
        info = self.program.classes.get(klass)
        if info is None:
            return False
        if any(name in own for own in (info.fields, info.statics, info.methods, info.constants)):
            return True
        return any(self._has_member(base.ctype.name, name) for base in info.decl.bases)

    def _destructor(self, node: Member, obj: str) -> str:
        """``p->~A()`` of a class of the program's: its destructor's body run, or nothing
        where it has none.

        A class the program does not declare has the library's destructor, which the
        runtime's ``delete`` runs - the one written-down way of destroying an object here,
        as the barer ``delete p`` already asks for it. ``this->~A()`` is refused, since the
        object a method runs in is the caller's to end.
        """
        if isinstance(node.obj, This):
            raise self.refuse(f"calling the destructor {node.name} by hand", node)
        owner = self.typeof(node.obj)
        info = self.program.classes.get(owner.name) if owner is not None else None
        if info is None:
            return f"(lambda: delete({obj}))"
        if not self._own_destructor(node.name[1:], info):
            raise self.refuse(f"calling the destructor {node.name} by hand", node)
        bodies = [func for name, overloads in info.methods.items() if name.startswith("~")
                  for func in overloads]  # fmt: skip
        if any(func.body is not None for func in bodies):
            return f"{obj}._destruct"
        declared = any(func.special is None for func in bodies)  # defined by another source
        return f"(lambda: delete({obj}))" if declared else "(lambda: None)"

    @staticmethod
    def _own_destructor(wanted: str, info: Any) -> bool:
        """Is ``wanted`` - the name a ``p->~A()`` writes - the class ``info`` is?

        An instance of a class template is a class of its own here, ``Box<int>`` kept as
        ``Box__int``, and C++'s destructor of one is written with the template's name,
        ``p->~Box()``, or with the arguments' - as ``~Box<int>()`` - so both are the
        object's own destructor.
        """
        owner = info.name.split("::")[-1]
        origin = (info.origin or "").split("::")[-1]
        plain = wanted.split("<")[0]
        return wanted == owner or (bool(origin) and plain == origin)

    @staticmethod
    def attribute(obj: str, name: str) -> str:
        """``obj.name``, or ``getattr(obj, 'import')`` when the name is one of Python's keywords."""
        name = python_operator(name)
        if keyword.iskeyword(name):
            return f"getattr({obj}, {name!r})"
        return f"{obj}.{name}"

    def _index(self, node: Index) -> Out:
        found = self.typeof(node.obj)
        if _characters(found) if found is not None else self.text_answer(node.obj):
            return f"char_at({self.value(node.obj)}, {self.value(node.index)})", P.POSTFIX
        return f"{self.at(node.obj, P.POSTFIX)}[{self.value(node.index)}]", P.POSTFIX

    def _cast(self, node: Cast) -> Out:
        target = node.ctype
        if node.kind == "dynamic" and target.is_class:
            kind = self.class_expr(target.element() if target.pointer else target)
            return f"dynamic_cast({kind}, {self.value(node.operand)})", P.POSTFIX
        if node.kind == "reinterpret" and (seen := self._reinterpreted(target, node.operand)):
            return seen, P.POSTFIX
        addressed = self._address_cast(target, node.operand)
        if addressed is not None:
            return addressed, P.POSTFIX
        if target.scalar:
            return self.store(target, node.operand), P.POSTFIX
        return self._held_cast(target, node.operand)

    def _reinterpreted(self, target: CType, operand: Expr) -> str | None:
        """``reinterpret_cast<float*>(pool.data() + 64)``: a block of bytes read as numbers.

        ``None`` for any other cast: what is not numbers behind the pointer, or was already of
        the type that is asked for, is the same object afterwards. A ``void *`` - a page's
        bytes, as ``Pack(void *, const void *, size_t)`` takes them - is raw memory whose
        element type nothing here knows, and the cast is the view of it at that width.
        """
        number = target.element()
        if target.pointer != 1 or not number.arithmetic or number.is_char:
            return None
        held, source, offset = self._block_of_numbers(operand)
        if source is None:
            source = self._pointed_at(operand)
        bare = source is not None and source.name == "void"
        if not bare and (source is None or not source.scalar or source.name == number.name):
            return None
        return f"reinterpreted({self.value(held)}, {number.name!r}{offset})"

    def _block_of_numbers(self, node: Expr) -> tuple[Expr, CType | None, str]:
        """What a pointer is into, the type of its elements if it is known, and how far in it
        points where that is not in the value itself: ``v``, ``char`` and 64 of ``v.data() +
        64``, since ``data()`` of characters is their text here."""
        held, offset = _owner_of_data(node), ""
        if held is None and isinstance(node, Binary) and node.op == "+":
            held, offset = _owner_of_data(node.left), f", {self.value(node.right)}"
        if held is None:
            return node, self._pointed_at(node), ""
        vector = self.typeof(held)
        single = vector.args[0] if vector is not None and len(vector.args) == 1 else None
        return held, single if isinstance(single, CType) else None, offset

    def _pointed_at(self, node: Expr) -> CType | None:
        """What a pointer or an array is of, or ``None`` for what is known to be neither."""
        pointed = self.typeof(node)
        return pointed.element() if pointed is not None and _addressing(pointed) else None

    def _address_cast(self, target: CType, operand: Expr) -> str | None:
        """``(long)p`` of a pointer to an object, its address; ``(T*)n`` of an integer, the
        object at that address - or ``None`` if the cast is neither."""
        if _is_null(operand):
            return None
        source = self.typeof(operand)
        if source is None:
            # ``(Long_t)p`` of what the translator cannot type: a number, or a pointer's address
            wide = target.name in POINTER_WIDE and not target.pointer
            return f"integer_cast({self.value(operand)})" if wide else None
        if target.integral and not target.is_bool and source.is_object_pointer:
            return f"address_of({self.value(operand)})"
        if target.integral and not target.is_bool and _takes_an_address(operand):
            # ``(unsigned long)&x`` of a number in a cell: its address, as C++ casts the pointer.
            # The number the cell holds would be the program's ``u64(x)``, and a line of C++
            # writing an address out for an interpreter to cast back - ROOT's gtest
            # ``TTreeRegressions`` - would name a place no variable is at.
            return f"address_of({self.value(operand)})"
        return self._pointer_from_integer(target, source, operand)

    def _pointer_from_integer(self, target: CType, source: CType, operand: Expr) -> str | None:
        """``(T*)n``: the object at the address ``n`` (or a synthetic pointer for scalar types)."""
        if not (target.is_pointer and source.integral):
            return None
        return f"pointer_at({self.value(operand)})"

    def _held_cast(self, target: CType, operand: Expr) -> Out:
        """A cast to a pointer or a string: ``None`` from ``0``, text from what is not text."""
        if target.pointer and _is_null(operand):
            return "None", P.ATOM
        if target.is_string and not target.is_array and self.typeof(operand) is None:
            # A `char *` of something whose type is unknown: text from a character, or the
            # object itself - ROOT's `(char *)f.IsA()->New()` names the object's first byte
            # and is cast back to the class it is.
            return f"char_pointer({self.value(operand)})", P.POSTFIX
        return self.expr(operand)

    def _pack_of(self, node: SizeOf) -> str:
        """The arguments ``sizeof...`` counts: those of the pack it names, or - of a pack of
        types, ``sizeof...(Ts)`` - those of the parameter declared with it."""
        if node.operand is not None:
            return self.value(node.operand)
        assert node.ctype is not None
        scope: Scope | None = self.scope
        while scope is not None:
            for held in scope.symbols.values():
                if held.pack is not None and held.pack.name == node.ctype.name:
                    return held.py
            scope = scope.parent
        raise self.refuse("sizeof... of a pack no parameter here is declared with", node)

    def _sizeof(self, node: SizeOf) -> Out:
        if node.pack:
            return f"len({self._pack_of(node)})", P.POSTFIX
        ctype = node.ctype if node.ctype is not None else self.typeof(node.operand)
        if ctype is None and not node.alignment:
            spelled = getattr(node.operand, "text", "")
            if "chrono" in spelled and spelled.endswith("::rep"):
                # A duration's ``rep``, the type-id the strict parse of a nested
                # non-template name does not build: the integer it counts ticks in,
                # a 64-bit one, measured of the machine's own library.
                return "8", P.ATOM
        kind = resolved(ctype.value(), self.program) if ctype is not None else None
        found = layout(kind, self.program) if kind is not None else None
        if found is None:
            untyped = ctype is None or ctype.name == "auto"
            if untyped and not node.alignment and self._sized_at_run(node.operand):
                return f"sizeof_value({self.value(node.operand)[0]})", P.ATOM
            what = "alignof" if node.alignment else "sizeof"
            if ctype is not None and self._depends_on_a_parameter(ctype.name):
                # A class template's own parameter - or a type of one's, ``typename
                # T::ValueType`` - in the body written for its stand-in: every instance has
                # the argument substituted, so this is dead code that names what only an
                # instance can size and refuses if it is ever reached.
                return f"{what}_unresolved({ctype.name!r})", P.POSTFIX
            raise self.refuse(f"{what} of a type whose size this translator does not know", node)
        return str(found[1] if node.alignment else found[0]), P.ATOM

    def _depends_on_a_parameter(self, name: str) -> bool:
        """Is a type one no instance knows as the template's stand-in is written - a parameter
        of the class template's own, ``T``, or a type a member of it names,
        ``typename T::ValueType``?

        Both are the stand-in's to defer: an instance is written with its argument in, and
        where the member is not known then either, C++ is no better off.
        """
        return name in self.class_template_names or name.split("::")[0] in self.class_template_names

    def _sized_at_run(self, operand: Any) -> bool:
        """Is ``sizeof``'s operand a parameter the translation left untyped - a generic
        lambda's ``auto`` - whose size C++ works out per call, as the closure's own
        ``operator()`` is a template?  The width of the value at run is that call's
        answer, where a type written out is the layout's."""
        if not isinstance(operand, Name) or not operand.parts:
            return False
        symbol = self.lookup(operand.parts[-1])
        return (
            symbol is not None
            and symbol.kind == "param"
            and (symbol.ctype is None or symbol.ctype.name == "auto")
        )

    def _typeid(self, node: TypeId) -> Out:
        """``typeid(T)``, or ``typeid(e)``: of ``e``'s dynamic type where its class is
        polymorphic, which is the only ``e`` C++ evaluates; else of its static type."""
        static = node.ctype if node.ctype is not None else self.typeof(node.operand)
        if static is not None and static.name in self.template_names:
            if node.operand is None:
                if static.name not in self.class_template_names:
                    raise self.refuse(f"typeid of the template parameter {static.name}", node)
                # A class template's parameter, in the class's own body: every instance of the
                # class is translated with its argument in, so this body is the stand-in's
                # alone - it names what it cannot resolve and refuses only if it is reached.
                return f"typeid_unresolved({static.name!r})", P.POSTFIX
            static = None
        text = self._typeid_spelling(static, node)
        if node.operand is not None and _dynamic(static, self.program.classes):
            given = f", {text!r}" if text is not None else ""
            return f"typeid_dynamic({self.value(node.operand)}{given})", P.POSTFIX
        return f"typeid_of({text!r})", P.POSTFIX

    def _typeid_spelling(self, ctype: CType | None, node: TypeId) -> str | None:
        if ctype is None:
            return None
        if self._qualified is None:
            self._qualified = qualified_names(self.program.unit.decls)
            self._qualified.update(self.program.templates.spellings)
        made = resolved(ctype) or ctype
        text = spelled(made, self._qualified)
        if text is None:
            raise self.refuse("typeid of an array whose size is not a number written out", node)
        return text

    #: Template parameter names in scope, whose types ``typeid`` cannot name - and those a
    #: class declares, whose instances are each translated with the argument in.
    template_names: set[str]
    class_template_names: set[str]
    #: The macro's classes as their namespaces qualify them, once ``typeid`` needs them.
    _qualified: dict[str, str] | None = None

    def _new(self, node: New) -> Out:
        ctype = node.ctype
        if node.place is not None:
            return self._placed(node), P.POSTFIX
        if node.count is not None:
            return self.new_array(ctype, node.count, node.args or []), P.POSTFIX
        if node.braces and not ctype.pointer and is_container(ctype):
            return self.filled_container(ctype, node.args or []), P.POSTFIX
        args = self.constructor_arguments(ctype, node.args or [])
        if ctype.scalar or ctype.pointer:
            first = node.args[0] if node.args else None
            initial = self.store(ctype, first) if first is not None else zero(ctype)
            return f"Cell({initial}, {ctype.name!r})", P.POSTFIX
        call = f"{self.class_expr(ctype)}({args})"
        wrapper = active().new_wrapper
        return (f"{wrapper}({call})" if wrapper else call), P.POSTFIX

    def _placed(self, node: New) -> str:
        """``new (where) T(args)``: a ``T`` built and put where the pointer designates.

        Written into slot ``i`` of an array - ``new (clones[i]) T(...)`` - the slot takes
        the object; written through any other pointer, the memory it designates does: the
        cell a translation keeps that value in, which is what a ``void *where`` handed to
        a framework's ``ConstructValue`` is here. What is built is what ``new T(args)``
        itself builds, less the cell a newly allocated scalar needs to be a pointer to.
        """
        place = node.place
        built = self._placed_object(node)
        if isinstance(place, Index):
            return f"construct_at({self.value(place.obj)}, {self.value(place.index)}, {built})"
        # An array is written element by element from the memory the pointer designates; an
        # object takes that memory, which is the cell the translation keeps the value in.
        store = "construct_into" if node.count is None else "construct_array_into"
        return f"{store}({self.value(place)}, {built})"

    def _placed_object(self, node: New) -> str:
        """The value a placement new puts in memory: the object constructed, a container of
        a braced list's items, an array of the count and values written, or a scalar's - no
        cell, since the memory is already there."""
        ctype = node.ctype
        args = node.args or []
        if ctype.pointer or (ctype.dims and node.count is None):
            raise self.refuse("placement new of a pointer or an array into memory", node)
        if node.count is not None:
            return self.new_array(ctype, node.count, args)
        if ctype.scalar:
            first = args[0] if args else None
            return self.store(ctype, first) if first is not None else zero(ctype)
        if node.braces and is_container(ctype):
            return self.filled_container(ctype, args)
        return f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, args)})"

    def new_array(self, ctype: CType, count: Expr, items: list[Expr]) -> str:
        """``new T[n]``: an array of ``n`` zeros, or of ``None`` for pointers and objects;
        ``new T[n][m]``, ``n`` rows of ``m`` numbers; ``new T[n]{a, b}``, those values first."""
        given = f", [{', '.join(self.value(item) for item in items)}]" if items else ""
        if ctype.dims:
            if not ctype.element().scalar or ctype.pointer:
                raise self.refuse(f"new of an array of arrays of {ctype.name}", count)
            dims = ", ".join(self.value(dim) for dim in [count, *ctype.dims])
            return f"array({ctype.name!r}, ({dims}){given})"
        if ctype.scalar:
            return f"array({ctype.name!r}, {self.value(count)}{given})"
        if ctype.pointer and given:
            return f"array({self.spelled(ctype)!r}, {self.value(count)}{given})"
        if ctype.pointer:
            return f"[None] * {self.at(count, P.MUL)}"
        size, make = self.value(count), self.class_expr(ctype)
        built = f", [{', '.join(self.braced(ctype, item) for item in items)}]" if items else ""
        return f"array({self.spelled(ctype)!r}, {size}{built}, make={make})"

    def _delete(self, node: Delete) -> Out:
        raise self.refuse("delete inside an expression", node)

    def _init_list(self, node: InitList) -> Out:
        items = ", ".join(self.value(item) for item in node.items)
        if node.ctype is not None:
            if node.ctype.scalar:
                return self.store(node.ctype, node.items[0]) if node.items else "0", P.POSTFIX
            ints = sequence_ints(self.folded(node.ctype, node.where))
            if ints is not None:
                written = ", ".join(str(one) for one in ints)
                return f"({written}{',' if len(ints) == 1 else ''})", P.ATOM
            if is_container(node.ctype):
                # Each item is the container's element here, as ``T{a, b}`` always is: an
                # item written as a braced list of its own - ``RVec<Jet>{{}, {4., 5.}}`` -
                # is an element built empty and an element built of two, and not a list.
                built = self.braced_items(node.ctype, node.items)
                return f"{self.class_expr(node.ctype)}([{built}])", P.POSTFIX
            return f"{self.class_expr(node.ctype)}({items})", P.POSTFIX
        return f"[{items}]", P.ATOM

    def _comma(self, node: Comma) -> Out:
        return f"comma({', '.join(self.value(item) for item in node.items)})", P.POSTFIX

    def _this(self, node: This) -> Out:
        return "self", P.ATOM

    def _throw(self, node: Throw) -> Out:
        value = self.value(node.operand) if node.operand is not None else ""
        return f"throw({value})", P.POSTFIX

    def _literal(self, node: Literal) -> Out:
        return self.literal(node)

    def _name(self, node: Name) -> Out:
        return self.name(node)

    def _call(self, node: Call) -> Out:
        return self.call(node)

    def _lambda(self, node: Lambda) -> Out:
        return self.lambda_(node)

    def _container_of(self, ctype: CType, items: str) -> str:
        """A container from a braced list, which the container asks the type of its elements
        if nothing said it; a plain list for one of two types, or of a size."""
        last = ctype.name.split("::")[-1]
        if not ctype.args and last not in active().typed_containers and last not in DEDUCING:
            return f"[{items}]"
        return f"{self.class_expr(ctype)}([{items}])"

    def class_expr(self, ctype: CType) -> str:
        """The Python that builds a ``ctype``: the program's class, ``str``, or the library's."""
        written = ctype.name.split("::")
        name = "::".join(self._unqualified(written))
        name = self.nested(name) or name
        if name in self.program.classes:
            symbol = self.class_symbols.get(name) or self.lookup(name)
            return symbol.py if symbol is not None else name
        if ctype.is_string:
            return "str"
        # A name that is no class of the program's is the host's, asked for as the program wrote
        # it: a header is written inside namespaces of the *library's* too - ``namespace
        # ROOT::Internal`` above ``RColumnElement`` - and flattening those away would turn the
        # library's ``ROOT::Internal::RPagePool::RKey`` into a name the host has not got.
        parts = name.split("::") if name in self.namespaces else written
        return self.library(Name(self.scope_where, parts, ctype.args or None))[0]

    #: Where the emitter is, for the nodes it makes up for itself.
    scope_where: Any

    _EMIT: ClassVar[dict[type, Callable[[ExprEmitter, Any], Out]]] = {
        Literal: _literal,
        Name: _name,
        Unary: _unary,
        Binary: _binary,
        Assign: _assign,
        Ternary: _ternary,
        Call: _call,
        Member: _member,
        Index: _index,
        Cast: _cast,
        SizeOf: _sizeof,
        TypeId: _typeid,
        New: _new,
        Delete: _delete,
        Lambda: _lambda,
        InitList: _init_list,
        Comma: _comma,
        This: _this,
        Throw: _throw,
    }


def zero(ctype: CType) -> str:
    """What a C++ variable of ``ctype`` starts as when the macro gives it nothing."""
    if ctype.pointer or ctype.is_smart:
        return "None"
    if ctype.is_bool:
        return "False"
    if ctype.floating:
        return "0.0"
    return "0"


def _streamed_as_address(ctype: CType) -> bool:
    """Is this a pointer to an object of a class, not one to text, which ``<<`` writes out?"""
    return ctype.is_pointer and ctype.is_class and not ctype.is_string


def _written_as(ctype: CType | None) -> str:
    """The type a free ``operator<<`` would be for, to write a value of ``ctype``."""
    if ctype is None or ctype.pointer:
        return ""
    return ctype.enum or ctype.name


def _dynamic(ctype: CType | None, classes: Any) -> bool:
    """Is ``typeid(e)`` of an ``e`` of ``ctype`` its dynamic type - an object of a polymorphic
    class, or of a type the translator does not know - which C++ evaluates ``e`` for?"""
    if ctype is None:
        return True
    if ctype.pointer or ctype.dims or not ctype.is_class or ctype.is_smart:
        return False
    return polymorphic(ctype.name, classes)


def _is_held_result(ctype: CType) -> bool:
    """Is ``ctype`` one of the dialect's objects that hold a result, itself and by value?"""
    return ctype.name in active().held_results and not ctype.pointer and not ctype.dims


def _holds_value(ctype: CType) -> bool:
    """Whether ``operator*`` reads a dialect's held result or a smart pointer's number or string.

    ``std::make_shared<int>(5)`` is the number itself here, but a library's
    ``shared_ptr<int>`` may be a value holder, so reading through one is
    :func:`~.runtime.objects.deref`, which takes either.
    """
    if _is_held_result(ctype):
        return True
    held = ctype.args[0] if ctype.is_smart and ctype.args else None
    return isinstance(held, CType) and (held.scalar or held.is_string)


def _is_atomic(ctype: CType | None) -> bool:
    """Is ``ctype`` a ``std::atomic``, whose ``=`` changes the value it keeps? Every thread
    reads that one object, so its name is never bound to another."""
    if ctype is None or ctype.pointer:
        return False
    name = ctype.name.split("::")[-1]
    return name.split("<")[0] == "atomic" or (name.startswith("atomic_") and name != "atomic_flag")


def _is_variant(ctype: CType | None) -> bool:
    """Is ``ctype`` a ``std::variant``, whose ``=`` copies a value into the object it is?

    The variant keeps the alternative it holds in the room it already has, so a name set to
    one is never rebound to another object, and the copy is the variant's own - which is
    where a throwing copy leaves it valueless.
    """
    if ctype is None or ctype.pointer or ctype.is_array:
        return False
    return ctype.name.split("::")[-1].split("<")[0] == "variant"


def _is_product(ctype: CType | None) -> bool:
    """Is ``ctype`` a ``std::pair``, whose two members a store fills in place?

    C++ assigns into the pair the object is - ``p = {a, b}`` and ``p = q`` fill ``first``
    and ``second``, and a reference, or a pointer, names one pair that is filled - so the
    name is never rebound to another object.
    """
    if ctype is None or ctype.pointer or ctype.is_array:
        return False
    return ctype.name.split("::")[-1] == "pair"


def _assigned_into(ctype: CType | None) -> bool:
    """Is ``ctype`` one of the dialect's classes set by ``=`` - a view of part of an object, or
    one whose ``operator=`` takes a number - which ``target = value`` writes into in place
    rather than rebinding the name?"""
    if ctype is None or ctype.pointer:
        return False
    return bool(active().assigned_pattern.match(ctype.name.split("::")[-1]))


def _filled_with_number(ctype: CType | None, value: CType | None) -> bool:
    """Is ``target = number`` the store that fills a matrix of the dialect's - every element
    set, as ``TMatrixT::operator=(const TElement &)`` sets them - rather than a rebinding?"""
    if ctype is None or ctype.pointer or value is None or value.pointer:
        return False
    if not (value.scalar and not value.is_string):
        return False
    return ctype.name.split("::")[-1] in active().number_filled


def _is_unaddressable_update(operand: Expr) -> bool:
    """An assignment or prefix increment, in an address context, with no reference."""
    if isinstance(operand, Assign):
        return True
    return isinstance(operand, Unary) and operand.op in ("++", "--") and not operand.postfix


def _object_value(ctype: CType | None) -> bool:
    """An object held by value - whose address is the object, even when a cell holds it."""
    return ctype is not None and ctype.is_class and not ctype.pointer and not ctype.is_smart


def _spelled(ctype: CType) -> str:
    stars = "*" * ctype.pointer or "[]"
    return f"{ctype.name}{stars}"


#: Whole-copy assignment is limited to the ordinary native integer and floating families.
_VECTOR_NUMBERS = frozenset({
    "char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int",
    "long", "unsigned long", "long long", "unsigned long long", "float", "double", "long double",
})


def _numeric_vector_type(ctype: CType | None) -> tuple[str, str] | None:
    if ctype is None or ctype.pointer or ctype.dims or ctype.callable:
        return None
    return _numeric_vector_name(ctype)


def _numeric_vector_name(ctype: CType) -> tuple[str, str] | None:
    """``std::vector<double>`` as ``("std", "double")``, and the dialect's vector of a number -
    or an alias of one, which is the same type - as ``("vector", "double")``."""
    dialect = active()
    family, _, name = ctype.name.rpartition("::")
    if family not in ("", "std") and family not in dialect.vector_namespaces:
        return None
    if name in dialect.vector_aliases and family != "std":
        return "vector", dialect.vector_aliases[name]
    if name not in ("vector", dialect.vector) or len(ctype.args) != 1:
        return None
    return _numeric_vector_element(name, ctype.args[0])


def _numeric_vector_element(name: str, element: Any) -> tuple[str, str] | None:
    if not isinstance(element, CType) or not element.scalar or element.name not in _VECTOR_NUMBERS:
        return None
    return ("std" if name == "vector" else "vector"), element.name


def _vector_lvalue(node: Expr, found: CType | None) -> bool:
    if isinstance(node, (Name, Member, Index)):
        return True
    if isinstance(node, Assign):
        return node.op == "="
    return (isinstance(node, Unary) and node.op == "*") or (
        isinstance(node, Call) and found is not None and found.reference)



def _numeric_vector_pair(left: CType | None, right: CType | None, classes: Any) -> bool:
    if left is None or right is None or left.const:
        return False
    if left.name in classes or right.name in classes:
        return False
    signature = _numeric_vector_type(left)
    return signature is not None and signature == _numeric_vector_type(right)



def _lvalue(node: Expr) -> bool:
    return isinstance(node, (Name, Member, Index)) or (isinstance(node, Unary) and node.op == "*")


def _copy_store(ctype: CType, node: Expr, found: CType | None) -> bool:
    if ctype.is_smart or not ctype.is_class or ctype.pointer or ctype.reference:
        return False
    if not _lvalue(node):
        return False
    return found is not None and found.is_class and not found.pointer


def _vector_copy_arguments(pointer: bool, copy: bool) -> str:
    if not copy:
        return f", {pointer}, False"
    return ", True" if pointer else ""
