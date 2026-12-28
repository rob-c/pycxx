"""What C++ type an expression has, as far as the macro says: the type-inference pass.

C's arithmetic depends on types Python does not track: ``i / 2`` truncates
when ``i`` is an ``int``. The translator works out the type of every
expression it can - from declarations, literals, casts, the functions the
program defines and the ``<cmath>`` ones - and ``None`` where it cannot, which
is most of a library's methods; there the runtime decides (:func:`div`).
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from dataclasses import replace as replace
from typing import Any as Any
from typing import ClassVar as ClassVar

from .base import EmitterBase as EmitterBase
from .ctype import FLOATING as FLOATING
from .ctype import INTEGRAL as INTEGRAL
from .ctype import STD_TYPEDEFS as STD_TYPEDEFS
from .ctype import CType as CType
from .ctype import canonical as canonical
from .dialect import active as active
from .freeops import UNARY as FREE_UNARY
from .freeops import FreeOperator as FreeOperator
from .freeops import choose as choose
from .limits import is_limit as is_limit
from .limits import limit_type as limit_type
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
    Expr as Expr,
)
from .nodes import Function as Function
from .nodes import (
    Index as Index,
)
from .nodes import (
    InitList as InitList,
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
    TypeId as TypeId,
)
from .nodes import (
    Unary as Unary,
)
from .symbols import Symbol as Symbol
from .traits import is_trait as is_trait
from .traits import resolved as resolved

__all__ = ["Inference", "DOUBLE", "INT", "BOOL", "arithmetic_result"]

DOUBLE = CType("double")
INT = CType("int")
BOOL = CType("bool")

#: The standard containers whose ``size()`` and ``length()`` are a count of elements. Written
#: out here rather than read from the emitter's own table, which is above this module in the
#: import graph: a declaration ``auto n = v.size()`` needs a type - for ``decltype(n)``, and
#: for the arithmetic on ``n`` - and ``size_type`` is ``unsigned long`` on this ABI.
COUNTED = frozenset(
    """vector list deque set map multiset multimap unordered_map unordered_set
    unordered_multimap unordered_multiset array forward_list stack queue
    string basic_string string_view bitset""".split()
)


def count_of(owner: CType | None, name: str) -> bool:
    """Is ``owner.name()`` a count of elements: a container's or a string's ``size``?"""
    if owner is None or owner.pointer or owner.dims or name not in ("size", "length"):
        return False
    return owner.is_string or owner.name.split("::")[-1] in COUNTED


#: The results of the C and C++ functions whose return type the translation needs.
RETURNS = {
    **dict.fromkeys(
        """sqrt cbrt exp exp2 expm1 log log10 log2 log1p pow sin cos tan asin acos atan atan2
        sinh cosh tanh asinh acosh atanh fabs floor ceil trunc round fmod remainder hypot
        erf erfc tgamma lgamma atof stod stof copysign fmin fmax""".split(),
        DOUBLE,
    ),
    **dict.fromkeys("atoi atol stoi strcmp strncmp printf sprintf rand abs".split(), INT),
    "strlen": CType("unsigned long"),
    "isnan": BOOL,
    "isinf": BOOL,
    "isfinite": BOOL,
    "to_string": CType("std::string"),
    "string": CType("std::string"),
    #: The C string searches give back text, or C's null pointer - which is ``None`` here, so
    #: ``strstr(s, t) != 0`` is a test of whether the text is there, as ROOT's macros write it.
    **dict.fromkeys("strstr strchr strrchr getenv".split(), CType("char", pointer=1)),
}

#: The standard's smart pointers and their makers, and the smart pointer each gives.
SMART_MAKERS = {
    "unique_ptr": "std::unique_ptr",
    "make_unique": "std::unique_ptr",
    "shared_ptr": "std::shared_ptr",
    "make_shared": "std::shared_ptr",
}

#: The rank of each integer type in C's usual arithmetic conversions: the standard's
#: promotion ORDER, not its width - a ``long long`` outranks a ``long`` even on a platform
#: where both are 64 bits, so a rank built from widths would collide and answer the wrong
#: one. The order is C++'s [basic.fundamental]: every unsigned sits beside its signed, and
#: each row outranks the one before it whatever widths the platform gives them.
_ORDER = ("bool", "char", "signed char", "unsigned char", "short", "unsigned short",
          "int", "unsigned int", "long", "unsigned long", "long long",
          "unsigned long long")
RANKS = {name: place for place, name in enumerate(_ORDER)}


#: The operators whose result is true or false - of each element, for an element-wise vector.
LOGICAL = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})


def is_predicate(ctype: CType | None) -> bool:
    """A dialect's predicate operators build another predicate, evaluating both operands."""
    return ctype is not None and not ctype.pointer and ctype.name in active().logical_objects


def is_elementwise(ctype: CType | None) -> bool:
    """Is ``ctype`` the dialect's element-wise vector held by value - or one of its aliases -
    whose operators work element by element?"""
    vector = active().vector
    if ctype is None or ctype.pointer or vector is None:
        return False
    return ctype.name.split("::")[-1].startswith(vector)


def _vector_result(op: str, left: CType | None, right: CType | None) -> CType | None:
    """What ``left op right`` is when either is an element-wise vector: one, of each element's
    result."""
    vector = left if is_elementwise(left) else right if is_elementwise(right) else None
    if vector is None or op in ("<<", ">>"):  # a stream's, not a vector's
        return None
    return CType(str(active().vector_bool)) if op in LOGICAL else vector


def _operated(op: str, left: CType | None, right: CType | None) -> CType | None:
    """What an arithmetic, shift or pointer ``left op right`` is."""
    if op in ("<<", ">>"):
        return arithmetic_result(left, INT) if left is not None and left.scalar else left
    if op == "-" and left is not None and right is not None:
        if (left.is_pointer or left.is_array) and (right.is_pointer or right.is_array):
            return CType(STD_TYPEDEFS.get("ptrdiff_t", "long"))
    if op in ("+", "-") and left is not None and (left.is_pointer or left.is_array):
        return left
    return arithmetic_result(left, right)


def arithmetic_result(left: CType | None, right: CType | None) -> CType | None:
    """The type C gives ``left op right`` for an arithmetic ``op``: the usual conversions.

    The winner is the operand of the greater promotion RANK - the standard's order, not a
    width, so a ``long long`` beats a ``long`` even where both are 64 bits - with the two
    rules the standard adds: an unsigned of the same rank as a signed one wins the mix, and
    a signed winner that cannot hold every value of the other operand's unsigned type gives
    way to its own unsigned counterpart (an ``unsigned int`` beside an ILP32 ``long`` is an
    ``unsigned long``). A spelling the program wrote the winner as - ``std::size_t``, a
    header's ``ULong64_t`` - is the spelling kept, as C++ keeps it.
    """
    if left is None or right is None:
        return None
    if left.floating or right.floating:
        if not (left.scalar and right.scalar):
            return None
        widest = max(FLOATING.get(left.name, 0), FLOATING.get(right.name, 0))
        return CType("float") if widest == 32 else DOUBLE
    plain = [_plain_integral(each) for each in (left, right)]
    if any(each is None for each in plain):
        return None
    winner = max(plain, key=lambda each: RANKS[each.name])
    other = plain[0] if winner is plain[1] else plain[1]
    if RANKS[winner.name] < RANKS["int"]:
        # The narrow types are promoted to int before the conversions begin, as C's own
        # first rule does: a char added to a char is an int, not a char.
        return CType("int")
    if ("unsigned" not in winner.name and "unsigned" in other.name
            and INTEGRAL[winner.name] <= INTEGRAL[other.name]):
        return _of_spellings("unsigned " + winner.name, (left, right))
    return _of_spellings(winner.name, (left, right))


def _plain_integral(ctype: CType) -> CType | None:
    """The canonical integral type an operand is - its typedef looked through - or ``None``
    for one whose rank the tables do not know."""
    name = STD_TYPEDEFS.get(ctype.name, ctype.name)
    return ctype if ctype.name in RANKS else (CType(name) if name in RANKS else None)


def _of_spellings(name: str, operands: tuple[CType, CType]) -> CType:
    """The winner's type, as an operand spelled it where one did: the type the program
    wrote is the one C++ answers with, and the one a library prints."""
    for each in operands:
        if STD_TYPEDEFS.get(each.name, each.name) == name and each.written:
            return each.value()
    return CType(name)


def _named_type(text: str, owner: CType | None = None) -> CType:
    """The type a dialect's ``method_returns`` names, as a declaration would spell it.

    A table entry is a class's name (``TMatrixD``) or a pointer to one written with the ``*`` a
    declaration has - ``Double_t*``, which a graph's ``GetX`` answers - and a pointer is what
    makes a range of it: ``std::is_sorted(g.GetX(), g.GetX() + n)`` needs the return type to say
    so, or the range is refused. A typedef is looked through as a declaration's is, so an entry
    naming ``Int_t`` is the ``int`` every arithmetic rule here is written against. ``T`` is the
    first template argument of the class whose method or member it is, and an entry may be of a
    template itself: ``Tensor<int>``.
    """
    starred = text.rstrip().endswith("*")
    base = text.rstrip().rstrip("*").strip() if starred else text
    held = owner.args[0] if base == "T" and owner is not None and owner.args else None
    if isinstance(held, CType):
        return replace(held, pointer=held.pointer + int(starred))
    name, _, inner = base.partition("<")
    args: list[Any] = [_named_type(inner.removesuffix(">"), owner)] if inner else []
    return CType(canonical(name), args, pointer=int(starred))


def _stored_numbers(owner: CType | None) -> CType | None:
    """What ``data()`` of a ``std::vector`` of numbers points to, so that ``v.data() + n`` is
    the numbers from ``n`` on, not ``n`` added to every one. A ``char`` vector's is text."""
    if owner is None or owner.name not in ("vector", "std::vector") or not owner.args:
        return None
    held = owner.args[0]
    if not isinstance(held, CType) or not held.scalar or held.name in ("char", "bool"):
        return None
    return held.pointed()


def _made_field(func: Member) -> CType | None:
    """A dialect's field maker ``MakeField<T>``: the ``shared_ptr<T>`` a value is written
    through."""
    first = func.targs[0] if func.targs else None
    result = active().template_results.get(func.name)
    if result and isinstance(first, CType):
        return _named_type(result, CType(func.name, [first]))
    if func.name not in active().field_makers or not isinstance(first, CType):
        return None
    return replace(first, pointer=first.pointer + 1)


#: The C++ names a pointer to text is spelled with: a null ``char *`` is ``None``, not 0.
CHAR_NAMES = ("char", "signed char", "unsigned char")

def _one_result(funcs: list[Any], count: int) -> CType | None:
    """What a call with ``count`` arguments returns, where each function it may go to agrees:
    ``int f(int)`` and ``double f(double)`` do not, and the call's value says which it was."""
    taking = [func for func in funcs if _takes(func, count)] or funcs
    kinds = [(func.returns.name, func.returns.pointer, func.returns.args) for func in taking]
    return taking[0].returns if taking and kinds.count(kinds[0]) == len(kinds) else None


def _takes(func: Any, count: int) -> bool:
    needed = sum(param.default is None and not param.pack for param in func.params)
    return needed <= count and (
        func.variadic or count <= len(func.params) or any(param.pack for param in func.params)
    )


def _conversion_rank(given: CType, wanted: CType) -> int:
    """A promotion is better than a conversion even when both widen the number."""
    if given.name == wanted.name:
        return 0
    if given.name == "float" and wanted.name == "double":
        return 1
    if given.integral and INTEGRAL[given.name] < INTEGRAL["int"] and wanted.name == "int":
        return 1
    return 2


def _better(left: list[int], right: list[int]) -> bool:
    """C++ requires a better conversion somewhere and a worse one nowhere."""
    return left != right and all(a <= b for a, b in zip(left, right, strict=True))


def _arithmetic_candidate(func: Function) -> bool:
    """A free function whose conversions are completely known from arithmetic types."""
    if func.variadic or func.template is not None or func.body is None:
        return False
    return all(p.ctype.scalar and not p.ctype.reference and not p.pack for p in func.params)


def _best_arithmetic(taking: list[Function], types: list[CType]) -> Function | None:
    """An exact match on one input cannot compensate for a conversion on another."""
    scores = {
        f: [_conversion_rank(t, p.ctype) for t, p in zip(types, f.params, strict=False)]
        for f in taking
    }
    for f, score in scores.items():
        if all(_better(score, other) for g, other in scores.items() if g is not f):
            return f
    return None


#: The two members of a ``std::pair``, in the order of its template arguments.
PAIR_MEMBERS = ("first", "second")

#: The spellings a ``std::pair`` is named with: the standard's, and the one its own short
#: name is written as inside ``std``.
PAIR_NAMES = frozenset({"pair", "std::pair"})


def pair_half(owner: CType, name: str) -> CType | None:
    """What ``first`` or ``second`` of a ``std::pair`` of type ``owner`` is: the template
    argument that member is.

    A pair is no class of the program's, so its two members are named nowhere else: without
    this, ``p.first`` has no type and a call given it goes to whatever overload accepts
    anything - ``fill(p.first, seed)`` to a template written for a container's element.
    """
    if name not in PAIR_MEMBERS or owner.name not in PAIR_NAMES or len(owner.args) != 2:
        return None
    half = owner.args[PAIR_MEMBERS.index(name)]
    return half if isinstance(half, CType) else None


class Inference(EmitterBase):
    """The emitter's type pass: :meth:`typeof` of any expression, or ``None``."""

    def symbol(self, name: Name) -> Symbol | None:
        raise NotImplementedError

    def typeof(self, node: Any) -> CType | None:
        rule = self._RULES.get(type(node))
        return rule(self, node) if rule is not None else None

    def _type_literal(self, node: Literal) -> CType | None:
        if node.ctype == "char*":
            return CType("char", pointer=1, const=True)
        if node.kind == "null":
            return CType("nullptr_t", pointer=1)
        return CType(node.ctype)

    def _type_name(self, node: Name) -> CType | None:
        symbol = self.symbol(node)
        if symbol is None:
            return self._type_unbound(node)
        if symbol.ctype is None:
            return None
        if symbol.ctype.pointer:
            return replace(symbol.ctype, reference=False)
        return symbol.ctype.value() if not symbol.ctype.dims else symbol.ctype

    def _type_unbound(self, node: Name) -> CType | None:
        """A name that is none of the macro's variables: a limit, a trait, or a class's data
        member named through its class - ``decltype(Event::id)`` is the member's type."""
        if is_limit(node.parts, node.targs):
            kind = resolved(node.targs[0], self.program) if node.targs else None
            return limit_type(kind, node.last)
        if is_trait(node):
            return BOOL
        info = self.program.classes.get(node.parts[-2]) if len(node.parts) > 1 else None
        found = info.fields.get(node.last) if info is not None else None
        return found.ctype if found is not None else None

    def free_operator(self, op: str, operands: list[CType | None]) -> FreeOperator | None:
        """The macro's own ``operator<op>`` defined outside a class that operands of these
        types call, if there is one."""
        candidates = self.free_ops.get("operator" + op)
        if not candidates:
            return None
        return choose(candidates, operands, self.program.classes)

    def _free_result(self, op: str, operands: list[CType | None]) -> CType | None:
        """What the macro's own operator called by ``op`` returns, ``auto`` being unknown."""
        chosen = self.free_operator(op, operands)
        returns = chosen.func.returns if chosen is not None else None
        return returns.value() if returns is not None and not returns.is_auto else None

    def _type_unary(self, node: Unary) -> CType | None:
        inner = self.typeof(node.operand)
        operands = [inner, CType("int")] if node.postfix else [inner]
        own = self._free_result(node.op, operands) if node.op in FREE_UNARY else None
        return own if own is not None else self._builtin_unary(node, inner)

    def _builtin_unary(self, node: Unary, inner: CType | None) -> CType | None:
        if node.op == "!":
            return inner if is_predicate(inner) else BOOL
        if node.op == "*":
            return self._dereferenced_type(inner)
        if node.op == "&":
            return inner.pointed() if inner is not None else None
        if node.op in ("-", "+", "~"):
            return arithmetic_result(inner, INT) if inner is not None and inner.scalar else inner
        return inner

    def _dereferenced_type(self, inner: CType | None) -> CType | None:
        if inner is not None and (inner.pointer or inner.dims):
            return inner.element()
        held = inner.args[0] if inner is not None and inner.is_smart and inner.args else None
        if isinstance(held, CType):
            return held  # ``*p`` of a ``std::unique_ptr<T>`` is the ``T`` it holds
        called = self._member_result(inner, "operator*")
        if called is not None:
            return called  # ``*c`` of a class of the program's: its own operator* is the call
        return self.reader_element(inner, "value") or inner

    def _member_result(self, inner: CType | None, name: str) -> CType | None:
        """What a class of the program's own ``name`` operator returns - the deref of one of
        its objects is that call, so its return is what the deref is - or ``None``."""
        info = self.program.classes.get(inner.name) if inner is not None else None
        if info is None or name not in info.methods:
            return None
        returns = info.methods[name][0].returns
        return returns.value() if returns is not None and not returns.is_auto else None

    def _type_binary(self, node: Binary) -> CType | None:
        left, right = self.typeof(node.left), self.typeof(node.right)
        own = self._free_result(node.op, [left, right])
        if own is not None:
            return own
        if (
            left is not None
            and right is not None
            and (left.name, node.op) in active().right_result_operators
        ):
            return right
        if node.op in ("&&", "||") and is_predicate(left):
            return left
        vector = _vector_result(node.op, left, right)
        if vector is not None:
            return vector
        if node.op in LOGICAL:
            return BOOL
        if node.op == "+" and left is not None and left.name == "std::string" and left.is_string:
            return left  # ``s + x``: a ``std::string``, joined to whatever ``x`` is written as
        return _operated(node.op, left, right)

    def _type_assign(self, node: Assign) -> CType | None:
        return self.typeof(node.target)

    def _type_ternary(self, node: Ternary) -> CType | None:
        yes, no = self.typeof(node.yes), self.typeof(node.no)
        if yes is not None and no is not None and yes.scalar and no.scalar:
            # one type both ways is that type - two chars a char, not an int
            return yes if yes.name == no.name else arithmetic_result(yes, no)
        return yes if yes is not None and no is not None and yes.name == no.name else None

    def _type_cast(self, node: Cast) -> CType | None:
        return node.ctype

    def _type_sizeof(self, node: SizeOf) -> CType | None:
        return CType("unsigned long")

    def _type_typeid(self, node: TypeId) -> CType | None:
        return CType("std::type_info", const=True)

    def _type_new(self, node: New) -> CType | None:
        """``new T`` is a ``T*``; ``new T[n][m]``, rows of an array, is taken as a ``T**``:
        indexed twice, as the array of arrays it is."""
        ctype = node.ctype
        if ctype.dims:
            return CType(ctype.name, pointer=ctype.pointer + 1 + len(ctype.dims))
        return ctype.pointed()

    def _type_index(self, node: Index) -> CType | None:
        inner = self.typeof(node.obj)
        if inner is None:
            return CType("char") if self.text_answer(node.obj) else None
        if inner.is_string and not inner.dims:
            return CType("char")
        if inner.is_array or inner.is_pointer:
            return inner.element()
        if inner.name in ("std::vector", "vector") and len(inner.args) == 1:
            # ``v[i]`` of a vector is one of its elements, so ``&v[i]`` is a pointer into it
            # and ``&v[i] + n`` moves along the vector rather than adding to the element.
            held = inner.args[0]
            if isinstance(held, CType):
                return held
        return self.reader_element(inner, "array")

    def text_answer(self, node: Expr) -> bool:
        """Is ``node`` what a method the dialect knows to answer with text gives back?"""
        if not isinstance(node, Call) or not isinstance(node.func, Member):
            return False
        return node.func.name in active().text_methods

    def _type_comma(self, node: Comma) -> CType | None:
        return self.typeof(node.items[-1])

    def _type_this(self, node: This) -> CType | None:
        return CType(self.scope.klass, pointer=1) if self.scope.klass else None

    def _type_init_list(self, node: InitList) -> CType | None:
        return node.ctype

    def _type_call(self, node: Call) -> CType | None:
        func = node.func
        if isinstance(func, Name):
            return self._named_call(func, node)
        if isinstance(func, Member):
            return self._method_call(func)
        return None

    def _named_call(self, func: Name, node: Call) -> CType | None:
        symbol = self.symbol(func)
        if symbol is None and is_limit(func.parts, func.targs):
            return limit_type(func.targs[0] if func.targs else None, func.last)
        if symbol is None:
            return self._library_call(func, node)
        if symbol.kind == "class":
            return CType(symbol.name)
        if symbol.kind in ("function", "method", "static", "member"):
            return self._function_result(func, node, symbol)
        if symbol.ctype is not None:
            called = active().method_returns.get((symbol.ctype.name, "operator()"))
            if called:
                return _named_type(called, symbol.ctype)
        return None

    def _function_result(self, func: Name, node: Call, symbol: Symbol) -> CType | None:
        """What a function of the program's returns - an instance's, for a template."""
        funcs = self.function_named(symbol)
        if funcs and funcs[0].template is not None:
            return self.instance_returns(func, node, symbol)
        if symbol.kind == "function" and symbol.name in self.shared:
            return None
        chosen = self.arithmetic_overload(symbol, node, funcs)
        return chosen.returns if chosen is not None else _one_result(funcs, len(node.args))

    def arithmetic_overload(
        self, symbol: Symbol, node: Call, funcs: list[Function]
    ) -> Function | None:
        """Resolve before Python erases distinctions like int/long and float/double.

        Leave open session overload sets and unknown argument types to the runtime.
        """
        if symbol.kind != "function" or len(funcs) < 2 or symbol.name in self.shared:
            return None
        taking = [f for f in funcs if _takes(f, len(node.args))]
        if not taking or not all(_arithmetic_candidate(f) for f in taking):
            return None
        args = [self.typeof(arg) for arg in node.args]
        types = [kind for kind in args if kind is not None and kind.scalar and not kind.enum]
        if len(types) != len(args):
            return None
        best = _best_arithmetic(taking, types)
        if best is None:
            raise self.refuse(f"an ambiguous call of the function {symbol.name}", node)
        return best

    def _library_call(self, func: Name, node: Call) -> CType | None:
        parts = func.parts[1:] if func.parts[0] == "std" else func.parts
        numeric = active().numeric_namespaces.get(parts[0]) if len(parts) == 2 else None
        if numeric is not None:
            integers, overloaded = numeric
            if parts[1] in overloaded:
                return self._overloaded(node)
            return INT if parts[1] in integers else DOUBLE
        if len(parts) != 1:
            # ``T::f(...)``, a static call written through its class, asks the same question
            # as ``t.f(...)`` on one of its objects - what the class gives back by value.
            kept = active().method_returns.get((parts[-2], parts[-1]))
            return CType(kept) if kept is not None else None
        name = parts[0]
        smart = SMART_MAKERS.get(name)
        if smart is not None:
            return CType(smart, list(func.targs or []))
        return self._numeric_call(name, node)

    def _overloaded(self, node: Call) -> CType | None:
        """``Abs(x)``, ``Min(a, b)`` of a numeric namespace: the type of the argument, or the
        arguments' common type, which the overload chosen returns."""
        if len(node.args) == 1:
            return self.typeof(node.args[0])
        if len(node.args) == 2:
            return arithmetic_result(self.typeof(node.args[0]), self.typeof(node.args[1]))
        return None

    def _numeric_call(self, name: str, node: Call) -> CType | None:
        """The type of ``min``, ``max`` and ``abs`` - their arguments' - and the fixed ones."""
        common = self._common_type_call(name, node)
        if common is not None:
            return common
        if name in ("min", "max") and len(node.args) == 2:
            return arithmetic_result(self.typeof(node.args[0]), self.typeof(node.args[1]))
        if name == "abs" and node.args:
            return self.typeof(node.args[0])
        found = RETURNS.get(name)
        if found is None:
            return self._class_or_return(name, node)
        vector = self._elementwise_argument(node)
        return vector if vector is not None else found

    def _common_type_call(self, name: str, node: Call) -> CType | None:
        """The common type of a call's arguments, where the dialect says its result is one."""
        mode = active().common_type_calls.get(name)
        if mode is None or not node.args:
            return None
        kinds = [self.typeof(arg) for arg in node.args]
        if any(kind is None for kind in kinds):
            return None
        elements: list[CType] = []
        vector: CType | None = None
        for kind in kinds:
            assert kind is not None
            if is_elementwise(kind):
                vector = vector if vector is not None else kind
                held = kind.args[0] if kind.args else None
                if not isinstance(held, CType) or not held.scalar:
                    return None
                elements.append(held)
            elif kind.scalar:
                elements.append(kind)
            else:
                return None
        common = elements[0]
        for each in elements[1:]:
            combined = arithmetic_result(common, each)
            if combined is None:
                return None
            common = combined
        if mode == "vector" or (mode == "auto" and vector is not None):
            if vector is None:
                return None
            return CType(vector.name, [common])
        return common if mode in ("scalar", "auto") else None

    def _elementwise_argument(self, node: Call) -> CType | None:
        """The vector type of a maths call given one - an RVec is returned element by element."""
        for arg in node.args:
            kind = self.typeof(arg)
            if is_elementwise(kind):
                return kind
        return None

    def _class_or_return(self, name: str, node: Call) -> CType | None:
        """What a name the program did not declare is: the dialect's known return, or - a name
        ROOT spells as a class - the class whose object the call makes, which is what an
        initialisation from it then converts."""
        named = active().returns.get(name)
        if named is not None or not active().class_pattern.match(name):
            return named
        targs = list(node.func.targs or []) if isinstance(node.func, Name) else []
        return CType(name, targs)

    def reader_element(self, ctype: CType | None, kind: str) -> CType | None:
        """What a dialect's reader reads, by ``kind``: ``*r`` of a value reader ``R<T>``, or
        ``r[i]`` of an array reader - ``T`` - or ``None`` when ``ctype`` is no such reader."""
        # Raw pointers/arrays dereference to the reader itself before its operator* applies.
        if ctype is None or ctype.pointer or ctype.dims:
            return None
        dialect = active()
        readers = dialect.value_readers if kind == "value" else dialect.array_readers
        if ctype.name not in readers:
            return None
        if ctype.name in self.program.classes or len(ctype.args) != 1:
            return None
        argument = ctype.args[0]
        return argument if isinstance(argument, CType) else None

    def reader_method(self, func: Member, kind: str) -> CType | None:
        owner = self.typeof(func.obj)
        if owner is not None and func.arrow and owner.pointer == 1:
            owner = owner.element()
        return self.reader_element(owner, kind)

    def _reader_method_type(self, func: Member) -> CType | None:
        read = self.reader_method(func, "value") if func.name == "Get" else None
        if read is not None:
            return read.pointed()
        read = self.reader_method(func, "array") if func.name == "At" else None
        if read is not None:
            return read
        return None

    def _method_call(self, func: Member) -> CType | None:
        owner = self.typeof(func.obj)
        read = self._reader_method_type(func)
        if read is not None:
            return read
        if count_of(owner, func.name):
            return CType("unsigned long")
        return self._class_method_type(owner, func)

    def _class_method_type(self, owner: CType | None, func: Member) -> CType | None:
        held = self._smart_pointer(owner, func.name)
        if held is not None:
            return held
        if owner and owner.name in active().held_results and func.arrow and owner.args:
            owner = owner.args[0]
        if owner and owner.name == "std::vector" and func.name in ("front", "back", "at"):
            return _named_type("T", owner)
        info = self.program.classes.get(owner.name) if owner is not None else None
        if info is None:
            stored = _stored_numbers(owner) if func.name == "data" else None
            if stored is not None:
                return stored
            kept = active().method_returns.get((owner.name, func.name)) if owner else None
            return _named_type(kept, owner) if kept is not None else _made_field(func)
        methods = info.methods.get(func.name, [])
        return methods[0].returns if methods else None

    def _smart_pointer(self, owner: CType | None, name: str) -> CType | None:
        """``p.get()`` and ``p.release()``: the pointer to what a smart pointer holds.

        The type matters where the answer is used as a pointer - ``buf.get() + n`` is the
        buffer from ``n`` on, not ``n`` added to every element of it - so it is the held
        type with one more level of pointer.
        """
        if owner is None or not owner.is_smart or name not in ("get", "release"):
            return None
        held = next(iter(owner.args), None)
        assert isinstance(held, CType), "a smart pointer's argument is the type it holds"
        return replace(held, pointer=held.pointer + 1, dims=[])

    def _type_member(self, node: Member) -> CType | None:
        owner = self.typeof(node.obj)
        if owner is None:
            return None
        half = pair_half(owner, node.name)
        if half is not None:
            return half
        info = self.program.classes.get(owner.name)
        if info is None:
            kept = active().data_members.get((owner.name, node.name))
            return _named_type(kept, owner) if kept is not None else None
        found = info.fields.get(node.name) or info.statics.get(node.name)
        return found.ctype if found is not None else None

    def function_named(self, symbol: Symbol) -> list[Any]:
        """The functions a function or method symbol stands for."""
        raise NotImplementedError

    def instance_returns(self, func: Name, node: Call, symbol: Symbol | None) -> CType | None:
        """What a call of a function template returns, when its arguments are known."""
        raise NotImplementedError

    _RULES: ClassVar[dict[type, Callable[[Inference, Any], CType | None]]] = {
        Literal: _type_literal,
        Name: _type_name,
        Unary: _type_unary,
        Binary: _type_binary,
        Assign: _type_assign,
        Ternary: _type_ternary,
        Cast: _type_cast,
        SizeOf: _type_sizeof,
        TypeId: _type_typeid,
        New: _type_new,
        Index: _type_index,
        Comma: _type_comma,
        This: _type_this,
        InitList: _type_init_list,
        Call: _type_call,
        Member: _type_member,
    }

    def is_pointer(self, node: Expr) -> bool:
        """Is this a pointer whose null this kit holds as ``None`` - an object's, a ``char *``'s.

        A ``char *`` is text, and C's null pointer is the ``None`` beside it, so
        ``strstr(s, t) != 0`` - which ROOT's own macros select on - asks whether the text is
        there at all. The pointers that are addresses stay numbers, and compare as numbers.
        """
        found = self.typeof(node)
        if found is None:
            return False
        if found.is_object_pointer or found.name == "nullptr_t":
            return True
        return found.is_pointer and found.name in CHAR_NAMES
