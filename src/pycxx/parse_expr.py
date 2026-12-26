"""Reading C++ expressions, with C++'s precedence and its ambiguities guessed as a compiler would.

Binary operators are read by precedence climbing over :data:`LEVELS`; the
rest - prefix operators, casts in their four spellings, ``sizeof``, ``new``
and ``delete``, lambdas, braced lists, and the postfix calls, subscripts
and member accesses - each have a small reader. The guesses a C++ parser
must make are made from what is known about names: ``(T)x`` is a cast when
``T`` is a type, ``f<T>(x)`` a template call when ``T`` is.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable as Callable
from typing import Any as Any
from typing import ClassVar as ClassVar

from .ctype import BUILTIN_WORDS as BUILTIN_WORDS
from .ctype import CType as CType
from .ctype import builtin_name as builtin_name
from .ctype import canonical as canonical
from .cursor import KEYWORDS as KEYWORDS
from .cursor import STD_NAMES as STD_NAMES
from .cursor import NoParse as NoParse
from .cursor import is_template as is_template
from .dialect import active as active
from .errors import Where as Where
from .literals import number as number
from .literals import user_literal as user_literal
from .nodes import (
    Assign as Assign,
)
from .nodes import (
    Binary as Binary,
)
from .nodes import (
    Block as Block,
)
from .nodes import (
    Call as Call,
)
from .nodes import (
    Capture as Capture,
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
    Fold as Fold,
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
    Param as Param,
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
from .parse_types import TypeParser as TypeParser
from .tokens import Token as Token
from .tokens import unescape as unescape

__all__ = ["ExprParser", "LEVELS", "ASSIGNMENTS"]

#: The binary operators, loosest first.
LEVELS = [
    ("||", "or"),
    ("&&", "and"),
    ("|", "bitor"),
    ("^", "xor"),
    ("&", "bitand"),
    ("==", "!=", "not_eq"),
    ("<", ">", "<=", ">=", "<=>"),
    ("<<", ">>"),
    ("+", "-"),
    ("*", "/", "%"),
    (".*", "->*"),
]

#: The alternative spellings C++ has for some operators.
ALTERNATIVES = {"or": "||", "and": "&&", "bitor": "|", "xor": "^", "bitand": "&", "not_eq": "!="}

#: The assignment operators.
ASSIGNMENTS = frozenset("= += -= *= /= %= &= |= ^= <<= >>=".split())

#: The operators a fold expression may apply to a pack (C++ [expr.prim.fold]).
FOLD_OPERATORS = frozenset(
    ", + - * / % ^ & | = < > << >> += -= *= /= %= ^= &= |= <<= >>= == != <= >= && || .* ->*".split()
)

#: The prefix operators.
PREFIX = frozenset("+ - ! ~ * & ++ -- not compl".split())

#: The four named casts.
NAMED_CASTS = {
    "static_cast": "static",
    "dynamic_cast": "dynamic",
    "reinterpret_cast": "reinterpret",
    "const_cast": "const",
}


class ExprParser(TypeParser):
    """The part of the parser that reads expressions."""

    def block(self) -> Block:
        raise NotImplementedError

    def parameters(self) -> tuple[list[Param], bool]:
        raise NotImplementedError

    # -- the precedence ladder ------------------------------------------------

    def expression(self) -> Expr:
        """A full expression, commas and all."""
        first = self.assignment()
        if not self.at_(","):
            return first
        items = [first]
        while self.accept(","):
            items.append(self.assignment())
        return Comma(first.where, items)

    def assignment(self) -> Expr:
        """An expression where a comma would end it: an argument, an initialiser."""
        if self.at_("throw"):
            where = self.take().where
            operand = None if self.at_(";", ")", ",") else self.assignment()
            return Throw(where, operand)
        left = self.ternary()
        token = self.peek()
        if token.kind == "op" and token.text in ASSIGNMENTS and not self._closes_angle(token):
            self.take()
            value = self.initializer_value()
            return Assign(token.where, token.text, left, value)
        return left

    def initializer_value(self) -> Expr:
        return self.braced() if self.at_("{") else self.assignment()

    def ternary(self) -> Expr:
        cond = self.binary(0)
        if not self.at_("?"):
            return cond
        where = self.take().where
        self.angle, saved = 0, self.angle
        try:
            yes = self.expression()
        finally:
            self.angle = saved
        self.expect(":")
        return Ternary(where, cond, yes, self.assignment())

    def constant(self) -> Any:
        return self.ternary()

    def _closes_angle(self, token: Token) -> bool:
        return self.angle > 0 and token.text in (">", ">>", ">=", ">>=")

    def binary(self, level: int) -> Expr:
        if level == len(LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        operators = LEVELS[level]
        while True:
            token = self.peek()
            if token.kind not in ("op", "id") or token.text not in operators:
                return left
            if self._closes_angle(token):
                return left
            self.take()
            right = self.binary(level + 1)
            left = Binary(token.where, ALTERNATIVES.get(token.text, token.text), left, right)

    # -- prefix ---------------------------------------------------------------

    def unary(self) -> Expr:
        token = self.peek()
        special = self._PREFIXED.get(token.text) if token.kind in ("id", "op") else None
        if special is not None:
            return special(self)
        if token.text in PREFIX and token.kind in ("op", "id"):
            self.take()
            op = {"not": "!", "compl": "~"}.get(token.text, token.text)
            return Unary(token.where, op, self.unary())
        if token.is_("("):
            cast = self.trial(self._c_cast)
            if cast is not None:
                return cast
        return self.postfix(self.primary())

    def _c_cast(self) -> Expr:
        where = self.take().where
        strict = self.trial(lambda: self.type_id(strict=True))
        ctype = strict or self.type_id()
        self.expect(")")
        lambda_decay = strict is not None and self.at_("+") and self.peek(1).is_("[")
        if not lambda_decay and not _casts(strict is not None, ctype, self.peek()):
            raise NoParse
        return Cast(where, ctype, self.unary(), "c")

    def _sizeof(self) -> Expr:
        where = self.take().where
        pack = self.accept("...")
        if self.at_("("):
            ctype = self.trial(self._bracketed_type)
            if ctype is not None:
                return SizeOf(where, ctype, None, pack=pack)
        return SizeOf(where, None, self.unary(), pack=pack)

    def _typeid(self) -> Expr:
        """``typeid(T)`` of a type - tried first, as C++ reads it - or ``typeid(e)``; then
        what follows it, ``.name()``, as it would any other postfix expression."""
        where = self.take().where
        ctype = self.trial(self._bracketed_type)
        operand = None if ctype is not None else self._parenthesised()
        return self.postfix(TypeId(where, ctype, operand))

    def _bracketed_type(self) -> CType:
        self.expect("(")
        ctype = self.type_id(strict=True)
        self.expect(")")
        return ctype

    def _new(self) -> Expr:
        where = self.take().where
        place = self._parenthesised() if self.at_("(") else None
        ctype = self.pointers(self.specifiers().ctype)
        count = None
        if self.accept("["):
            count = self.expression()
            self.expect("]")
            inner = []  # ``new float[n][2]``: n rows of float[2]
            while self.accept("["):
                inner.append(self.expression())
                self.expect("]")
            ctype = dataclasses.replace(ctype, dims=inner) if inner else ctype
        if place is not None:
            # ``new (slot) T(args)``: built in memory given to it, a container's slot, and
            # ``new (slot) T[n]{a, b}``, an array of ``T`` built there.
            if self.at_("{"):
                return New(where, ctype, self.braced().items, count, braces=True, place=place)
            return New(where, ctype, self.arguments() if self.at_("(") else [], count, place=place)
        if self.at_("("):
            return New(where, ctype, self.arguments(), count)
        if self.at_("{"):
            return New(where, ctype, self.braced().items, count, braces=True)
        return New(where, ctype, None, count)

    def _delete(self) -> Expr:
        where = self.take().where
        array = False
        if self.accept("["):
            self.expect("]")
            array = True
        return Delete(where, self.unary(), array)

    def _rooted(self) -> Expr:
        if self.peek(1).is_("new"):
            self.take()
            return self._new()
        if self.peek(1).is_("delete"):
            self.take()
            return self._delete()
        return self.postfix(self.primary())

    def _alignof(self) -> Expr:
        """``alignof(T)``: the alignment of a type, as ``sizeof`` its size."""
        found = self._sizeof()
        assert isinstance(found, SizeOf)
        found.alignment = True
        return found

    def _unsupported(self) -> Expr:
        word = self.peek().text
        raise self.refuse(f"{word} is not something this translator turns into Python")

    def _typename(self) -> Expr:
        """``typename T::type(x)`` or ``{x}``: a value of a type named through a template's
        parameter, built as any named type is."""
        where = self.take().where
        parts, args = self.qualified_type()
        name = Name(where, parts, args or None)
        if self.at_("{"):
            return self.postfix(name)
        return self.postfix(Call(where, name, self.arguments()))

    _PREFIXED: ClassVar[dict[str, Callable[[ExprParser], Expr]]] = {
        "sizeof": _sizeof,
        "alignof": _alignof,
        "new": _new,
        "delete": _delete,
        "::": _rooted,
        "typeid": _typeid,
        "typename": _typename,
        "co_await": _unsupported,
        "noexcept": _unsupported,
    }

    # -- postfix --------------------------------------------------------------

    def postfix(self, expr: Expr) -> Expr:
        while True:
            token = self.peek()
            handler = self._POSTFIX.get(token.text) if token.kind == "op" else None
            if handler is None or (token.is_("{") and not self._constructs(expr)):
                return expr
            expr = handler(self, expr)

    def _constructs(self, expr: Expr) -> bool:
        """Is ``expr {`` a type built from a braced list - ``T{a, b}`` - rather than a block?

        No expression ends where a block begins, and a variable is never followed by a
        brace: a name before one is a type, the library's if not the program's."""
        return isinstance(expr, Name) and not (
            len(expr.parts) == 1 and self.is_variable(expr.last)
        )

    def _call(self, expr: Expr) -> Expr:
        where = self.peek().where
        return Call(where, expr, self.arguments())

    def arguments(self) -> list[Expr]:
        """``(a, b, c)``: the arguments of a call or constructor."""
        self.expect("(")
        self.angle, saved = 0, self.angle
        try:
            args = self.listed(self._argument, ")")
            self.expect(")")
        finally:
            self.angle = saved
        return args

    def _argument(self) -> Expr:
        argument = self.initializer_value()
        if self.accept("..."):
            return Unary(argument.where, "...", argument, postfix=True)
        return argument

    def _index(self, expr: Expr) -> Expr:
        where = self.take().where
        self.angle, saved = 0, self.angle
        try:
            index = self.expression()
        finally:
            self.angle = saved
        self.expect("]")
        return Index(where, expr, index)

    def _member(self, expr: Expr) -> Expr:
        token = self.take()
        self.accept("template")
        while self.peek().kind == "id" and self.peek(1).is_("::"):
            # ``h->TF1::GetXaxis()``: a base's member by name, which is the member itself here.
            self.take()
            self.take()
        if self.accept("~"):
            name = "~" + self.identifier()
        elif self.at_("operator"):
            name = self.operator_name()
        else:
            name = self.identifier()
        targs = self._member_targs() if self.at_("<") else None
        return Member(token.where, expr, name, token.text == "->", targs)

    def _member_targs(self) -> list[Any] | None:
        """``a.get<T>(...)``: a member template's arguments - whatever they are, when a call
        follows them."""
        return self.trial(self._called_targs)

    def _called_targs(self) -> list[Any]:
        args = self.template_args()
        if not self.at_("("):
            raise NoParse
        return args

    def _increment(self, expr: Expr) -> Expr:
        token = self.take()
        return Unary(token.where, token.text, expr, postfix=True)

    def _braces(self, expr: Expr) -> Expr:
        assert isinstance(expr, Name)
        braced = self.braced()
        alias = self._alias(list(expr.parts), expr.targs or [])
        braced.ctype = alias or CType(canonical(expr.text), expr.targs or [])
        return braced

    _POSTFIX: ClassVar[dict[str, Callable[[ExprParser, Expr], Expr]]] = {
        "(": _call,
        "[": _index,
        ".": _member,
        "->": _member,
        "++": _increment,
        "--": _increment,
        "{": _braces,
    }

    # -- primaries ------------------------------------------------------------

    def primary(self) -> Expr:
        token = self.peek()
        reader = self._PRIMARY_KIND.get(token.kind)
        if reader is not None:
            return reader(self)
        special = self._PRIMARY_WORD.get(token.text)
        if special is not None:
            return special(self)
        if token.kind == "id" and token.text in BUILTIN_WORDS:
            return self._functional_cast()
        if token.kind == "id" and token.text not in KEYWORDS:
            return self.name()
        if token.is_("::"):
            return self.name()
        self.fail("an expression was expected")
        raise AssertionError  # pragma: no cover

    def _number(self) -> Expr:
        token = self.take()
        suffixed = user_literal(token.text)
        if suffixed is not None:
            # ``0.1_normal`` is a call of the library's ``operator""_normal`` on ``0.1``.
            digits, suffix = suffixed
            value, ctype = number(digits, token.where)
            kind = "int" if isinstance(value, int) else "float"
            operand = Literal(token.where, kind, value, ctype)
            return Call(token.where, Name(token.where, ['operator""' + suffix]), [operand])
        value, ctype = number(token.text, token.where)
        kind = "int" if isinstance(value, int) else "float"
        return Literal(token.where, kind, value, ctype)

    def _string(self) -> Expr:
        token = self.peek()
        parts = []
        while self.peek().kind == "str":
            parts.append(unescape(self.take().text))
        ctype = "char*"
        suffix = self.peek()
        if suffix.kind == "id" and not suffix.space and suffix.text in ("s", "sv"):
            self.take()
            ctype = "std::string"
        return Literal(token.where, "str", "".join(parts), ctype)

    def _character(self) -> Expr:
        token = self.take()
        text = unescape(token.text)
        value = 0
        for char in text:
            value = value * 256 + ord(char)
        return Literal(token.where, "char", value, "char")

    _PRIMARY_KIND: ClassVar[dict[str, Callable[[ExprParser], Expr]]] = {
        "num": _number,
        "str": _string,
        "chr": _character,
    }

    def _true(self) -> Expr:
        token = self.take()
        return Literal(token.where, "bool", token.text == "true", "bool")

    def _null(self) -> Expr:
        return Literal(self.take().where, "null", None, "nullptr_t")

    def _this(self) -> Expr:
        return This(self.take().where)

    def _parenthesised(self) -> Expr:
        fold = self.trial(self._fold)
        if fold is not None:
            return fold
        self.take()
        self.angle, saved = 0, self.angle
        try:
            inner = self.expression()
        finally:
            self.angle = saved
        self.expect(")")
        return inner

    def _fold(self) -> Expr:
        """``(pattern op ...)``, ``(... op pattern)``, ``(init op ... op pattern)`` and
        ``(pattern op ... op init)``: one operator applied across a parameter pack's own
        arguments, which the copy of a template's body writes out once per argument.

        Which of the four it is, is where the ``...`` sits and which side a value that is
        no pack is on; a fold with no value of its own - a unary fold - is empty when so
        is the pack, and then it is the operator's identity.
        """
        where = self.take().where
        if self.accept("..."):
            op = self._fold_operator()
            pattern = self.unary()
            self.expect(")")
            return Fold(where, op, pattern, None, right=False)
        first = self.unary()
        op = self._fold_operator()
        self.expect("...")
        if not self.at_(")"):
            # ``(a op ... op b)``: C++ writes the same operator on both sides. Which of the
            # two is the pack's, and so which is the init, is what the arguments a call
            # gives the pack decide, so both are kept and the copy reads them.
            self.expect(op)
            second = self.unary()
            self.expect(")")
            return Fold(where, op, second, first, right=True)
        self.expect(")")
        return Fold(where, op, first, None, right=True)

    def _fold_operator(self) -> str:
        """The operator between a fold's pattern and its ``...``."""
        token = self.peek()
        if token.kind != "op" or token.text not in FOLD_OPERATORS:
            raise NoParse
        return self.take().text

    def _named_cast(self) -> Expr:
        token = self.take()
        self.expect("<")
        self.angle += 1
        try:
            ctype = self.type_id()
            self.split_shift()
            self.expect(">")
        finally:
            self.angle -= 1
        self.expect("(")
        operand = self.expression()
        self.expect(")")
        return Cast(token.where, ctype, operand, NAMED_CASTS[token.text])

    def _functional_cast(self) -> Expr:
        where = self.peek().where
        words = []
        while self.peek().kind == "id" and self.peek().text in BUILTIN_WORDS:
            words.append(self.take().text)
        return self._converted(where, CType(builtin_name(words)))

    def _converted(self, where: Where, ctype: CType) -> Expr:
        """What follows ``T`` in ``T(x)`` or ``T{x}``, with ``T`` a number's type: its value."""
        if self.at_("{"):
            items = self.braced()
            operand: Expr = items.items[0] if items.items else Literal(where, "int", 0, "int")
        else:
            args = self.arguments()
            operand = args[0] if args else Literal(where, "int", 0, "int")
        return Cast(where, ctype, operand, "functional")

    def _lambda(self) -> Expr:
        where = self.take().where
        captures = self.listed(self._capture, "]")
        self.expect("]")
        params: list[Param] = []
        if self.at_("("):
            params, _ = self.parameters()
        mutable = False
        while self.at_("mutable", "constexpr", "noexcept"):
            mutable = self.take().text == "mutable" or mutable
        returns = None
        if self.accept("->"):
            returns = self.type_id()
        return Lambda(where, captures, params, self.block(), returns, mutable)

    def _capture(self) -> Capture:
        where = self.where
        if self.accept("="):
            return Capture(where, "=", False)
        byref = self.accept("&")
        if self.at_("this"):
            self.take()
            return Capture(where, "this", False)
        if self.accept("*"):
            self.expect("this")
            return Capture(where, "this", False)
        if byref and self.at_(",", "]"):
            return Capture(where, "&", True)
        name = self.identifier()
        if self.accept("="):
            # ``[&i = expr]``: a new name that *refers* to ``expr``, so a change through it
            # is a change to ``expr`` - a cell here, shared with the enclosing variable.
            return Capture(where, name, byref, self.initializer_value())
        return Capture(where, name, byref)

    def braced(self) -> InitList:
        """``{a, b, {c, d}}``: a braced list, as an initialiser or an argument."""
        where = self.expect("{").where
        self.angle, saved = 0, self.angle
        try:
            items = self.listed(self._item, "}")
            self.expect("}")
        finally:
            self.angle = saved
        return InitList(where, items)

    def _item(self) -> Expr:
        if self.at_("."):
            raise self.refuse("a designated initialiser, .name = value")
        return self._argument()  # ``{g(args)...}``: a pack is expanded here as in a call

    _PRIMARY_WORD: ClassVar[dict[str, Callable[[ExprParser], Expr]]] = {
        "true": _true,
        "false": _true,
        "nullptr": _null,
        "NULL": _null,
        "this": _this,
        "(": _parenthesised,
        "[": _lambda,
        "{": braced,
        "static_cast": _named_cast,
        "dynamic_cast": _named_cast,
        "reinterpret_cast": _named_cast,
        "const_cast": _named_cast,
    }

    # -- names ----------------------------------------------------------------

    def operator_name(self) -> str:
        """``operator+``, ``operator()``, ``operator[]``, ``operator double``: as written."""
        self.expect("operator")
        if self.at_("(") and self.peek(1).is_(")"):
            self.take()
            self.take()
            return "operator()"
        if self.at_("[") and self.peek(1).is_("]"):
            self.take()
            self.take()
            return "operator[]"
        if self.at_("new", "delete"):
            word = self.take().text
            if self.at_("[") and self.peek(1).is_("]"):
                self.take()
                self.take()
                return f"operator {word}[]"
            return f"operator {word}"
        token = self.peek()
        if token.kind == "op" and token.text != "::":
            self.take()
            return "operator" + token.text
        target = self.pointers(self.specifiers().ctype)
        stars = "*" * target.pointer
        return f"operator {target.name}{stars}"

    def name(self) -> Expr:
        """A name, qualified or not, with the template arguments it is followed by."""
        where = self.where
        rooted = self.accept("::")
        parts: list[str] = []
        targs: list[Any] | None = None
        each: list[list[Any] | None] = []
        while True:
            self.accept("template")
            special = self._special_part()
            if special is not None:
                parts.append(special)
                each.append(None)
                break
            parts.append(self.identifier())
            own = self._name_targs(parts) if self.at_("<") else None
            each.append(own)
            if own is not None:  # An empty <> still excludes non-template overloads.
                targs = own
            if not ((self.at_("::") and self.peek(1).kind == "id") or self._scoped_operator()):
                break
            self.take()
        aliased = self.member_alias(parts) if self.at_("(", "{") else None
        if aliased is not None:
            return self._made_by_alias(where, aliased)
        scoped, scope_args = self._type_scope(self.unaliased(parts))
        found = Name(where, self._standard(scoped), targs, rooted)
        found.scope_targs = self._scoped_arguments(each, found.parts, scope_args)
        return found

    def _made_by_alias(self, where: Where, ctype: CType) -> Expr:
        """``counter_t::value_type(key, 1)``: a value of the type the member alias stands for."""
        if ctype.scalar:
            return self._converted(where, ctype)
        return Name(where, ctype.name.split("::"), list(ctype.args) or None, False)

    @staticmethod
    def _scoped_arguments(
        each: list[list[Any] | None], parts: list[str], from_alias: list[Any] | None
    ) -> list[Any] | None:
        """The arguments of the class a member is reached through: ``Box<int>::count``'s, written
        on the class - or those of the alias it was written as, ``Arch::count``."""
        written = each[-2] if len(each) > 1 and len(parts) == len(each) else None
        return written if written is not None else from_alias

    def _type_scope(self, parts: list[str]) -> tuple[list[str], list[Any] | None]:
        """``generator::max`` after ``using generator = std::mt19937``: the class's member - and
        the template arguments its alias was an instance of, for ``Architecture::SetRandomSeed``
        after ``using Architecture = TCpu<Float_t>``."""
        alias = self.alias_of(parts[0]) if len(parts) > 1 else None
        if alias is None or alias.pointer or alias.enum is not None:
            return parts, None
        if list(alias.args) and alias.name.split("::")[-1] not in active().templates:
            # An instance of a template this kit cannot name - ROOT's SMatrix here - is left as
            # the alias was written, so the dialect refuses it by name rather than the member
            # being looked up on a class whose arguments were lost.
            return parts, None
        return [*alias.name.split("::"), *parts[1:]], list(alias.args) or None

    def _special_part(self) -> str | None:
        """``operator+`` or ``~Name`` where a name's next part stands, else ``None``."""
        if self.at_("operator"):
            return self.operator_name()
        return None

    def _standard(self, parts: list[str]) -> list[str]:
        """``vector`` as ``std::vector`` after ``using namespace std``, unless the macro's own."""
        if len(parts) != 1 or parts[0] not in STD_NAMES or self.is_variable(parts[0]):
            return parts
        if parts[0] in self.types or parts[0] in self.functions:
            return parts
        return ["std", parts[0]]

    #: The functions the macro defines, which a standard name may be hidden by.
    functions: set[str]

    def _scoped_operator(self) -> bool:
        return self.at_("::") and self.peek(1).is_("operator")

    def _name_targs(self, parts: list[str]) -> list[Any] | None:
        last = parts[-1]
        if is_template(last) or last in self.templates:
            return self.trial(self.template_args)
        if self.is_variable(last) and len(parts) == 1:
            return None
        return self.trial(self._call_targs)

    def _typed_or_number(self) -> Any:
        return self._number() if self.peek().kind == "num" else self.type_id(strict=True)

    def _call_targs(self) -> list[Any]:
        """Template arguments that must all be types, and be followed by ``(``, ``::`` or ``{``.

        Nothing declares this name a template, so ``a < b > (c)`` is the comparison chain C++
        reads unless every argument is a type.  A name closed by ``::`` is the one shape that
        cannot be a comparison, and there an argument may also be a value the program keeps
        unfixed - a function template's own parameter, as ``RByteSwap<N>::bswap`` writes it -
        for the member is reached through the class that parameter instantiates.
        """
        args = self.trial(lambda: self._angled(self._typed_or_number))
        if args is not None:
            if not self.at_("(", "::", "{", ",", ")"):
                raise NoParse
            return args
        args = self._angled(self.constant)
        if not self.at_("::"):
            raise NoParse
        return args

    def _angled(self, read: Callable[[], Any]) -> list[Any]:
        """``<read, read>``: one template argument list, read at the cursor's angle depth."""
        self.expect("<")
        self.angle += 1
        try:
            self.split_shift()
            args = self.listed(read, ">", ">>")
            self.split_shift()
            self.expect(">")
        finally:
            self.angle -= 1
        return args


def _casts(known: bool, ctype: CType, token: Token) -> bool:
    """Is ``(T)`` followed by ``token`` a cast - rather than a bracketed name in an expression?"""
    if not known and not _operand_after_unknown(ctype, token):
        return False
    if token.kind == "op" and token.text not in PREFIX and not token.is_("(", "{", "::"):
        return False
    return not (token.is_("*", "&", "+", "-") and not _pointerish(ctype))


def _operand_after_unknown(ctype: CType, token: Token) -> bool:
    """After ``(name)`` of no known type, only a pointer type or a plain operand makes a cast."""
    if token.kind == "id":
        return token.text not in KEYWORDS - {"this", "new"}
    return _pointerish(ctype) or token.kind == "num"


def _pointerish(ctype: CType) -> bool:
    return ctype.pointer > 0 or ctype.reference or ctype.name in BUILTIN_WORDS or ctype.arithmetic
