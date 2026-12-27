"""Reading the types of declarations: specifiers, declarators and template arguments.

``static const unsigned int n``, ``Point *p[3]``, ``std::vector<std::pair<int,
double>> &v``, ``double (*f)(double)``: a type is specifiers (the base type and
its qualifiers, in any order C++ allows), then a declarator (``*``, ``&``, the
name, ``[N]``), and this module reads both into a :class:`CType`.
"""

from __future__ import annotations

from dataclasses import dataclass as dataclass
from dataclasses import replace as replace
from typing import Any as Any

from .ctype import BUILTIN_WORDS as BUILTIN_WORDS
from .ctype import CType as CType
from .ctype import builtin_name as builtin_name
from .ctype import canonical as canonical
from .cursor import KEYWORDS as KEYWORDS
from .cursor import STD_NAMES as STD_NAMES
from .cursor import Cursor as Cursor
from .cursor import NoParse as NoParse
from .dialect import active as active
from .nodes import Literal as Literal
from .nodes import Pack as Pack
from .substitute import aliased as aliased

__all__ = ["TypeParser", "Specifiers", "defaulted"]

#: Words that qualify a declaration without being its type.
QUALIFIERS = frozenset(
    """const volatile static extern inline constexpr consteval constinit mutable virtual
    explicit friend register thread_local typename __extension__ struct class union enum
    __inline __restrict restrict _Complex""".split()
)

#: The words among those that say something the translation keeps. ``volatile`` is kept
#: though nothing here has another thread: a type spelled with it is the type ``typeid``
#: names and a field's type name is normalised from, where C++ writes it and the whole
#: spelling - ``InnerCV<const volatile int>`` - is what ROOT's normaliser is asked about.
KEPT = frozenset({"const", "constexpr", "consteval", "static", "thread_local",
                  "virtual", "friend", "explicit", "extern", "inline", "volatile"})

#: The standard's containers, and how many of each one's template arguments say what it
#: holds: the rest are arguments C++ supplies defaults for itself - an allocator, the
#: comparator and allocator of a map or a set - which the runtime's stand-ins take no
#: account of, as no program this translator runs changes them from the defaults.
DEFAULTED = {
    **dict.fromkeys(
        """vector list deque forward_list set multiset unordered_set unordered_multiset""".split(),
        1,
    ),
    **dict.fromkeys("""map multimap unordered_map unordered_multimap""".split(), 2),
}

#: The namespaces a defaulted container may be spelled in: the standard's own, and the
#: implementation's inline ones, which every class the library has also lives in.
DEFAULTED_NAMESPACES = frozenset({"std", "std::__1", "std::__cxx11"})


#: The standard default helper templates a container's trailing arguments may spell out.
DEFAULTED_HELPERS = frozenset({"allocator", "less", "hash", "equal_to"})


def _is_standard_default(arg: Any) -> bool:
    """Is ``arg`` a standard default container helper (allocator, less, hash, equal_to)
    rather than a template parameter such as ``ALLOCATOR`` or a custom helper type?"""
    if not isinstance(arg, CType):
        return False
    head, _, last = arg.name.rpartition("::")
    return last in DEFAULTED_HELPERS and head in DEFAULTED_NAMESPACES


def defaulted(name: str, args: list[Any]) -> list[Any]:
    """``args`` without the trailing ones C++ would have given ``name`` by default, so that
    ``std::vector<int, std::allocator<int>>`` is read as the ``std::vector<int>`` it is - a
    program copied from a compiler error's spelling of the type names the defaults itself,
    and the translation ignores them as C++ ignores its own.  A bare template parameter
    (``std::vector<T, ALLOCATOR>``) or custom helper type is kept so template deduction sees it."""
    head, _, last = name.rpartition("::")
    kept = DEFAULTED.get(last) if head in DEFAULTED_NAMESPACES else None
    if kept is None or len(args) <= kept:
        return args
    return args[:kept] if all(_is_standard_default(arg) for arg in args[kept:]) else args


@dataclass
class Specifiers:
    """What came before a declarator: the base type, and the qualifiers written with it."""

    ctype: CType
    words: set[str]

    @property
    def static(self) -> bool:
        return "static" in self.words


def _typedef(spelled: str, name: str) -> str:
    """The typedef a type was written as - ``Double32_t`` for ``double`` - or nothing."""
    return spelled if spelled != name else ""


def _qualified_id(words: list[Any]) -> str:
    """The name ``words`` spell when they are one - ``m`` or ``Event::id``, names joined by
    ``::`` - and nothing when they are some other expression."""
    names, joins = words[::2], words[1::2]
    if not words or len(words) % 2 == 0 or any(word.kind != "id" for word in names):
        return ""
    return "::".join(word.text for word in names) if all(j.is_("::") for j in joins) else ""


def _member_chain(named: str, cursor: TypeParser) -> str:
    """``decltype(h)::Value_t``: ``h::Value_t``, the member of what ``decltype`` names.

    A member spelled with its own template arguments, ``::template rebind<T>::other``, is
    kept by the names alone: what those arguments make of it is the type it already is.
    """
    while named and cursor.at_("::") and cursor.peek(1).kind == "id":
        cursor.take()
        cursor.accept("template")
        named = f"{named}::{cursor.identifier()}"
        if cursor.at_("<"):
            cursor.skip_brackets()
    return named


class TypeParser(Cursor):
    """The part of the parser that reads types."""

    def expression(self) -> Any:
        """A full expression, which :class:`~.parse_expr.ExprParser` provides."""
        raise NotImplementedError

    #: The aliases in scope, innermost last - a function's own ``using`` ends with its block.
    alias_scopes: list[dict[str, CType]]
    #: The alias templates, ``template <class T> using V = std::vector<T>``: each one's
    #: parameters, their defaults, and the type it names.
    alias_templates: dict[str, tuple[list[str], list[Any], CType]]

    # -- specifiers -----------------------------------------------------------

    def specifiers(self, strict: bool = False) -> Specifiers:
        """The specifiers at the cursor; ``strict`` wants a name known to be a type."""
        words: set[str] = set()
        builtin: list[str] = []
        base: list[CType] = []
        while self._specifier(words, builtin, base, strict):
            pass
        return Specifiers(self._base(base[0] if base else None, builtin, words), words & KEPT)

    def _specifier(
        self, words: set[str], builtin: list[str], base: list[CType], strict: bool
    ) -> bool:
        """Read one specifier into what has been read so far; ``False`` once there are no more."""
        token = self.peek()
        if token.kind != "id" and not token.is_("::"):
            return False
        if token.text in QUALIFIERS:
            self._qualifier(words, token.text)
            return True
        return not base and self._base_word(token.text, builtin, base, strict)

    def _base_word(self, text: str, builtin: list[str], base: list[CType], strict: bool) -> bool:
        """A word of the base type: a built-in's, ``decltype``, or a named type."""
        if text in BUILTIN_WORDS:
            builtin.append(self.take().text)
            return True
        if builtin or text in KEYWORDS - {"decltype"}:
            return False
        base.append(self._decltype() if text == "decltype" else self.named_type(strict))
        return True

    def _qualifier(self, words: set[str], text: str) -> None:
        self.take()
        words.add(text)
        if text == "enum":
            self.accept("class", "struct")

    def _base(self, base: CType | None, builtin: list[str], words: set[str]) -> CType:
        if base is None and not builtin:
            raise NoParse
        if base is None:
            base = CType(builtin_name(builtin))
        if "const" in words or "constexpr" in words:
            base = replace(base, const=True)
        if "volatile" in words:
            base = replace(base, volatile=True)
        return base

    def _decltype(self) -> CType:
        """``decltype(...)``: a type to be worked out - of the variable named, ``decltype(m)``,
        or of a class's data member named through its class, ``decltype(Event::id)``, which
        is kept by name; or of an expression, ``decltype(DeltaPhi(0.f, 0.0))``, kept as the
        expression so its result type is worked out where the call is known.

        A member named through the type it works out, ``decltype(h)::Value_t``, is kept by
        the one name it spells, since what it is is a member of a type nothing here knows
        yet - and a ``typename`` before it says so and nothing more.
        """
        self.take()
        self.expect("(")
        start = self.at
        depth, words = 1, []
        while depth:
            depth += self.at_("(") - self.at_(")")
            words.append(self.take())
        named = _member_chain(_qualified_id(words[:-1]), self)
        if named:
            return CType("decltype", [named])
        self.at = start
        operand = self.expression()
        self.expect(")")
        return CType("decltype", [operand])

    def named_type(self, strict: bool) -> CType:
        """A type by name, ``Point`` or ``std::map<int, std::string>``, typedefs looked through."""
        parts, args = self.qualified_type()
        if (strict and not self.is_type(parts)) or (len(parts) == 1 and self.is_variable(parts[0])):
            raise NoParse
        alias = self._alias(parts, args)
        if alias is not None:
            return alias
        spelled = self._standard_type(parts)
        # A name the macro itself declared as a type - a template parameter, ``template
        # <typename Size_t>`` - is that type, and not a typedef of the library that happens
        # to be spelled the same: C++ gives the declaration in scope the last word.
        declared = len(parts) == 1 and spelled in self.types
        name = spelled if declared else canonical(spelled)
        if name in active().pointer_typedefs:
            return CType("void", pointer=1)
        found = CType(
            name,
            defaulted(name, args),
            callable=name == "std::function",
            written=_typedef(spelled, name),
        )
        found.scope_args = self.scope_args if len(parts) > 1 else []
        return found

    def _alias(self, parts: list[str], args: list[Any]) -> CType | None:
        """The type a ``typedef``, ``using`` or alias template ``parts<args>`` names, if any."""
        template = self.alias_templates.get(parts[-1])
        if template is not None:
            return aliased(template, args)
        alias = self.alias_of("::".join(parts)) or self.alias_of(parts[-1])
        alias = alias or self.member_alias(parts)
        return replace(alias) if alias is not None and not args else None

    def _standard_type(self, parts: list[str]) -> str:
        """``vector`` means ``std::vector`` when it is the standard's, not the macro's own."""
        text = "::".join(parts)
        if len(parts) == 1 and parts[0] in STD_NAMES and parts[0] not in self.types:
            return "std::" + text
        return text

    def qualified_type(self) -> tuple[list[str], list[Any]]:
        """``a::b<...>::c<...>``: the parts of a type's name, and the last template arguments."""
        parts: list[str] = []
        args: list[Any] = []
        self.accept("::")
        self.scope_args = []
        while True:
            token = self.peek()
            if token.kind != "id" or token.text in KEYWORDS - {"template"}:
                raise NoParse
            self.accept("template")
            parts.append(self.take().text)
            self.scope_args, args = args, self.template_args() if self.at_("<") else []
            if not (self.at_("::") and self.peek(1).kind == "id"):
                return self.unaliased(parts), args
            self.take()

    #: The template arguments of the part before the last of the type just read.
    scope_args: list[Any]

    # -- template arguments ---------------------------------------------------

    def template_args(self) -> list[Any]:
        """``<int, 3, std::string>``: each a :class:`CType` or an expression node."""
        self.expect("<")
        self.angle += 1
        try:
            self.split_shift()
            args = self.listed(self._template_arg, ">")
            self.split_shift()
            self.expect(">")
        finally:
            self.angle -= 1
        return args

    def _template_arg(self) -> Any:
        """One template argument: a type, or a value - and a name the program declared an
        integral constant *is* the number it stands for: ``SMatrix<double, N, N>`` with
        ``constexpr int N = 5`` as much as an enumerator, which C++ folds here.

        ``integer_sequence<int, N...>`` writes a template's own parameter pack as an
        argument, which is kept marked: a call's arguments fill it with the tail they
        give the pack, and a fold over it applies the operator to each in turn.
        """
        if self.peek().kind == "id" and self.peek(1).is_(",", ">", ">>"):
            known = self.integer_constants.get(self.peek().text)
            if known is not None:
                return Literal(self.take().where, "int", known, "int")
        found = self.trial(self._typed_arg)
        return self._expanded(found if found is not None else self.constant())

    def _expanded(self, argument: Any) -> Any:
        """``argument``, marked as a pack's expansion where a ``...`` follows it."""
        where = self.where
        if not self.accept("..."):
            return argument
        return Pack(where, argument)

    def _typed_arg(self) -> CType:
        ctype = self.type_id()
        self.split_shift()
        if not self.at_(",", ">", "..."):
            raise NoParse
        self.accept("...")
        if ctype.name == "std::function":
            inner = ",".join(
                a.written or a.name for a in ctype.args if isinstance(a, CType)
            )
            if inner:
                ctype = replace(ctype, name="function", args=[], written=f"std::function<{inner}>")
            else:
                ctype = replace(ctype, name="function", args=[])
        return ctype

    def constant(self) -> Any:
        """An expression where a template argument or an array size stands."""
        raise NotImplementedError

    # -- declarators ------------------------------------------------------------

    def type_id(self, strict: bool = False) -> CType:
        """A type with no name declared: ``const Point*``, ``double(double)``, ``int[3]``."""
        base = self.specifiers(strict).ctype
        ctype = self.pointers(base)
        if self.at_("(") and self.peek(1).is_("*", "&"):
            _, sig = self._function_pointer(abstract=True, ret=ctype)
            return CType("function", callable=True, written=sig)
        if self.at_("("):
            sig = self._function_signature(ctype)
            return CType("function", callable=True, written=sig)
        return self.dimensions(ctype)

    def _param_tokens(self) -> str:
        """Consume a parenthesised parameter token list and format it as compact C++."""
        start = self.at
        self.skip_brackets()
        inner = self.tokens[start + 1 : self.at - 1]
        parts: list[str] = []
        for token in inner:
            text = token.text
            if parts and _needs_space(parts[-1], text):
                parts.append(" ")
            parts.append(text)
        return "".join(parts)

    def _function_signature(self, ret: CType) -> str:
        """Format a function type ``R(A, B)`` from its return type and parenthesised tokens."""
        return f"{_return_spelling(ret)}({self._param_tokens()})"

    def pointers(self, base: CType) -> CType:
        """The ``*``, ``&`` and ``&&`` after a base type, and the ``const`` between them."""
        ctype = base
        while True:
            if self.accept("*"):
                ctype = replace(ctype, pointer=ctype.pointer + 1)
                qualifiers = {"const", "volatile", "__restrict", "restrict"}
                while self.at_(*qualifiers):
                    if self.take().text == "const":
                        ctype = replace(ctype, const_pointer=True)
            elif self.at_("&", "&&"):
                # An rvalue reference binds to a temporary: it is a reference for spelling and
                # for choosing overloads, but never a name the caller's variable is written
                # through, so ``by_reference`` must not see it as one.
                rvalue = self.take().text == "&&"
                ctype = replace(ctype, reference=True, rvalue=ctype.rvalue or rvalue)
            else:
                return ctype

    def dimensions(self, ctype: CType) -> CType:
        """The ``[N][M]`` after a declarator's name - never the ``[[`` of an attribute, which
        C++ tells from a subscript by the second bracket and which
        :meth:`~.parse_stmt.StmtParser.attributes` passes over."""
        dims: list[Any] = []
        while self.at_("[") and not self.peek(1).is_("["):
            self.take()
            dim = None if self.at_("]") else self.constant()
            literal = getattr(dim, "kind", None) == "int"
            dims.append(dim.value if literal else dim)  # type: ignore[union-attr]
            self.expect("]")
        return replace(ctype, dims=dims) if dims else ctype

    def declarator(self, base: CType) -> tuple[str, CType]:
        """A declarator that must name something: its name, and the full type it gives it."""
        ctype = self.pointers(base)
        if self.at_("(") and self.peek(1).is_("&") and self.peek(3).is_(")"):
            if self.is_variable(self.peek(2).text):  # ``f(&a);`` of an ``a`` declared: a call
                raise NoParse
            # ``T (&name)[N]``: a reference to an array, which is the array itself here.
            self.take()
            self.take()
            name = self.identifier()
            self.expect(")")
            ctype = replace(self.dimensions(ctype), reference=True)
            self.attributes()
            return name, ctype
        if self.at_("("):
            fp = self.trial(lambda: self._function_pointer(abstract=False, ret=ctype))
            if fp is not None:
                return fp[0], CType("function", callable=True, written=fp[1])
        name = self.identifier()
        ctype = self.dimensions(ctype)
        # ``int x [[maybe_unused]]``: an attribute after the declarator, which says nothing
        # a translation does - and which a declaration's owner need not know of.
        self.attributes()
        return name, ctype

    def _function_pointer(self, abstract: bool, ret: CType | None = None) -> tuple[str, str]:
        """``(*name)(params)``, ``(Class::*name[N])(params) const``, or ``(name)(params)``."""
        self.expect("(")
        name = ""
        while not self.at_(")"):
            if self.at_("["):
                self.skip_brackets()
                continue
            token = self.take()
            if token.kind == "id":
                if token.text in ("const", "volatile", "__restrict", "restrict"):
                    continue
                if not self.at_("::"):
                    if name:
                        raise NoParse
                    name = token.text
            elif not token.is_("*", "&", "::"):
                raise NoParse
        self.expect(")")
        if not abstract and (not name or not self.at_("(", "[")):
            raise NoParse
        self.dimensions(CType("function"))
        params = ""
        if self.at_("("):
            params = self._param_tokens()
            while self.accept("const", "volatile", "noexcept", "override", "final"):
                if self.at_("("):
                    self.skip_brackets()
        sig = f"{_return_spelling(ret)}(*)({params})" if ret is not None else ""
        return name, sig

    def skip_brackets(self) -> None:
        """Pass over a bracketed group, whatever is inside it."""
        opening = self.take().text
        closing = {"(": ")", "[": "]", "{": "}", "<": ">"}[opening]
        depth = 1
        while depth:
            token = self.take()
            depth += token.is_(opening) - token.is_(closing)


def _return_spelling(ret: CType) -> str:
    """Compact C++ spelling of a function/function-pointer return type."""
    prefix = "const " if ret.const else ""
    return f"{prefix}{ret.written or ret.name}{'*' * ret.pointer}{'&' * int(ret.reference)}"


def _needs_space(left: str, right: str) -> bool:
    """Whether adjacent C++ tokens in a function signature need a separating space."""
    return (left[-1].isalnum() or left[-1] == "_") and (right[0].isalnum() or right[0] == "_")
