"""The syntax tree of a macro: what the parser builds and the emitter walks.

Every node knows where in the macro it was written (:class:`Where`), which is
what a refusal, and a runtime error mapped back through the source map, names.
Expressions carry a ``ctype`` slot the type pass fills in; statements carry
nothing but their parts.
"""

from __future__ import annotations

from dataclasses import dataclass as dataclass
from dataclasses import field as field
from typing import Any as Any

from .ctype import CType as CType
from .errors import Where as Where

__all__ = [
    "Node",
    "Expr",
    "Name",
    "Literal",
    "Unary",
    "Binary",
    "Assign",
    "Ternary",
    "Call",
    "Member",
    "Index",
    "Cast",
    "SizeOf",
    "TypeId",
    "New",
    "Delete",
    "Lambda",
    "Capture",
    "InitList",
    "Comma",
    "Fold",
    "Pack",
    "This",
    "Throw",
    "Stmt",
    "Block",
    "ExprStmt",
    "VarDecl",
    "DeclStmt",
    "If",
    "While",
    "DoWhile",
    "For",
    "RangeFor",
    "Switch",
    "Case",
    "Break",
    "Continue",
    "Return",
    "Try",
    "Handler",
    "Empty",
    "Label",
    "Goto",
    "Param",
    "Function",
    "ClassDecl",
    "Base",
    "EnumDecl",
    "Namespace",
    "Typedef",
    "UsingDecl",
    "Unit",
    "Decl",
]


@dataclass(eq=False)
class Node:
    where: Where


# -- expressions -------------------------------------------------------------


@dataclass(eq=False)
class Expr(Node):
    pass


@dataclass(eq=False)
class Name(Expr):
    """A name, qualified or not: ``x``, ``ns::pi``, ``std::vector<int>``."""

    parts: list[str]
    targs: list[Any] | None = None
    rooted: bool = False
    #: The template arguments written after the part before the last, ``<int>`` of
    #: ``Box<int>::count``: the class template's, where ``targs`` may be a member's.
    scope_targs: list[Any] | None = None

    @property
    def text(self) -> str:
        return "::".join(self.parts)

    @property
    def last(self) -> str:
        return self.parts[-1]


@dataclass(eq=False)
class Literal(Expr):
    """A number, string, character, ``true``/``false`` or ``nullptr``."""

    kind: str
    value: Any
    ctype: str


@dataclass(eq=False)
class Unary(Expr):
    op: str
    operand: Expr
    postfix: bool = False


@dataclass(eq=False)
class Binary(Expr):
    op: str
    left: Expr
    right: Expr
    #: Is this ``x += y`` read as ``x + y``? C++ works out the right of that first.
    compound: bool = False


@dataclass(eq=False)
class Assign(Expr):
    op: str
    target: Expr
    value: Expr


@dataclass(eq=False)
class Ternary(Expr):
    cond: Expr
    yes: Expr
    no: Expr


@dataclass(eq=False)
class Call(Expr):
    func: Expr
    args: list[Expr]


@dataclass(eq=False)
class Member(Expr):
    obj: Expr
    name: str
    arrow: bool
    targs: list[Any] | None = None


@dataclass(eq=False)
class Index(Expr):
    obj: Expr
    index: Expr


@dataclass(eq=False)
class Cast(Expr):
    """``(T)x``, ``static_cast<T>(x)`` and friends, and ``T(x)`` for a built-in ``T``."""

    ctype: CType
    operand: Expr
    kind: str


@dataclass(eq=False)
class SizeOf(Expr):
    ctype: CType | None
    operand: Expr | None
    #: ``alignof``, which asks for the alignment rather than the size.
    alignment: bool = False
    #: ``sizeof...(pack)``: count of arguments in a parameter pack.
    pack: bool = False


@dataclass(eq=False)
class TypeId(Expr):
    """``typeid(T)`` of a type, or ``typeid(e)`` of an expression: one of the two is set."""

    ctype: CType | None
    operand: Expr | None


@dataclass(eq=False)
class New(Expr):
    ctype: CType
    args: list[Expr] | None
    count: Expr | None = None
    braces: bool = False
    #: Where placement new builds the object: ``slot`` of ``new (slot) T(...)``.
    place: Expr | None = None


@dataclass(eq=False)
class Delete(Expr):
    operand: Expr
    array: bool


@dataclass(eq=False)
class Capture(Node):
    """One capture of a lambda: a name, or ``&``/``=`` for everything, by reference or not;
    ``[n = 0]`` a new name, given its value as the lambda is made."""

    name: str
    byref: bool
    init: Expr | None = None


@dataclass(eq=False)
class Lambda(Expr):
    captures: list[Capture]
    params: list[Param]
    body: Block
    returns: CType | None = None
    #: Whether it is ``mutable``: a by-value capture it changes stays changed for its next call.
    mutable: bool = False


@dataclass(eq=False)
class InitList(Expr):
    """``{a, b}``, or ``T{a, b}`` when a type is named before it."""

    items: list[Expr]
    ctype: CType | None = None


@dataclass(eq=False)
class Comma(Expr):
    items: list[Expr]


@dataclass(eq=False)
class Fold(Expr):
    """A fold over a parameter pack, ``(pattern, ...)`` and its kin: one operator written
    once, applied to each of the pack's arguments.

    ``op`` is that operator and ``pattern`` the expression it applies to, with the pack
    named in it. ``init`` is the value a binary fold starts - or ends - at, which is what
    tells a fold with no pack arguments at all what to be; ``right`` is which end the
    operator groups from, ``(pattern op ...)`` grouping to the right.
    """

    op: str
    pattern: Expr
    init: Expr | None = None
    right: bool = True


@dataclass(eq=False)
class Pack(Expr):
    """``pattern...`` where a value or a type stands, and not where an argument list does:
    ``std::integer_sequence<int, N...>`` of a template's own parameter pack."""

    item: Any


@dataclass(eq=False)
class This(Expr):
    pass


@dataclass(eq=False)
class Throw(Expr):
    operand: Expr | None


# -- statements --------------------------------------------------------------


@dataclass(eq=False)
class Stmt(Node):
    pass


@dataclass(eq=False)
class Block(Stmt):
    body: list[Stmt]


@dataclass(eq=False)
class ExprStmt(Stmt):
    expr: Expr


@dataclass(eq=False)
class VarDecl(Stmt):
    """One declared variable: ``int x = 1``, ``Point p(1, 2)``, ``double a[3] = {...}``.

    ``style`` says how it was initialised: ``=`` (copy), ``()`` (constructor
    arguments in ``args``), ``{}`` (braces, in ``args``) or ``None`` (default).
    """

    name: str
    ctype: CType
    init: Expr | None = None
    style: str | None = None
    args: list[Expr] = field(default_factory=list)
    static: bool = False
    #: The namespace path the variable is declared inside, empty for one at module scope:
    #: a name in ``ROOT::Internal::RDF::Testing`` is that namespace object's attribute.
    namespace: tuple[str, ...] = ()
    #: The names of a structured binding, ``auto [a, b] = ...``.
    binding: list[str] | None = None
    #: A data member's trailing ``//`` comment, which a library may keep as the member's title.
    comment: str = ""
    #: Storage words matter even when no runtime storage model is needed.
    storage: frozenset[str] = field(default_factory=frozenset)
    #: A data member declared private or protected, which makes its class no plain old data.
    hidden: bool = False
    #: The access label of a class member: ``public``, ``protected`` or ``private``.
    access: str = "public"
    #: A ``constexpr`` variable, which ROOT's reflection marks ``kIsConstexpr``.
    constexpr: bool = False
    #: The anonymous union whose storage this member shares, when it is one.
    union_group: int | None = None
    #: A member flattened out of an unnamed struct or union into its enclosing class.
    anonymous: bool = False


@dataclass(eq=False)
class DeclStmt(Stmt):
    decls: list[VarDecl]
    #: The parameters of the class template whose static members these define outside it.
    template: list[str] | None = None


@dataclass(eq=False)
class If(Stmt):
    cond: Expr | VarDecl
    then: Stmt
    orelse: Stmt | None = None
    init: Stmt | None = None
    #: ``if constexpr``: the branch its constant condition does not choose is never compiled.
    constexpr: bool = False


@dataclass(eq=False)
class While(Stmt):
    cond: Expr | VarDecl
    body: Stmt


@dataclass(eq=False)
class DoWhile(Stmt):
    body: Stmt
    cond: Expr


@dataclass(eq=False)
class For(Stmt):
    init: Stmt | None
    cond: Expr | None
    step: Expr | None
    body: Stmt


@dataclass(eq=False)
class RangeFor(Stmt):
    decl: VarDecl
    iterable: Expr
    body: Stmt


@dataclass(eq=False)
class Switch(Stmt):
    cond: Expr
    body: Block


@dataclass(eq=False)
class Case(Stmt):
    """A ``case value:`` label, or ``default:`` when ``value`` is ``None``."""

    value: Expr | None


@dataclass(eq=False)
class Break(Stmt):
    pass


@dataclass(eq=False)
class Continue(Stmt):
    pass


@dataclass(eq=False)
class Return(Stmt):
    value: Expr | None


@dataclass(eq=False)
class Handler(Node):
    decl: VarDecl | None
    body: Block


@dataclass(eq=False)
class Try(Stmt):
    body: Block
    handlers: list[Handler]


@dataclass(eq=False)
class Empty(Stmt):
    pass


@dataclass(eq=False)
class Label(Stmt):
    """``again:`` and the statement it labels, dropped unless a ``goto`` reaches it."""

    name: str
    body: Stmt


@dataclass(eq=False)
class Goto(Stmt):
    """``goto again;``, which is a ``continue`` when it jumps back to a label of the same
    loop's nesting and nothing this translator can write otherwise."""

    name: str
    #: Whether the label it names became the ``while True:`` this jump continues.
    lowered: bool = False


# -- declarations ------------------------------------------------------------


@dataclass(eq=False)
class Param(Node):
    name: str | None
    ctype: CType
    default: Expr | None = None
    pack: bool = False


@dataclass(eq=False)
class Function(Stmt):
    """A function, method, constructor, destructor or operator, declared or defined.

    ``scope`` is the class (or namespace) prefix of an out-of-class definition,
    ``Foo`` in ``void Foo::Bar()``; ``kind`` is ``function``, ``constructor``,
    ``destructor`` or ``operator``.
    """

    name: str
    returns: CType
    params: list[Param]
    body: Block | None
    scope: list[str] = field(default_factory=list)
    kind: str = "function"
    const: bool = False
    static: bool = False
    virtual: bool = False
    #: Defined where it is declared - in its class's body - and so inline, as C++ makes it.
    inlined: bool = False
    variadic: bool = False
    inits: list[tuple[str, list[Expr]]] = field(default_factory=list)
    template: list[str] | None = None
    #: The *template* parameters, ``C`` of ``template <template <class T> class C>``: it stands for
    #: a class template and not a type, so ``C<double>`` is that template with ``double`` given.
    class_templates: list[str] = field(default_factory=list)
    #: Whether each template parameter is a pack, ``class... Args`` of ``template <class... Args>``.
    template_packs: list[bool] = field(default_factory=list)
    #: ``= 0``, ``= default``, ``= delete``: declared, and never to be given a body.
    special: str | None = None
    #: The template's value parameters, ``N`` of ``template <unsigned N>``, as parameters.
    values: list[Param] = field(default_factory=list)
    #: Constant evaluation cannot use optional named return-value elision.
    constant_evaluation: bool = False
    #: The default of each template parameter, ``None`` where it has none.
    defaults: list[Any] = field(default_factory=list)
    #: The template arguments of an explicit specialisation, ``f<int>`` of ``template <>``.
    specialises: list[Any] | None = None
    #: The template arguments of the class a member is defined outside of: ``<int>`` of
    #: ``Box<int>::Box()``.
    scope_args: list[Any] = field(default_factory=list)
    #: The left operand of a same-class hidden friend comparison.
    friend_receiver: Param | None = None
    #: A member declared private or protected: how ``.Class`` reaches it.
    hidden: bool = False
    #: The access label of a class member: ``public``, ``protected`` or ``private``.
    access: str = "public"
    #: The namespaces the function is declared inside, as a class's are.
    namespace: tuple[str, ...] = ()


@dataclass(eq=False)
class Base(Node):
    ctype: CType
    access: str


@dataclass(eq=False)
class ClassDecl(Stmt):
    name: str
    kind: str
    bases: list[Base]
    members: list[Stmt]
    template: list[str] | None = None
    #: The *template* parameters, ``C`` of ``template <template <class T> class C>``.
    class_templates: list[str] = field(default_factory=list)
    #: Whether each template parameter is a pack, ``class... Args`` of ``template <class... Args>``.
    template_packs: list[bool] = field(default_factory=list)
    #: Variables declared after the closing brace, ``struct P {...} p;``.
    declarators: list[VarDecl] = field(default_factory=list)
    #: The default of each template parameter, ``None`` where it has none.
    defaults: list[Any] = field(default_factory=list)
    #: The template's value parameters, ``N`` of ``template <int N>``, as parameters.
    values: list[Param] = field(default_factory=list)
    #: The arguments a specialisation is for: ``<T*>`` of ``template <class T> struct
    #: Box<T*>``, ``<int>`` of ``template <> struct Box<int>``.
    specialises: list[Any] | None = None
    #: What ``alignas(...)`` gives the class: a type, or a number of bytes.
    aligned: Any = None
    #: The namespaces the class is declared inside, ``("edm",)`` of ``namespace edm { class A
    #: {...}; }``: what qualifies its name in a file, where C++'s scope rules give the class
    #: the name a dictionary resolves the bare one to.
    namespace: tuple[str, ...] = ()
    #: The access label of the class as a member of another class.
    access: str = "public"
    #: An unnamed struct or union member: its fields belong to the enclosing class.
    anonymous: bool = False


@dataclass(eq=False)
class EnumDecl(Stmt):
    name: str | None
    items: list[tuple[str, Expr | None]]
    scoped: bool = False
    declarators: list[VarDecl] = field(default_factory=list)
    #: The integer type written after ``:``, ``enum class E : char``, whose size the enum has.
    underlying: CType | None = None
    #: The access label of the enumeration as a class member.
    access: str = "public"


@dataclass(eq=False)
class Namespace(Stmt):
    name: str | None
    body: list[Stmt]
    #: ``inline namespace``: its names are also the enclosing namespace's.
    inline: bool = False


@dataclass(eq=False)
class Typedef(Stmt):
    name: str
    ctype: CType


@dataclass(eq=False)
class UsingDecl(Stmt):
    """A ``using``-declaration, ``using Base::member;``, by its qualified name."""

    parts: list[str]
    #: The access label of the using-declaration as a class member.
    access: str = "public"


Decl = Stmt


@dataclass(eq=False)
class Unit(Node):
    """A whole macro: its declarations, and its brace-only body if it is an unnamed macro."""

    decls: list[Stmt]
    unnamed: Block | None = None
    #: ``using namespace A::B;`` and ``using A::B::C;``: each qualified name, and whether it
    #: names a namespace (else one name of it), in the order written.
    usings: list[tuple[tuple[str, ...], bool]] = field(default_factory=list)
