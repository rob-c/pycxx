"""Reading a macro's declarations: functions, classes, enums, namespaces, templates.

This is the top of the parser. A macro is a sequence of declarations - the
function named after the file among them - or a single brace-only block, an
unnamed macro. Before reading anything the parser runs once over the tokens
noting what names are declared as types and templates, since whether
``Foo * p;`` declares ``p`` depends on it.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from typing import Any as Any
from typing import ClassVar as ClassVar

from .apart import apart as apart
from .apart import as_written as as_written
from .ctype import CType as CType
from .cursor import NoParse as NoParse
from .errors import Where as Where
from .nodes import (
    Base as Base,
)
from .nodes import (
    Block as Block,
)
from .nodes import (
    Call as Call,
)
from .nodes import (
    ClassDecl as ClassDecl,
)
from .nodes import (
    DeclStmt as DeclStmt,
)
from .nodes import (
    Empty as Empty,
)
from .nodes import (
    EnumDecl as EnumDecl,
)
from .nodes import (
    Expr as Expr,
)
from .nodes import (
    ExprStmt as ExprStmt,
)
from .nodes import (
    Function as Function,
)
from .nodes import (
    Literal as Literal,
)
from .nodes import (
    Member as Member,
)
from .nodes import (
    Namespace as Namespace,
)
from .nodes import (
    Param as Param,
)
from .nodes import (
    Stmt as Stmt,
)
from .nodes import (
    Try as Try,
)
from .nodes import (
    Typedef as Typedef,
)
from .nodes import (
    Unit as Unit,
)
from .nodes import (
    UsingDecl as UsingDecl,
)
from .nodes import (
    VarDecl as VarDecl,
)
from .parse_stmt import StmtParser as StmtParser
from .parse_types import Specifiers as Specifiers
from .tokens import Token as Token

__all__ = ["Parser", "parse"]

#: What may follow a function's parameter list, and never a constructor call's arguments.
AFTER_PARAMETERS = frozenset(
    "{ ; const override final noexcept = : -> throw try volatile & && mutable".split()
)

#: Words before a constructor's name that say nothing about what it builds.
CONSTRUCTOR_WORDS = frozenset({"explicit", "inline", "virtual", "constexpr"})

#: The access labels in a class body.
ACCESS = frozenset({"public", "private", "protected", "signals", "slots"})


def _enumerator_values(items: list[tuple[str, Expr | None]]) -> dict[str, int]:
    """Each enumerator's number, where this kit can work it out.

    A literal is that number; one written without a value is the one before plus one, the first
    zero; and an expression the parser does not fold leaves itself - and the ones after it -
    without a number rather than guessing one.
    """
    found: dict[str, int] = {}
    value: int | None = -1
    for name, written in items:
        if isinstance(written, Literal) and written.kind == "int":
            value = int(written.value)
        elif written is not None:
            value = None
        elif value is not None:
            value += 1
        if value is not None:
            found[name] = value
    return found


def _reached(member: Stmt, hidden: bool, access: str = "public") -> None:
    """How the member just read is reached: ``public`` unless the access label above it hid it.

    A data member keeps its own (``VarDecl.hidden``, which lays its class out); a function's
    is kept here, for the signature ``.Class`` prints.
    """
    if isinstance(member, Function):
        member.hidden = hidden
        member.access = access
    elif isinstance(member, DeclStmt):
        for var in member.decls:
            var.hidden = hidden
            var.access = access
    elif isinstance(member, (VarDecl, ClassDecl, EnumDecl, UsingDecl)):
        member.access = access


class Parser(StmtParser):
    """A macro's tokens read into a :class:`Unit`."""

    def __init__(self, tokens: list[Token]) -> None:
        super().__init__(tokens)
        self.alias_templates = {}
        self.functions = set()
        self.usings = []
        #: The classes being read, innermost last: their names are their constructors'.
        self.classes: list[str] = []
        #: Data and static member names declared in each class body, for out-of-line methods.
        self.class_members: dict[str, set[str]] = {}
        self._prescan()

    def _prescan(self) -> None:
        tokens = self.tokens
        depth = 0
        for index, token in enumerate(tokens[:-1]):
            depth += token.is_("{") - token.is_("}")
            name = _declared_type(tokens, index)
            if name is not None:
                self.types.add(name)
                if token.is_("enum"):
                    self.alias_scopes[0][name] = CType("int", enum=name)
            elif token.kind == "id" and tokens[index + 1].is_("(") and depth == 0:
                self.functions.add(token.text)
        self._prescan_templates(tokens)

    def _prescan_templates(self, tokens: list[Token]) -> None:
        for index, token in enumerate(tokens[:-2]):
            if token.is_("template") and tokens[index + 1].is_("<"):
                name = _templated(tokens, index + 2)
                if name is not None:
                    self.templates.add(name)

    # -- the whole macro ------------------------------------------------------

    def unit(self) -> Unit:
        where = self.where
        decls: list[Stmt] = []
        unnamed: Block | None = None
        while self.peek().kind != "eof":
            if self.at_("{"):
                unnamed = self._unnamed(unnamed)
                continue
            decls.append(self.top())
        return Unit(where, decls, unnamed, list(self.usings))

    def _unnamed(self, before: Block | None) -> Block:
        block = self.block()
        if before is None:
            return block
        before.body.extend(block.body)
        return before

    def top(self) -> Stmt:
        """One declaration at namespace scope."""
        self.attributes()
        token = self.peek()
        handler = self._TOP.get(token.text) if token.kind in ("id", "op") else None
        if handler is not None:
            return handler(self)
        statement = self.trial(self._top_statement) if token.kind == "id" else None
        return statement or self.function_or_variable()

    def _top_statement(self) -> Stmt:
        """``Service::instance().configure(...);`` outside any function.

        An interpreter runs a statement at namespace scope as it reads it; a method
        called on something is the one kind no declaration reads like.
        """
        expr = self.expression()
        self.expect(";")
        if not (isinstance(expr, Call) and isinstance(expr.func, Member)):
            raise NoParse
        return ExprStmt(expr.where, expr)

    def _namespace(self) -> Stmt:
        where = self.take().where
        parts = []
        while self.peek().kind == "id":
            parts.append(self.take().text)
            self.accept("::")
        name = "::".join(parts) or None
        if self.accept("="):
            return self.namespace_alias(where, name or "")
        self.expect("{")
        body: list[Stmt] = []
        while not self.accept("}"):
            body.append(self.top())
        return Namespace(where, name, body)

    def _extern(self) -> Stmt:
        where = self.where
        if self.peek(1).is_("template"):  # an instantiation made elsewhere: nothing to do here
            self.skip_to(";")
            return Empty(where)
        if self.peek(1).kind != "str":
            return self.function_or_variable()
        self.take()
        self.take()
        if not self.accept("{"):
            return self.top()
        body: list[Stmt] = []
        while not self.accept("}"):
            body.append(self.top())
        return Namespace(where, None, body)

    def _type_at_top(self) -> Stmt:
        if not self._defines_type():
            return self.function_or_variable()
        if self.at_("enum"):
            return self.enum_declaration()
        return self.class_declaration()

    def _template(self) -> Stmt:
        where = self.take().where
        if not self.at_("<"):
            self.skip_to(";")
            return Empty(where)
        self.template_values = []
        self.template_class_params = []
        names = self.template_parameters()
        values, defaults = self.template_values, self.template_defaults
        class_templates = self.template_class_params
        packs = self.template_packs
        if self.at_("using"):
            return self._alias_template(where, names)
        if self.at_("class", "struct", "union") and self._defines_type():
            decl = self.class_declaration()
            decl.template, decl.values, decl.defaults = names, values, defaults
            decl.class_templates = class_templates
            decl.template_packs = packs
            return decl
        if self._declared_only() or self.at_("friend"):
            self.skip_to(";")
            return Empty(where)
        return self._body_with_values(
            where, (names, values, defaults, class_templates, packs), values
        )

    def _body_with_values(
        self,
        where: Where,
        template: tuple[list[str], list[Param], list[Any], list[str], list[bool]],
        values: list[Param],
    ) -> Stmt:
        """A function template's declaration read with each **value** parameter a value in it.

        ``template <unsigned Rows>`` then ``SMatrix<double, Rows>``: C++ makes ``Rows`` a value
        inside its own body, which is what tells a template argument naming it from a type.
        """
        self.push()
        try:
            for parameter in values:
                # an unnamed value parameter is named as the parser names any other
                self.declare(parameter.name or "_")
            return self._template_rest(where, template, self.function_or_variable())
        finally:
            self.pop()

    def _declared_only(self) -> bool:
        """``template <class T> class Box;`` or ``template <> class Box<int>;``: a class
        template, or a specialisation, declared and not defined here."""
        if not self.at_("class", "struct", "union"):
            return False
        ahead = self._past_angles(2) if self.peek(2).is_("<") else 2
        return self.peek(ahead).is_(";")

    def _template_rest(
        self,
        where: Where,
        template: tuple[list[str], list[Param], list[Any], list[str], list[bool]],
        stmt: Stmt,
    ) -> Stmt:
        """A function template, or a class template's static member defined outside it."""
        names = template[0]
        if isinstance(stmt, DeclStmt) and all("::" in var.name for var in stmt.decls):
            stmt.template = names
            return stmt
        if not isinstance(stmt, Function):
            raise self.refuse("a variable template", where)
        (
            stmt.template,
            stmt.values,
            stmt.defaults,
            stmt.class_templates,
            stmt.template_packs,
        ) = template
        if not names:
            stmt.specialises = self.declared_args
        return stmt

    def _alias_template(self, where: Where, names: list[str]) -> Stmt:
        """``template <typename T> using Vec = std::vector<T>;``: ``Vec<int>`` is read, from
        here on, as the type it names with the arguments put in."""
        self.take()
        name = self.identifier()
        self.expect("=")
        ctype = self.type_id()
        self.expect(";")
        self.alias_templates[name] = (names, list(self.template_defaults), ctype)
        self.types.add(name)
        self.templates.add(name)
        return Empty(where)

    def template_parameters(self) -> list[str]:
        """``<typename T, int N = 3>``: the names a template declares, each now a type or value."""
        self.expect("<")
        self.angle += 1
        self.template_defaults = []
        self.template_class_params = []
        self.template_packs = []
        try:
            names = self.listed(self._template_parameter, ">")
            self.split_shift()
            self.expect(">")
        finally:
            self.angle -= 1
        return names

    def _template_parameter(self) -> str:
        if self.at_("template"):
            return self._class_template_parameter()
        typename = self.accept("typename", "class")
        pack = self.accept("...")
        if typename:
            name = self.identifier() if self.peek().kind == "id" else "_"
            self.types.add(name)
            self.template_packs.append(pack)
            self.template_defaults.append(
                None if pack else (self.type_id() if self.accept("=") else None)
            )
            return name
        where = self.where
        ctype = self.pointers(self.specifiers().ctype)
        if self.accept("..."):
            pack = True
        if self.at_("=", ",", ">"):
            # ``std::enable_if_t<...> = 0``: unnamed, choosing overloads, and nothing to pass.
            self.template_packs.append(pack)
            self.template_defaults.append(self.constant() if self.accept("=") else None)
            return "_"
        name, ctype = self.declarator(ctype)
        default = None if pack else (self.constant() if self.accept("=") else None)
        self.template_values.append(Param(where, name, ctype, default, pack=pack))
        self.template_packs.append(pack)
        self.template_defaults.append(default)
        return name

    def _class_template_parameter(self) -> str:
        """``template <class T> class C`` of ``template <template <class T> class C>``: the name
        ``C``, which stands for a class template and not a class.

        Its own parameters are read to find where it ends and are named nowhere else: what a
        library's template does with them is its dialect's, as ``std::vector``'s is, so the
        name stands for the template it is given rather than for a type here.
        """
        self.take()
        self.expect("<")
        self.angle += 1
        try:
            depth = 1
            while depth:  # a list that does not end is the macro's end, refused there
                token = self.take()
                depth += token.is_("<") - token.is_(">") - 2 * token.is_(">>")
        finally:
            self.angle -= 1
        if not self.accept("typename", "class"):
            raise self.refuse("a template template parameter that names a value")
        pack = self.accept("...")
        name = self.identifier() if self.peek().kind == "id" else "_"
        self.types.add(name)
        self.template_class_params.append(name)
        self.template_packs.append(pack)
        self.template_defaults.append(self.type_id() if self.accept("=") else None)
        return name

    #: The value parameters of the template being read, ``N`` of ``template <int N>``.
    template_values: list[Param]
    #: The *template* parameters of the template being read, ``C`` of
    #: ``template <template <class T> class C>``.
    template_class_params: list[str]
    #: The default of each parameter of the template being read, or ``None`` where it has none.
    template_defaults: list[Any]

    _TOP: ClassVar[dict[str, Callable[[Parser], Stmt]]] = {
        ";": StmtParser._empty,
        "namespace": _namespace,
        "inline": lambda self: self._inline_namespace(),
        "using": lambda self: self._top_using(),
        "typedef": StmtParser._typedef,
        "static_assert": StmtParser._static_assert,
        "template": _template,
        "extern": _extern,
        "class": _type_at_top,
        "struct": _type_at_top,
        "union": _type_at_top,
        "enum": _type_at_top,
    }

    def _inline_namespace(self) -> Stmt:
        if self.peek(1).is_("namespace"):
            self.take()
            found = self._namespace()
            if isinstance(found, Namespace):
                found.inline = True
            return found
        return self.function_or_variable()

    def _top_using(self) -> Stmt:
        """A namespace-scope ``using``-declaration, kept for reflection of a namespace."""
        return StmtParser._using(self, member=False, keep=True)

    # -- functions and variables ----------------------------------------------

    def function_or_variable(self) -> Stmt:
        """A function (declared or defined) or variables, at namespace or class scope."""
        where = self.where
        conversion = self._conversion_head()
        if conversion is not None:
            spec = Specifiers(CType("auto"), set())
            return self.function_rest(where, spec, CType("auto"), [], conversion, "operator")
        constructor = self._constructor(where)
        if constructor is not None:
            return constructor
        spec = self.specifiers()
        if self.accept(";"):
            return Empty(where)
        ctype = self.pointers(spec.ctype)
        if self.at_("("):
            fp = self.trial(lambda: self.declarator(ctype))
            if fp is not None:
                return self._variables(where, spec, *fp)
        scope, name = self.declared_name()
        if self.at_("(") and self._is_function():
            kind = "operator" if name.startswith("operator") else "function"
            return self.function_rest(where, spec, ctype, scope, name, kind)
        qualified = "::".join([*scope, name])
        return self._variables(where, spec, qualified, self.dimensions(ctype))

    def _constructor(self, where: Where) -> Stmt | None:
        """A constructor or destructor, if one is at the cursor - ``virtual`` kept, as
        ``virtual ~B()`` makes ``B`` polymorphic, which ``typeid`` needs to know."""
        start = self.at
        head = self._constructor_head()
        if head is None:
            return None
        scope, name, kind = head
        void = CType("void")
        words = {token.text for token in self.tokens[start : self.at]} & {"virtual"}
        return self.function_rest(where, Specifiers(void, words), void, scope, name, kind)

    def _variables(self, where: Where, spec: Specifiers, name: str, ctype: CType) -> Stmt:
        # ``int x [[maybe_unused]] = 3;``: an attribute written after the declarator says
        # nothing a translation does, wherever on the declaration it comes.
        self.attributes()
        first = VarDecl(where, name, ctype, static=spec.static,
                        storage=frozenset(spec.words & {"static", "thread_local", "extern"}),
                        constexpr=bool(spec.words & {"constexpr", "consteval"}))
        self.initializer(first)
        self._note_constant(first, spec)
        if self.at_(":"):
            raise self.refuse(f"the bit-field {name}, a member narrower than its type")
        self.declare(name)
        decls = [first]
        if self.accept(","):
            decls.extend(self.declarators(spec))
        self.expect(";")
        return DeclStmt(where, decls)

    def _conversion_head(self) -> str | None:
        """``operator double()`` in a class: a conversion, which names no return type first."""
        start = self.at
        while self.accept(*CONSTRUCTOR_WORDS):
            pass
        if self.classes and self.at_("operator"):
            return self.operator_name()
        self.at = start
        return None

    def _constructor_head(self) -> tuple[list[str], str, str] | None:
        start = self.at
        while self.accept(*CONSTRUCTOR_WORDS):
            pass
        found = self._in_class_head() if self.classes else self._out_of_class_head()
        if found is None:
            self.at = start
        return found

    def _in_class_head(self) -> tuple[list[str], str, str] | None:
        own = self.classes[-1]
        if self.at_(own) and self.peek(1).is_("("):
            return [], self.take().text, "constructor"
        if self.at_("~") and self.peek(1).is_(own) and self.peek(2).is_("("):
            self.take()
            return [], "~" + self.take().text, "destructor"
        return None

    def _out_of_class_head(self) -> tuple[list[str], str, str] | None:
        parts, ahead = self._scope_ahead()
        if not parts:
            return None
        last = self.peek(ahead)
        destructor = last.is_("~")
        if destructor:
            ahead += 1
            last = self.peek(ahead)
        # The owner of Box<T>::Box may have been renamed to distinguish namespaces.
        owner = parts[-1]
        if as_written(last.text) != as_written(owner) or not self.peek(ahead + 1).is_("("):
            return None
        self.owner_args = self._args_at(self._scoped_at)
        self.at += ahead + 1
        kind = "destructor" if destructor else "constructor"
        return parts, ("~" if destructor else "") + owner, kind

    def _args_at(self, at: int | None) -> list[Any]:
        """The template arguments written from the ``<`` at token ``at``, if one is there."""
        if at is None:
            return []
        start, self.at = self.at, at
        try:
            return self.trial(self.template_args) or []
        finally:
            self.at = start

    def _scope_ahead(self) -> tuple[list[str], int]:
        """``A::B::`` at the cursor: its parts, and how many tokens they take."""
        ahead = 0
        parts: list[str] = []
        self._scoped_at = None
        while self.peek(ahead).kind == "id":
            after = ahead + 1
            angle = self.peek(after).is_("<") and self.peek(ahead).text in self.templates
            if angle:
                after = self._past_angles(after)  # ``Box<T>::Box()``
            if not self.peek(after).is_("::"):
                break
            self._scoped_at = self.at + ahead + 1 if angle else None
            parts.append(self.peek(ahead).text)
            ahead = after + 1
        return parts, ahead

    #: Where the template arguments of the last scope :meth:`_scope_ahead` read begin.
    _scoped_at: int | None = None

    def declared_name(self) -> tuple[list[str], str]:
        """The name a declaration declares - ``f``, ``Foo::bar``, ``operator+`` - and its scope."""
        self.accept("::")
        self.declared_args = None
        parts: list[str] = []
        while True:
            if self.at_("operator"):
                self.owner_args, self.declared_args = [], None
                name = self.operator_name()
                self._named_template_arguments(name)
                return parts, name
            parts.append(self.identifier())
            self.owner_args, self.declared_args = self.declared_args or [], None
            self._named_template_arguments(parts[-1])
            if not (self.at_("::") and self.peek(1).kind == "id"):
                return parts[:-1], parts[-1]
            self.take()

    def _named_template_arguments(self, name: str) -> None:
        """``<int>`` or ``<>`` after a declared ``name``: `template <> void f<int>(int)`, and
        the ``operator + <>`` a class writes to name the namespace-scope operator for it.

        An empty ``<>`` specialises a template this parse may not have seen - a ``friend``
        naming one for its own arguments - so it is read whatever the name is.
        """
        if not self.at_("<"):
            return
        if self.peek(1).is_(">"):
            # ``operator + <>``: the namespace-scope template's own arguments, which a
            # ``friend`` may not know - so the tokens are passed over and nothing claimed.
            self.skip_brackets()
            return
        if name.startswith("operator") or name in self.templates:
            self.declared_args = self.trial(self.template_args)
            if self.declared_args is None:
                self.skip_brackets()


    #: The template arguments written after the last name :meth:`declared_name` read with any:
    #: ``<int>`` of ``template <> void f<int>(int)``.
    declared_args: list[Any] | None = None

    def _is_function(self) -> bool:
        return self.lookahead(self._parameters_then)

    def _parameters_then(self) -> bool:
        self.push()
        try:
            params, _ = self.parameters()
        finally:
            self.pop()
        if not self.at_(*AFTER_PARAMETERS):
            raise NoParse
        if self.at_(";") and not all(self._named_or_typed(p) for p in params):
            raise NoParse
        return True

    def _named_or_typed(self, param: Param) -> bool:
        """A prototype's parameter: named, or of a type known to be one (``UInt_t``, ``FILE *``)."""
        named = param.ctype.name.split("::")
        return (
            bool(param.name)
            or param.ctype.arithmetic
            or param.ctype.callable
            or self.is_type(named)
        )

    def function_rest(
        self,
        where: Where,
        spec: Specifiers,
        returns: CType,
        scope: list[str],
        name: str,
        kind: str,
    ) -> Stmt:
        """A function from its parameter list on: qualifiers, initialisers and its body."""
        self.functions.add(name)
        self.push()
        try:
            if scope:
                for member_name in self.class_members.get(scope[-1], ()):
                    self.declare(member_name)
            params, variadic = self.parameters()
            func = Function(where, name, returns, params, None, scope, kind)
            func.scope_args, self.owner_args = (self.owner_args if scope else []), []
            func.static, func.variadic = spec.static, variadic
            func.virtual = "virtual" in spec.words
            func.constant_evaluation = bool(spec.words & {"constexpr", "consteval"})
            func.inlined = bool(spec.words & {"inline"})
            self._qualifiers(func)
            if self.accept("="):
                func.special = self.take().text
                self.expect(";")
                return func
            if self.accept("try"):
                if self.accept(":"):
                    func.inits = self._initialisers()
                body = self.block()
                handlers = []
                while self.at_("catch"):
                    handlers.append(self._handler())
                func.body = Block(where, [Try(where, body, handlers)])
                func.inlined = func.inlined or not scope
            else:
                if self.accept(":"):
                    func.inits = self._initialisers()
                if not self.accept(";"):
                    func.body = self.block()
                    func.inlined = func.inlined or not scope
        finally:
            self.pop()
        return func

    def _qualifiers(self, func: Function) -> None:
        while True:
            if self.accept("const"):
                func.const = True
            elif self.accept("noexcept", "throw"):
                if self.at_("("):
                    self.skip_brackets()
            elif self.accept("->"):
                func.returns = self.type_id()
            elif not self.accept("override", "final", "volatile", "&", "&&", "mutable"):
                return

    def _initialisers(self) -> list[tuple[str, list[Expr]]]:
        inits: list[tuple[str, list[Expr]]] = []
        while True:
            parts, _ = self.qualified_type()
            args = self.braced().items if self.at_("{") else self.arguments()
            inits.append(("::".join(parts), args))
            if not self.accept(","):
                return inits

    # -- classes and enums ------------------------------------------------------

    def class_declaration(self, name: str | None = None, typedef: bool = False) -> ClassDecl:
        """``class Foo : public Base { ... };``, with any variables declared after it.

        ``name`` names a class the macro leaves unnamed, as ``typedef struct {...} T``
        does; with ``typedef`` the names after the body are the typedef's, not variables.
        """
        where = self.where
        kind = self.take().text
        self.attributes()
        aligned = self._alignas()
        unnamed = name is None and self.at_("{")
        name = self._unnamed_name() if unnamed else name or self._class_name()
        self.types.add(name)
        specialises = self.template_args() if self.at_("<") else None
        self.accept("final")
        bases = self._bases("private" if kind == "class" else "public") if self.accept(":") else []
        decl = ClassDecl(where, name, kind, bases, self._members(name, kind == "class"))
        decl.specialises, decl.aligned = specialises, aligned
        if typedef:
            self._class_aliases(name)
        elif not self.at_(";"):
            while self.accept("const", "volatile"):
                pass
            decl.declarators = self.declarators(Specifiers(CType(name), set()))
        # An unnamed struct or union member has no name to declare a type by, and its
        # fields are the enclosing class's storage rather than a class of their own.  At
        # file or block scope the same declaration has no enclosing class to belong to.
        if unnamed and not typedef and not decl.declarators:
            if not self.classes:
                raise self.refuse(f"an unnamed {kind}, which has no name to make a Python class of")
            decl.anonymous = True
        self.expect(";")
        return decl

    def _unnamed_name(self) -> str:
        """A name for an unnamed class that declares variables, ``struct { int a; } s;``."""
        self.unnamed += 1
        return f"anonymous__{self.unnamed}"


    #: How many unnamed classes with variables have been given names.
    unnamed = 0

    def _alignas(self) -> object:
        """``alignas(16)`` or ``alignas(T)`` after ``struct``: the alignment the class is given."""
        if not self.accept("alignas"):
            return None
        self.expect("(")
        found = self.trial(lambda: self.type_id(strict=True)) or self.constant()
        self.expect(")")
        return found

    def _class_name(self) -> str:
        """The name a class declaration gives: ``Box``, and ``std::hash`` for a specialisation
        of the standard's - the outer scopes of any other dropped, as namespaces are."""
        parts = [self.take().text]
        while self.at_("::") and self.peek(1).kind == "id":
            self.take()
            parts.append(self.take().text)
        if parts[0] == "std" and len(parts) == 2:
            return "::".join(parts)
        return parts[-1]

    def _class_aliases(self, name: str) -> None:
        """``} T, *PT;`` of a ``typedef struct``: each a name for the class, or a pointer to it."""
        while True:
            where = self.where
            ctype = self.pointers(CType(name))
            self.alias(Typedef(where, self.identifier(), ctype))
            if not self.accept(","):
                return

    def _bases(self, default: str) -> list[Base]:
        bases: list[Base] = []
        while True:
            where = self.where
            access = default
            while self.at_("public", "private", "protected", "virtual"):
                word = self.take().text
                if word != "virtual":
                    access = word
            bases.append(Base(where, self.named_type(False), access))
            if not self.accept(","):
                return bases

    def _members(self, name: str, hidden: bool) -> list[Stmt]:
        """A class body's members; ``hidden`` says they start private, as a ``class``'s do."""
        self.expect("{")
        self.classes.append(name)
        self.push()
        members: list[Stmt] = []
        outer, self.hidden = self.hidden, hidden
        outer_access, self.access = self.access, "private" if hidden else "public"
        try:
            while not self.accept("}"):
                member = self.member()
                if member is not None:
                    _reached(member, self.hidden, self.access)
                    members.append(member)
        finally:
            self.class_members[name] = set(self.variables[-1])
            self.pop()
            self.classes.pop()
            self.hidden = outer
            self.access = outer_access
        return members

    #: Whether the class body being read is in a private or protected part.
    hidden = False
    #: The access label of the part of the class body being read.
    access = "public"

    def member(self) -> Stmt | None:
        """One member of a class body, or ``None`` for an access label or a stray ``;``."""
        self.attributes()
        if self.at_(*ACCESS):
            word = self.take().text
            self.hidden = word != "public"
            self.access = word if word in ("public", "private", "protected") else "public"
            self.accept("slots")
            self.expect(":")
            return None
        if self.accept(";"):
            return None
        if self.at_("friend"):
            return self._friend()
        if self.at_("using"):
            return self._using(member=True)
        handler = self._MEMBER.get(self.peek().text)
        if handler is not None:
            return handler(self)
        found = self.function_or_variable()
        if isinstance(found, DeclStmt):  # the comment after its ';' is each member's title
            for decl in found.decls:
                decl.comment = self.tokens[self.at - 1].note
                decl.hidden = self.hidden
        return found

    def _friend(self) -> Function | None:
        """Expose inline comparisons to Python containers as rich comparisons."""
        start = self.at
        self.take()
        while self.at_("inline", "constexpr"):
            self.take()
        if self.at_("bool") and self.peek(1).text == "operator" and self.peek(2).text in (
            "==", "!=", "<", ">", "<=", ">=",
        ):
            try:
                func = self.function_or_variable()
            except NoParse:
                self.at = start
            else:
                if isinstance(func, Function) and self._same_class_comparison(func):
                    func.friend_receiver = func.params.pop(0)
                    func.const = True
                    return func
                return None
        self._skip_friend()
        return None

    def _same_class_comparison(self, func: Function) -> bool:
        return func.body is not None and len(func.params) == 2 and all(
            p.ctype.name == self.classes[-1] and not p.ctype.pointer for p in func.params
        )

    def _skip_friend(self) -> None:
        while not self.accept(";"):
            if self.at_("{"):
                self.skip_brackets()
                return
            if self.at_("("):
                self.skip_brackets()
            else:
                self.take()

    _MEMBER: ClassVar[dict[str, Callable[[Parser], Stmt]]] = {
        "typedef": StmtParser._typedef,
        "template": _template,
        "class": _type_at_top,
        "struct": _type_at_top,
        "union": _type_at_top,
        "enum": _type_at_top,
        "static_assert": StmtParser._static_assert,
    }

    def _enumerators(self) -> list[tuple[str, Expr | None]]:
        """``{ kA, kB = 5 }``: each enumerator, and its value if one is written.

        Each is also registered as the number it stands for, so a template argument naming it folds
        to that number: one written as a literal is that number, one without is the one before plus
        one, and an expression this kit does not work out leaves itself and the ones after it
        unnamed.
        """
        self.expect("{")
        items = self.listed(self._enumerator, "}")
        self.expect("}")
        self.integer_constants.update(_enumerator_values(items))
        return items

    def _enumerator(self) -> tuple[str, Expr | None]:
        item = self.identifier()
        value = self.ternary() if self.accept("=") else None
        self.declare(item)
        return item, value

    def enum_declaration(
        self, fallback_name: str | None = None, typedef: bool = False
    ) -> EnumDecl:
        """``enum Color { kA, kB = 5 };`` or ``typedef enum { ... } T;``."""
        where = self.take().where
        scoped = self.accept("class", "struct")
        name = self.take().text if self.peek().kind == "id" else fallback_name
        underlying = self.type_id() if self.accept(":") else None
        if name is not None:
            self.types.add(name)
            self.alias_scopes[0][name] = CType("int", enum=name)
        if self.accept(";"):
            return EnumDecl(where, name, [], scoped, underlying=underlying)
        if scoped:
            self.push()
        try:
            decl = EnumDecl(where, name, self._enumerators(), scoped, underlying=underlying)
        finally:
            if scoped:
                self.pop()
        if typedef:
            self._enum_aliases(name or "int")
        elif not self.at_(";"):
            decl.declarators = self.declarators(Specifiers(CType("int"), set()))
        self.expect(";")
        return decl

    def _enum_aliases(self, enum_name: str) -> None:
        """Read trailing typedef names after ``typedef enum {...} T, *PT;``."""
        base = CType("int", enum=enum_name)
        while not self.at_(";"):
            alias, ctype = self.declarator(base)
            self.types.add(alias)
            self.alias_scopes[0][alias] = ctype
            if not self.accept(","):
                break


def _declared_type(tokens: list[Token], index: int) -> str | None:
    """The type ``class X``, ``enum class X``, ``typename X`` or ``using X =`` declares here."""
    token, after = tokens[index], tokens[index + 1]
    if after.is_("alignas"):
        return _aligned_name(tokens, index) if token.is_("class", "struct", "union") else None
    if token.is_("class", "struct", "union", "enum", "typename") and after.kind == "id":
        return (tokens[index + 2] if after.is_("class", "struct") else after).text
    if token.is_("using") and after.kind == "id" and tokens[index + 2].is_("="):
        return after.text
    return None


def _aligned_name(tokens: list[Token], index: int) -> str | None:
    """The class ``struct alignas(8) X`` declares: the name after the bracket."""
    close = next((i for i in range(index + 2, len(tokens) - 1) if tokens[i].is_(")")), None)
    after = tokens[close + 1] if close is not None else tokens[-1]
    return after.text if after.kind == "id" else None


def _templated(tokens: list[Token], ahead: int) -> str | None:
    """The name a ``template <...>`` from ``ahead`` declares: the one before ``(`` or ``{``."""
    depth = 1
    last = len(tokens) - 1
    while depth and ahead < last:
        depth += tokens[ahead].is_("<") - tokens[ahead].is_(">")
        ahead += 1
    while ahead < last and not tokens[ahead + 1].is_("(", "{", ":", ";"):
        ahead += 1
    return tokens[ahead].text if tokens[ahead].kind == "id" else None


def parse(tokens: list[Token]) -> Unit:
    """A preprocessed macro's tokens as a syntax tree, with what two of its namespaces both
    declare told apart."""
    unit = _read(tokens)
    told = apart(unit, tokens)
    return unit if told is tokens else _read(told)


def _read(tokens: list[Token]) -> Unit:
    parser = Parser(tokens)
    try:
        return parser.unit()
    except NoParse:
        # Every guess the parser makes is taken back where it is made; one that
        # escapes is C++ none of the guesses fits.
        raise parser.refuse("C++ this translator cannot read") from None
