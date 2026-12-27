"""The whole macro at a glance, before a line of Python is written.

Python needs to know some things about a name before its first use that C++
lets a macro say later: which functions are overloaded, which methods are
defined outside their class, and - most of all - which variables have their
address taken. A variable handed to ``f(&x)``, or to a library method the
dialect says writes through a reference, must be a :class:`~xrdroot.pycxx.runtime.Cell`
from its declaration on, so that every use of it reads the cell. This pass
finds them all.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator as Iterator
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any as Any

from .ctype import CType as CType
from .dialect import active as active
from .errors import Refusal as Refusal
from .instantiate import Templates as Templates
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
    ClassDecl as ClassDecl,
)
from .nodes import (
    DeclStmt as DeclStmt,
)
from .nodes import (
    EnumDecl as EnumDecl,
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
    Namespace as Namespace,
)
from .nodes import (
    New as New,
)
from .nodes import (
    Node as Node,
)
from .nodes import (
    Param as Param,
)
from .nodes import (
    Stmt as Stmt,
)
from .nodes import (
    Typedef as Typedef,
)
from .nodes import (
    Unary as Unary,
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

if TYPE_CHECKING:
    from .movement import Movement

__all__ = [
    "Program", "ClassInfo", "children", "walk", "by_reference", "parameters_key", "sized"
]

def children(node: Any) -> Iterator[Node]:
    """The nodes directly inside ``node``, in the order they were written."""
    for item in dataclasses.fields(node):
        yield from _nodes(getattr(node, item.name))


def _nodes(value: Any) -> Iterator[Node]:
    if isinstance(value, Node):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nodes(item)


def walk(node: Node) -> Iterator[Node]:
    """``node`` and every node inside it, depth first."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(list(children(current))))


@dataclass(eq=False)
class ClassInfo:
    """One class of the macro's: its members, split the ways the translation needs them."""

    decl: ClassDecl
    fields: dict[str, VarDecl] = field(default_factory=dict)
    statics: dict[str, VarDecl] = field(default_factory=dict)
    methods: dict[str, list[Function]] = field(default_factory=dict)
    #: Every function the class declares, one an overload - which a const function of the same
    #: parameters is - of another: what a reflection dictionary lists, and what the translation
    #: of a method's name alone cannot tell apart.
    overloads: dict[tuple[Any, ...], Function] = field(default_factory=dict)
    constants: dict[str, str] = field(default_factory=dict)
    #: The classes declared inside it, which are classes of the program like any other.
    types: list[ClassDecl] = field(default_factory=list)
    #: The class template this class is an instance of, if it is one.
    origin: str | None = None
    #: The ``using``-declarations written directly in the class body, in order.
    uses: list[UsingDecl] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.decl.name

    def add_method(self, func: Function) -> None:
        self._overload(func)
        found = self.methods.setdefault(func.name, [])
        for index, other in enumerate(found):
            if other.const == func.const and _same_signature(other, func):
                if func.body is not None:
                    found[index] = _merged(other, func)
                return
        found.append(func)

    def _overload(self, func: Function) -> None:
        """Note ``func`` as one of the class's overloads, or - the same one declared and then
        defined outside the class - add what its definition says to what was declared."""
        key = _overload_key(func)
        known = self.overloads.get(key)
        if known is None:
            self.overloads[key] = func
            return
        known.inlined = known.inlined or func.inlined
        known.static = known.static or func.static
        known.virtual = known.virtual or func.virtual


def _overload_key(func: Function) -> tuple[Any, ...]:
    """What tells one overload of a name from another: its parameters, its constness, its kind."""
    return (func.name, tuple(_same_type_key(param.ctype) for param in func.params),
            func.const, func.kind)  # fmt: skip


def parameters_key(func: Function) -> str:
    """A function's parameters' types, which no other of its name in its scope can have."""
    return str(tuple(_same_type_key(param.ctype) for param in func.params))


def _same_type_key(ctype: CType) -> tuple[Any, ...]:
    """A type's identity for a prototype and its definition: its name, its indirections,
    and the template arguments it is written with - ``unordered_set<T>`` and
    ``unordered_set<double>`` are two overloads, not one prototype and one definition
    of the other."""
    return (
        ctype.name,
        ctype.pointer,
        ctype.reference,
        ctype.const and bool(ctype.pointer or ctype.reference),
        tuple(
            _same_type_key(arg) if isinstance(arg, CType) else str(arg)
            for arg in ctype.args
        ),
    )


def _same_signature(one: Function, other: Function) -> bool:
    if len(one.params) != len(other.params):
        return False
    return all(_same_type(a.ctype, b.ctype) for a, b in zip(one.params, other.params, strict=False))


def _same_type(one: CType, other: CType) -> bool:
    return _same_type_key(one) == _same_type_key(other)


def _merged(declared: Function, defined: Function) -> Function:
    """A definition, with the defaults and qualifiers its declaration had and it may not."""
    for mine, theirs in zip(defined.params, declared.params, strict=False):
        if mine.default is None:
            mine.default = theirs.default
        if not mine.name:
            mine.name = theirs.name
    defined.static = defined.static or declared.static
    defined.virtual = defined.virtual or declared.virtual
    defined.inlined = defined.inlined or declared.inlined
    defined.constant_evaluation |= declared.constant_evaluation
    defined.access = declared.access
    defined.hidden = declared.hidden
    if not defined.template_packs:
        defined.template_packs = list(declared.template_packs)
    return defined


class Program:
    """A macro's classes, functions, globals and enumerators, and its variables held in cells."""

    def __init__(self, unit: Unit) -> None:
        self.unit = unit
        self.classes: dict[str, ClassInfo] = {}
        self.functions: dict[str, list[Function]] = {}
        self.globals: dict[str, VarDecl] = {}
        #: Every enumerator, and the enum (or class) it belongs to.
        self.constants: dict[str, str] = {}
        #: Each unscoped enumerator's enumeration, by its own name: a name a macro writes
        #: where a number is needed - an array's size, a template's value argument - stands
        #: for that enumeration's number, which the items in order give.
        self.enumerator_enum: dict[str, EnumDecl] = {}
        self.enums: dict[str, EnumDecl] = {}
        self.aliases: dict[str, CType] = {}
        #: The ``using X = T`` a *function's body* writes: a value position's question - what
        #: ``X(...)`` makes - and not a type position's, which the parser answered while reading
        #: the declaration. Kept apart so that a body's alias changes no inference about a name.
        self.local_aliases: dict[str, CType] = {}
        #: The same, per function (by ``id``): C++ ends an alias with the block it is written in,
        #: so two functions may give one name two types and each call of ``X(...)`` is its own.
        self.function_aliases: dict[int, dict[str, CType]] = {}
        #: The declarations at namespace scope, namespaces flattened, in the order written.
        self.order: list[Stmt] = []
        #: A class declared inside a namespace, by the name its members spell it with: the
        #: bare name to the qualified one a file carries, ``B`` to ``edm2::B``. C++'s scope
        #: rules resolve the name a member is declared with; a layout spelled without the
        #: qualification is what a file would wrongly name the class.
        self.qualified: dict[str, str] = {}
        #: The namespace each of those bare names is declared in, so that a use outside it
        #: can tell it is not the one C++'s scope rules would hand it: ``CMS::ClassAIns``
        #: and a global ``ClassAIns`` are two classes, and a member of a global class
        #: written ``ClassAIns m_d`` means the global one, never the namespace's.
        self.qualified_where: dict[str, tuple[str, ...]] = {}
        #: Every class by the scope it is declared in: ``(namespace, name)`` to its own
        #: ``ClassInfo``, so two classes that share a bare name - one inside a namespace,
        #: one at global scope - are each their own, with their own members.
        self.declared_classes: dict[tuple[tuple[str, ...], str], ClassInfo] = {}
        #: The classes declared inside a function, by the declaration's identity: C++ scopes a
        #: class to the block that declares it, so two functions may each declare a
        #: ``struct Point`` of their own - and ROOT's ``treeplayer_regressions`` declares four
        #: differently-shaped ``DatasetRAII`` - which one ``ClassInfo`` per name would merge.
        self.block_classes: dict[int, ClassInfo] = {}
        #: For each function (by ``id``), the names in it whose address is taken.
        self.cells: dict[int, set[str]] = {}
        #: The globals whose address is taken somewhere.
        self.global_cells: set[str] = set()
        #: The names handed to a library method that writes into a ``char`` array or reads it
        #: as it changes (:attr:`~.dialect.Dialect.buffer_methods`): buffers, not text.
        self.buffers: set[str] = set()
        #: The out-of-class definitions of static members, written in their class instead.
        self.class_statics: set[int] = set()
        #: The class templates, and the classes made of them for the arguments they are given.
        self.templates = Templates(self)
        self._flatten(unit.decls)
        self._attach()
        self._locals()
        self._instantiate()
        self._escapes()

    def _instantiate(self) -> None:
        """Every class template the program names with known arguments, instantiated."""
        for index, decl in enumerate(self.order):
            self.templates.current = index
            self.templates.resolve(decl, frozenset())
        self.templates.current = len(self.order)
        self.templates.resolve(self.unit.unnamed, frozenset())
        # From here on an instance is made as the translation is written, to go where it is.
        self.templates.current = len(self.order) + 1

    def _locals(self) -> None:
        """Classes and enums declared inside functions: known by name, as they are in C++."""
        found = [node for _, _, body in list(self.bodies()) for node in walk(body)]
        for node in found:
            if isinstance(node, ClassDecl):
                self._local_class(node)
            elif isinstance(node, EnumDecl) and node.name:
                self.enums[node.name] = node

    # -- collecting ---------------------------------------------------------

    def _flatten(self, decls: list[Stmt], where: tuple[str, ...] = ()) -> None:
        """``where`` is the namespace path the declarations in ``decls`` are written inside.

        C++ flattens the namespaces' bodies into one scope, and so does this - but a name
        declared in ``ROOT::Internal::RDF::Testing`` is that namespace's *attribute*, not a
        module-level one, so the path is kept on the variable and the emitter decides what
        to do with it.
        """
        for decl in decls:
            if isinstance(decl, Namespace):
                inner = (*where, *decl.name.split("::")) if decl.name else where
                self._flatten(decl.body, inner)
                continue
            if isinstance(decl, (ClassDecl, Function)):
                decl.namespace = where
            if isinstance(decl, ClassDecl) and decl.specialises is not None and not decl.template:
                decl = self.templates.explicit(decl)
            if isinstance(decl, ClassDecl) and _partial(decl):
                self.templates.partial(decl)
                continue
            self.templates.current = len(self.order)
            self.order.append(decl)
            self._collect(decl, where)

    def _local_alias(self, decl: Stmt) -> None:
        """``using cv_milli_t = std::chrono::duration<double, std::milli>;`` inside a function.

        C++ scopes an alias to the block it is written in, so two functions may give one name two
        types - ``contPair_t`` is a ``pair`` of the nested container's in ``commonUtils.h`` and a
        ``pair`` of the associative one's a few lines later. Each function's go in a table of its
        own, which :meth:`alias_in` asks by the function being written; a name this program's
        functions agree on is also kept in :attr:`local_aliases` for the calls emitted with no
        function in view.
        """
        aliases = [
            one for one in self._aliases_in(decl) if one.ctype.args or one.ctype.is_class
        ]
        if not aliases:
            return
        own = self.function_aliases.setdefault(id(decl), {})
        for one in aliases:
            known = own.get(one.name)
            if known is not None and known != one.ctype:
                raise Refusal(
                    f"the name {one.name} stands for two types in one function - "
                    f"{known.name} of {', '.join(arg.name for arg in known.args)} and "
                    f"{one.ctype.name} of {', '.join(arg.name for arg in one.ctype.args)} - "
                    "and one body has room for one of them. Rename one of them",
                    one.where,
                )
            own[one.name] = one.ctype
            self.local_aliases.setdefault(one.name, one.ctype)

    def alias_in(self, func: Function | None, name: str) -> CType | None:
        """What ``name`` stands for where ``func``'s body is written: its own alias, else any."""
        own = self.function_aliases.get(id(func)) if func is not None else None
        if own is not None and name in own:
            return own[name]
        return self.local_aliases.get(name)

    def _aliases_in(self, decl: Stmt) -> list[Typedef]:
        """Every ``typedef`` and ``using X =`` written inside the function ``decl`` defines."""
        body = getattr(decl, "body", None)
        if not isinstance(body, Block):
            return []
        found: list[Typedef] = []
        todo: list[Stmt] = list(body.body)
        while todo:
            one = todo.pop()
            if isinstance(one, Typedef):
                found.append(one)
                continue
            nested = getattr(one, "body", None)
            if isinstance(nested, Block):
                todo.extend(nested.body)
            elif isinstance(nested, list):
                todo.extend(item for item in nested if isinstance(item, Stmt))
        return found

    def _collect(self, decl: Stmt, where: tuple[str, ...] = ()) -> None:
        if isinstance(decl, (Function, DeclStmt)):
            self._local_alias(decl)
        if isinstance(decl, ClassDecl):
            self._class(decl)
        elif isinstance(decl, EnumDecl):
            self._enum(decl, None)
        elif isinstance(decl, DeclStmt):
            for var in decl.decls:
                if decl.template is not None:
                    self.templates.static(decl.template, var, decl.where)
                self._global(var, where)
        elif isinstance(decl, Typedef):
            self.aliases[decl.name] = decl.ctype

    def _global(self, var: VarDecl, where: tuple[str, ...] = ()) -> None:
        """A variable at namespace scope - or ``int Foo::n = 3;``, a static member's definition.

        An ``extern`` declaration gives way to the definition, before or after
        it, as C++'s one definition does: ``extern int a[];`` then ``int a[] =
        {1, 2}`` is the one array of two.
        """
        var.ctype = sized(var.ctype, var)
        var.namespace = where
        if "::" not in var.name:
            if not (_declared_only(var) and var.name in self.globals):
                self.globals[var.name] = var
            return
        parts = var.name.split("::")
        var.name = parts[-1]
        owner = self.classes.get(parts[-2])
        if owner is None:
            self.globals[var.name] = var
            return
        owner.statics[var.name] = var
        self.class_statics.add(id(var))

    def register(self, decl: ClassDecl) -> ClassInfo:
        """A class, made of a template here, known from now on as the program's own."""
        return self._class(decl)

    def _local_class(self, decl: ClassDecl) -> ClassInfo:
        """``struct Point { ... };`` inside a function: a class of that function's own.

        C++ scopes a class to the block that declares it, so two functions may each declare a
        ``Point`` of their own and each use inside its function means its own - where one
        ``ClassInfo`` per name would give the second declaration's members to the first. The
        bare name still answers the last of them, as :attr:`classes` does for a class declared
        twice at one scope.
        """
        info = self.block_classes.get(id(decl))
        if info is not None:
            return info
        info = ClassInfo(decl)
        self.block_classes[id(decl)] = info
        self.classes[decl.name] = info
        self.templates.current = len(self.order)
        for member in decl.members:
            self._member(info, member)
        return info

    def _class(self, decl: ClassDecl) -> ClassInfo:
        if decl.template is not None:
            self.templates.add_class(decl)
        info = self.declared_classes.setdefault((decl.namespace, decl.name), ClassInfo(decl))
        info.decl = decl
        # The name without its scope is how a use inside the namespace spells the class, and
        # the scope-blind lookups of the translator's own - a base, a method's owner - take
        # the last such class, the one the use a global name makes is the most likely to mean.
        self.classes[decl.name] = info
        if decl.namespace:
            # An instance is known by its mangled key and spelled by its use, both of
            # which a member may name it by; the class itself by its bare name alone.
            for name in (decl.name, self.templates.spellings.get(decl.name, "")):
                if name and "::" not in name:
                    self.qualified[name] = "::".join((*decl.namespace, name))
                    self.qualified_where[name] = decl.namespace
        for member in decl.members:
            self._member(info, member)
        for var in decl.declarators:
            self.globals[var.name] = var
        return info

    def info_of(self, decl: ClassDecl) -> ClassInfo:
        """This declaration's own ``ClassInfo``, whichever scopes its name is also spelled in."""
        local = self.block_classes.get(id(decl))
        if local is not None:
            return local
        return self.declared_classes[(decl.namespace, decl.name)]

    def qualified_as(self, name: str, where: tuple[str, ...]) -> str:
        """The file-facing name a use of ``name`` at namespace scope ``where`` means.

        C++ resolves an unqualified name in the scope it is written in: a name declared in a
        namespace belongs to a use inside that namespace, or one nested in it - never to a
        use outside.  The bare spelling is what a use outside it keeps, and what the global
        class of that name, when one is declared, is spelled by.
        """
        target = self.qualified_where.get(name)
        if target is None or where[: len(target)] != target:
            return name
        return self.qualified[name]

    def _member(self, info: ClassInfo, member: Stmt) -> None:
        if isinstance(member, Function):
            info.add_method(member)
        elif isinstance(member, DeclStmt):
            for var in member.decls:
                (info.statics if var.static else info.fields)[var.name] = var
        elif isinstance(member, EnumDecl):
            self._enum(member, info)
        elif isinstance(member, UsingDecl):
            info.uses.append(member)
        elif isinstance(member, ClassDecl) and member.anonymous:
            self._anonymous(info, member, member.access or "public")
        elif isinstance(member, ClassDecl) and _partial(member):
            self.templates.partial(member)
        elif isinstance(member, ClassDecl):
            if member.specialises is not None:
                member = self.templates.explicit(member)
            info.types.append(member)
            self._class(member)

    def _anonymous(self, info: ClassInfo, member: ClassDecl, access: str) -> None:
        """An unnamed struct or union member: its fields belong to ``info`` with ``access``."""
        group = member.where.line if member.kind == "union" else None
        for inner in member.members:
            self._anonymous_member(info, inner, access, group)

    def _anonymous_member(
        self, info: ClassInfo, member: Stmt, access: str, group: int | None
    ) -> None:
        if isinstance(member, DeclStmt):
            for var in member.decls:
                if access != "public":
                    var.access = access
                if group is not None:
                    var.union_group = group
                var.anonymous = True
                (info.statics if var.static else info.fields)[var.name] = var
        elif isinstance(member, EnumDecl):
            if access != "public":
                member.access = access
            self._enum(member, info)
        elif isinstance(member, UsingDecl):
            if access != "public":
                member.access = access
            info.uses.append(member)
        elif isinstance(member, ClassDecl) and member.anonymous:
            self._anonymous(info, member, access)
        elif isinstance(member, ClassDecl):
            info.types.append(member)
            self._class(member)

    def _enum(self, decl: EnumDecl, owner: ClassInfo | None) -> None:
        if decl.name:
            self.enums[decl.name] = decl
        if not decl.scoped:
            self._enumerators(decl, owner)
        for var in decl.declarators:
            self.globals[var.name] = var

    def _enumerators(self, decl: EnumDecl, owner: ClassInfo | None) -> None:
        """An unscoped enum's names, which belong to the scope around it: a class, or the macro."""
        home = owner.name if owner is not None else ""
        for item, _ in decl.items:
            if owner is not None:
                owner.constants[item] = owner.name
            self.constants.setdefault(item, home)
            if owner is None:  # a class's enumerator is named through the class
                self.enumerator_enum.setdefault(item, decl)

    def _attach(self) -> None:
        """Put each function where it belongs: a method in its class, the rest by name."""
        for decl in self.order:
            if not isinstance(decl, Function):
                continue
            if self.templates.instance_member(decl):
                continue
            owner = self.classes.get(decl.scope[-1]) if decl.scope else None
            self.templates.member(decl)
            if decl.specialises is not None and not decl.scope:
                self.templates.specialised(decl)
                # A specialisation is also an overload of its own name, with concrete
                # parameters: a call the translator could not type resolves at run, and
                # the runtime dispatcher can pick it - by its exact types - only where it
                # is among the candidates.  It files after the templates of its name, so
                # the first-fit order that begins with the most generic stays what it was.
                self._function(decl)
            elif owner is not None:
                owner.add_method(decl)
            elif decl.body is not None or decl.name not in self.functions:
                self._function(decl)

    def _function(self, func: Function) -> None:
        found = self.functions.setdefault(func.name, [])
        for index, other in enumerate(found):
            if _same_signature(other, func):
                found[index] = _merged(other, func) if func.body is not None else other
                return
        found.append(func)

    def methods_called(self, name: str) -> list[Function]:
        """Every method of this name a call could be of, whatever class the object is of."""
        return [func for func in self._methods(name) if func.body is not None]

    def declared(self, part: Any) -> set[str]:
        """The parameters and the variables that are a function's, or a lambda's, own."""
        return {param.name for param in part.params if param.name} | _declared(part)

    @cached_property
    def movement(self) -> Movement:
        """What each piece of the program may change when it runs."""
        from .movement import Movement

        return Movement(self)

    def overloads(self, name: str) -> list[Function]:
        """The definitions of free function ``name`` - prototypes dropped when one is defined."""
        found = self.functions.get(name, [])
        defined = [func for func in found if func.body is not None]
        return defined or found

    # -- escapes -------------------------------------------------------------

    def bodies(self) -> Iterator[tuple[Node, list[Param], Node]]:
        """Every function body, with its parameters: free functions, methods, the unnamed block."""
        for func in [*_all(self.functions), *self.methods()]:
            if func.body is not None:
                yield func, func.params, func.body
        if self.unit.unnamed is not None:
            yield self.unit, [], self.unit.unnamed

    def methods(self) -> list[Function]:
        """Every method of every class of the macro's."""
        return [func for info in self.all_classes() for func in _all(info.methods)]

    def all_classes(self) -> list[ClassInfo]:
        """Every class the program declares, each once: the classes of the names in scope and
        those declared in a function's block, which ``ClassInfo`` of their own have."""
        found: list[ClassInfo] = []
        seen: set[int] = set()
        for info in (*self.declared_classes.values(), *self.block_classes.values()):
            if id(info) not in seen:
                seen.add(id(info))
                found.append(info)
        return found

    def _escapes(self) -> None:
        for owner, params, body in self.bodies():
            names = set(self._escaping(body))
            local = {param.name for param in params} | _declared(body)
            self.cells[id(owner)] = names & local
            self.global_cells |= names - local
        for var in self.globals.values():  # ``int *p = &i;`` at namespace scope
            self.global_cells |= set(self._escaping(var))
        self._buffers()

    def _buffers(self) -> None:
        """The names handed to a method - or to one of the dialect's ``buffer_functions`` - that
        the dialect says writes into a buffer it is given, and those whose element has its
        address taken: a pointer kept from ``&buffer[i]`` writes through the array."""
        for _, _, body in self.bodies():
            self.buffers |= (
                self._method_buffers(body)
                | self._function_buffers(body)
                | self._addressed_buffers(body)
            )

    @staticmethod
    def _addressed_buffers(body: Node) -> set[str]:
        """The ``char`` arrays whose element has its address taken: ``iovec[0].fBuffer =
        &buffer[0]; f.ReadV(iovec, 2)``. A library reading through that pointer writes into
        the array, so it must be memory (:mod:`pycxx.std.buffers`), not immutable text."""
        return {
            node.operand.obj.last
            for node in walk(body)
            if isinstance(node, Unary)
            and node.op == "&"
            and isinstance(node.operand, Index)
            and isinstance(node.operand.obj, Name)
        }

    @staticmethod
    def _method_buffers(body: Node) -> set[str]:
        """The ``char`` arrays handed to a method that writes into one: ``t.Branch(s)``."""
        methods = active().buffer_methods
        return {arg.last for node in walk(body) if isinstance(node, Call)
                and isinstance(node.func, Member) and node.func.name in methods
                for arg in node.args if isinstance(arg, Name)}  # fmt: skip

    @staticmethod
    def _function_buffers(body: Node) -> set[str]:
        """Those handed to one of the dialect's free functions that does: ``memset(buf, 0, n)``."""
        functions = active().buffer_functions
        first = (node.args[0] if node.args else None for node in walk(body)
                 if isinstance(node, Call) and isinstance(node.func, Name)
                 and node.func.last in functions)  # fmt: skip
        return {given.last for given in first if isinstance(given, Name)}

    def analyse(self, func: Function) -> None:
        """A function made after the rest were looked over - an instance of a template - looked
        over the same way: which of its names are held in cells."""
        names = set(self._escaping(func.body)) if func.body is not None else set()
        local = {param.name for param in func.params} | _declared(func.body or func)
        self.cells[id(func)] = names & local

    def cell_names(self, owner: Node) -> set[str]:
        return self.cells.get(id(owner), set())

    def _escaping(self, body: Node) -> Iterator[str]:
        for node in walk(body):
            if isinstance(node, Unary) and node.op == "&" and isinstance(node.operand, Name):
                yield node.operand.last
            if isinstance(node, Lambda):
                yield from _referring(node)
            elif isinstance(node, Call):
                yield from _written([self._unwrapped(arg) for arg in node.args],
                                    self.reference_positions(node))
            elif isinstance(node, Binary):
                yield from _written([self._unwrapped(node.left), self._unwrapped(node.right)],
                                    self._operator_positions(node.op))
            elif isinstance(node, (New, VarDecl)) and node.args:
                positions = self.constructor_positions(node.ctype.name, len(node.args))
                yield from _written(node.args, positions)

    @staticmethod
    def _unwrapped(arg: Expr) -> Expr:
        """``std::ref(a)``: the reference named, which a bare ``a`` already is, so what
        reaches the callee by reference is the name C++'s reference wraps."""
        if (isinstance(arg, Call) and isinstance(arg.func, Name)
                and arg.func.parts == ["std", "ref"] and len(arg.args) == 1):
            return arg.args[0]
        return arg

    def _operator_positions(self, op: str) -> tuple[int, ...]:
        """The operands an operator the macro defines outside a class - any of them, as the
        types that choose one are not known yet - takes by reference: ``in >> x``."""
        found = {
            index
            for func in self.functions.get("operator" + op, [])
            for index, param in enumerate(func.params)
            if by_reference(param.ctype)
        }
        return tuple(sorted(found))

    def constructor_positions(self, name: str, count: int) -> tuple[int, ...]:
        """Which arguments of a constructor of the macro's class ``name`` it takes by reference."""
        info = self.classes.get(name)
        if info is None:
            return ()
        return self._user_positions(info.methods.get(name, []), count)

    def reference_positions(self, call: Call) -> tuple[int, ...]:
        func = call.func
        if isinstance(func, Member):
            known = active().out_parameters.get((func.name, len(call.args)))
            if known is not None:
                return known
            return self._user_positions(self._methods(func.name), len(call.args))
        if isinstance(func, Name):
            # ``TBufferJSON::FromJSON(obj, json)``: a qualified static call takes its first
            # argument by reference just as ``obj.FromJSON(...)`` does, and ROOT's table is
            # keyed by the name either way.
            known = active().out_parameters.get((func.last, len(call.args)))
            if known is not None:
                return known
            if len(func.parts) == 1:
                if func.last in self.classes:
                    return self.constructor_positions(func.last, len(call.args))
                # A name no free function has is a method's, called on the object it is in.
                found = self.overloads(func.last) or self._methods(func.last)
                return self._user_positions(found, len(call.args))
        return ()

    def _methods(self, name: str) -> list[Function]:
        """Every class's method of this name. An instance of a class template comes before
        the template, whose ``T &sum`` does not say whether ``T`` is a number to refer to."""
        infos = sorted(self.all_classes(), key=lambda info: info.decl.template is not None)
        return [f for info in infos for f in info.methods.get(name, [])]

    def braced_types(self, name: str, count: int) -> list[CType]:
        """What each of ``count`` items of a braced list is given to in the macro's class
        ``name``: the parameters of a constructor that takes that many, or - of a class with
        no constructor, which C++ fills field by field - its fields in the order declared."""
        info = self.classes.get(name)
        if info is None:
            return []
        constructors = info.methods.get(name, [])
        if not constructors:
            return [var.ctype for var in info.fields.values()]
        return _parameters(constructors, count)

    def parameter_types(self, call: Call) -> list[CType]:
        """The parameters of the macro's own function or constructor that a call by its plain
        name reaches, which say what each argument is given to: none, of anything else."""
        func = call.func
        if not isinstance(func, Name) or len(func.parts) != 1:
            return []
        if func.last in self.classes:
            return self.braced_types(func.last, len(call.args))
        return _parameters(self.overloads(func.last), len(call.args))

    def method_types(self, klass: str, name: str, count: int) -> list[CType]:
        """The parameters of method ``name`` of the macro's class ``klass`` taking ``count``."""
        info = self.classes.get(klass)
        return [] if info is None else _parameters(info.methods.get(name, []), count)

    @staticmethod
    def _user_positions(funcs: list[Function], count: int) -> tuple[int, ...]:
        """Which of ``count`` arguments the function of that name writes through.

        A declaration that is not a template's comes first: its parameters name the types
        they take, where a template's ``T &`` says nothing until an instance resolves it -
        and C++ ranks an exact non-template match before the template it would otherwise
        deduce.  ``rollover(ev, value)`` inside ``increment(T &value)`` is ``rollover(Long64_t,
        float &)``, so ``value`` is the cell the callee writes, not a read of it.

        A set of overloads the runtime chooses between may write through any position one of
        them takes by a writable reference, and which one runs is only known once it has. So
        the positions are every candidate's: ``fill(std::string &, UInt_t)`` and its
        ``const`` twin are the same call until the argument's type picks one, and a call that
        passed the text itself could not see the one that writes it.
        """
        taking = [func for func in funcs if len(func.params) >= count]
        ranked = [func for func in taking if func.template is None and len(func.params) == count]
        chosen = ranked or taking
        if not chosen:
            return ()
        return tuple(
            index
            for index in range(count)
            if any(by_reference(func.params[index].ctype) for func in chosen)
        )


def _parameters(funcs: list[Function], count: int) -> list[CType]:
    """The parameter types of the first of ``funcs`` that takes ``count`` arguments."""
    for func in funcs:
        if len(func.params) >= count:
            return [param.ctype for param in func.params]
    return []


def _written(args: list[Expr], positions: tuple[int, ...]) -> Iterator[str]:
    """The variables handed to a call where it takes them by reference - they live in cells."""
    for index in positions:
        if index < len(args):
            arg = args[index]
            if isinstance(arg, Name) and len(arg.parts) == 1:
                yield arg.last


def _expands(item: Expr) -> bool:
    """``pattern...``: as many items as its pack has, which the source does not say."""
    return isinstance(item, Unary) and item.op == "..."


def sized(ctype: CType, decl: VarDecl) -> CType:
    """``int a[] = {1, 2, 3}`` has the size its initialiser gives it, which ``sizeof`` needs."""
    if not ctype.dims or ctype.dims[0] is not None:
        return ctype
    init = decl.init
    if isinstance(init, Literal) and init.kind == "str":
        return dataclasses.replace(ctype, dims=[len(init.value) + 1, *ctype.dims[1:]])
    if not isinstance(init, InitList) or any(_expands(item) for item in init.items):
        return ctype
    return dataclasses.replace(ctype, dims=[len(init.items), *ctype.dims[1:]])


def _declared_only(var: VarDecl) -> bool:
    """``extern T x;``: a declaration of a variable defined elsewhere, which gives it no value."""
    return "extern" in var.storage and var.init is None and not var.args


def _all(functions: dict[str, list[Function]]) -> list[Function]:
    return [func for funcs in functions.values() for func in funcs]


def by_reference(ctype: CType) -> bool:
    """A parameter a caller's variable is written through: a non-const lvalue reference to a
    value. An rvalue reference binds to a temporary, so nothing is written back through it."""
    if not ctype.reference or ctype.const or ctype.rvalue:
        return False
    return ctype.scalar or ctype.is_string or ctype.is_pointer


def _referring(lambda_: Any) -> Iterator[str]:
    """The names a ``[&i = name]`` capture refers to, which must be cells of their own.

    ``i`` is another name for ``name``, so ``i = 10`` inside the lambda changes ``name`` -
    which only works when both are the *same* cell.
    """
    for capture in lambda_.captures:
        if capture.byref and isinstance(capture.init, Name):
            yield capture.init.last


def _declared(body: Node) -> set[str]:
    names: set[str] = set()
    for node in walk(body):
        if isinstance(node, VarDecl):
            names.add(node.name)
        elif isinstance(node, Lambda):
            names.update(param.name for param in node.params if param.name)
    return names


def _partial(decl: ClassDecl) -> bool:
    """A partial specialisation, ``template <class T> struct Box<T*>``: kept with its primary."""
    return bool(decl.template) and decl.specialises is not None
