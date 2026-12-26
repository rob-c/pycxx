"""Declared variables as Python assignments, with the value C++ would have started them at.

``int n;`` is ``n = 0`` (C++ leaves it indeterminate; zero is the value no
program can be relying on otherwise), ``double x[3] = {1}`` is an array padded
with zeros, ``Point p(1, 2)`` is ``p = Point(1, 2)``, a dialect's string class
built from ``"a"`` is built from ``'a'``, ``Point q = p`` is a copy of ``p``.
A variable whose address is taken is put in a :class:`Cell`; a reference
bound to an element or a member is not a variable at all, but a second name
for it.
"""

from __future__ import annotations

import re
from collections.abc import Callable as Callable
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace
from typing import Any as Any

from .ctype import SMART as SMART
from .ctype import CType as CType
from .dialect import active as active
from .emit_calls import _streambuf as _streambuf
from .emit_ctad import copies, deduced_type
from .emit_expr import _held_type as _held_type
from .emit_expr import _is_null as _is_null
from .emit_expr import is_container as is_container
from .emit_expr import zero as zero
from .emit_stmt import StmtEmitter as StmtEmitter
from .emit_stmt import moved_from as moved_from
from .errors import Refusal as Refusal
from .infer import PAIR_NAMES as PAIR_NAMES
from .nodes import (
    Call as Call,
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
    New as New,
)
from .nodes import (
    Return as Return,
)
from .nodes import (
    This as This,
)
from .nodes import (
    Unary as Unary,
)
from .nodes import (
    VarDecl as VarDecl,
)
from .nrvo import Candidate as Candidate
from .program import sized as sized_type
from .program import walk as walk
from .sizes import constant as constant
from .symbols import Symbol as Symbol
from .traits import aliased as aliased
from .traits import resolved as resolved

__all__ = ["VariableEmitter", "Context"]

#: The classes whose objects do something as their scope ends: the standard's lock guards
#: give their mutex back. A dialect adds its own (:attr:`~.dialect.Dialect.guards`).
GUARDS = frozenset({"std::lock_guard", "std::unique_lock", "std::scoped_lock"})


@dataclass(eq=False)
class Context:
    """A function (or lambda) being written: the names it must declare ``global``/``nonlocal``."""

    owner: Any
    returns: CType | None
    kind: str = "function"
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    declared: set[int] = field(default_factory=set)
    cells: set[str] = field(default_factory=set)
    nrvo_candidate: Candidate | None = None
    nrvo_symbol: Symbol | None = None
    #: What a ``return`` answered with, where C++ leaves the type to the body: the one type
    #: every return agreed on, and ``None`` where a type was unnamed or two disagreed.
    deduced: CType | None = None
    #: Did any ``return`` answer with a type, the type C++ deduces the answer from?
    answers: bool = False
    #: Did two returns disagree, or name a type the translation cannot work out?
    unclear: bool = False

    @property
    def deduces(self) -> bool:
        """Is the type C++'s to deduce: no ``-> T`` written, or an ``auto`` one?"""
        return self.returns is None or self.returns.name == "auto"

    def carried(self) -> CType | None:
        """The type this function answers with, where a return carried one: a ``-> T`` the
        program wrote, else the type its returns deduced, and ``None`` for none at all."""
        if not self.deduces:
            assert self.returns is not None
            return None if self.returns.is_void else self.returns.value()
        return None if self.unclear or not self.answers else self.deduced

    def carried_type(self, found: CType | None) -> None:
        """Take one ``return``'s type, keeping the one type every return agrees on."""
        if not self.deduces:
            return
        if found is None:
            self.unclear = True
            return
        if not self.answers:
            self.deduced, self.answers = found.value(), True
        elif self.deduced is None or self.deduced.name != found.name:
            self.unclear = True


class VariableEmitter(StmtEmitter):
    """The emitter's layer for declared variables."""

    contexts: list[Context]
    #: Template parameter names in scope, which a variable cannot be default-built from.
    template_names: set[str]

    # -- the function context ----------------------------------------------------

    def declare(self, name: str, kind: str, ctype: CType | None = None, **extra: Any) -> Symbol:
        symbol = super().declare(name, kind, ctype, **extra)
        self.contexts[-1].declared.add(id(symbol))
        return symbol

    def assigned(self, symbol: Any) -> None:
        if symbol is None or not self.contexts:
            return
        context = self.contexts[-1]
        if symbol.kind == "global":
            context.globals.add(symbol.py)
        elif context.kind == "lambda" and symbol.kind in ("local", "param"):
            if id(symbol) not in context.declared and not symbol.cell:
                context.nonlocals.add(symbol.py)

    def returns(self) -> Any:
        return self.contexts[-1].returns if self.contexts else None

    def cell_names(self) -> set[str]:
        return self.contexts[-1].cells if self.contexts else set()

    def return_local(self, node: Return) -> bool:
        """An eligible tail keeps the exact local symbol, not a same-spelled name."""
        if not self.contexts or not self._selected_return(self.contexts[-1], node):
            return False
        self.out.line(f"return {self.value(node.value)}", node.where)
        return True

    def _selected_return(self, context: Context, node: Return) -> bool:
        selected = context.nrvo_candidate
        if selected is None or node is not selected.tail:
            return False
        assert isinstance(node.value, Name)
        symbol = self.symbol(node.value)
        return symbol is not None and symbol is context.nrvo_symbol and symbol.alias is None

    def _remember_return(self, decl: VarDecl, symbol: Symbol, destructs: bool) -> None:
        context = self.contexts[-1]
        if context.nrvo_candidate is not None and decl is context.nrvo_candidate.declaration:
            context.nrvo_symbol = symbol
        if destructs:
            context.nrvo_candidate = None

    # -- declarations ------------------------------------------------------------

    def local_variable(self, decl: VarDecl) -> None:
        if decl.binding is not None:
            self._binding(decl)
            return
        if decl.static and self.contexts:
            self.static_local(decl)
            return
        ctype = sized(self.declared_type(decl), decl)
        if self._borrowed_variable(decl, ctype):
            return
        alias = self.alias_of(decl, ctype)
        if alias is not None:
            self.declare(decl.name, "local", ctype, alias=alias)
            return
        destructs = self._destructible(decl, ctype)
        value = self.initial(decl, ctype)
        cell = decl.name in self.cell_names() and addressable(ctype)
        symbol = self.declare(
            decl.name, "local", ctype, cell=cell, address=self._holds_an_address(decl, ctype)
        )
        symbol.const_value = self._constant_local(decl, ctype)
        self.write_variable(symbol, value, decl)
        self._emptied_containers(decl, ctype)
        self._remember_return(decl, symbol, destructs)
        if destructs:
            assert self.destructed is not None
            self.destructed.append(self._destruction(symbol.py, ctype))

    def _constant_local(self, decl: VarDecl, ctype: CType | None) -> Any:
        """The number a ``const`` or ``constexpr`` local names, or ``None``.

        C++ needs a *number* where an array's size or a template's value argument is written,
        and a ``constexpr int kN = 1024`` of a function's own is one - no header declares it,
        so nothing but the declaration says what it is. A ``const`` whose first value is a
        constant expression is a constant too; one given a call's answer is not, and neither
        is an aggregate or an address.
        """
        if decl.init is None or ctype is None or not ctype.integral:
            return None
        if not (ctype.const or decl.ctype.const or "constexpr" in decl.storage):
            return None
        if ctype.pointer or ctype.dims:
            return None
        value = constant(decl.init, self.program)
        return value if value is not None else self.constant_value(decl.init)

    def _holds_an_address(self, decl: VarDecl, ctype: CType | None) -> bool:
        """Is a ``char *`` local given an object's address - ``char *ele = (char *)obj`` - rather
        than text? Only that one may be moved by bytes, because a ``str`` has nothing behind it."""
        return _holds_an_address(decl, ctype, self.addressing)

    def _borrowed_variable(self, decl: VarDecl, ctype: CType | None) -> bool:
        if not decl.ctype.reference or ctype is None or not ctype.scalar or decl.init is None:
            return False
        reference = self.borrowed_reference(decl.init)
        if reference is None:
            return False
        symbol = self.declare(decl.name, "local", ctype, cell=True)
        self.out.line(f"{symbol.py} = {reference}", decl.where)
        return True

    def _emptied_containers(self, decl: VarDecl, ctype: CType | None) -> None:
        """``std::vector<int> v2 = std::move(v)``: the moved-from vector is left empty.

        A container's move constructor takes the source's storage and leaves the source
        valid but empty, as C++ requires; the runtime's ``std::move`` is the identity, so
        the assignment is followed by remaking the source empty.
        """
        if ctype is None or not is_container(ctype) or ctype.pointer or ctype.reference:
            return
        for moved in moved_from(decl.init) if decl.init is not None else []:
            target = self.value(moved)
            self.out.line(f"{target} = type({target})()", decl.where)

    def _destructible(self, decl: VarDecl, ctype: CType | None) -> bool:
        """Does ``decl`` hold an object whose destructor does something as its scope ends?

        In a row of statements the rest of them go in a ``try`` that runs it
        (see :meth:`statements`); anywhere else - a ``for``'s first clause, an
        ``if``'s condition - it is refused.
        """
        if ctype is None or ctype.pointer or ctype.reference:
            return False
        named = self._owned(ctype)
        guarded = named.name in GUARDS or named.name in active().guards
        if not (guarded or self._destructs(named.name) or self._container_destructs(named)):
            return False
        if self.destructed is None:
            where = "declared in a condition or a for's first part"
            why = f"the local {ctype.name} {decl.name} {where}, whose destructor C++ runs"
            raise self.refuse(f"{why} as that statement ends", decl)
        return True

    def _container_destructs(self, ctype: CType) -> bool:
        """Does a container local hold elements whose destructors C++ runs with its own?"""
        if not is_container(ctype) or ctype.pointer or ctype.reference:
            return False
        held = _held_type(ctype)
        if held is None:
            return False
        if held.dims:
            held = held.element()
        if held.pointer or held.reference:
            return False
        if is_container(held):
            return self._container_destructs(held)
        return self._destructs(held.name)

    def _destruction(self, py: str, ctype: CType | None) -> str:
        """The statement that destroys a local as its scope ends. A destructor that another
        source defines is run where there is one: a program of this source alone has none."""
        assert ctype is not None
        if ctype.is_smart and not ctype.dims:  # a smart pointer may hold nothing to destroy
            return f"if {py} is not None: shared_released({py}); {py}._destruct()"
        owned = self._owned(ctype)
        destructors = self._destructors(owned.name)
        if destructors and all(func.body is None for func in destructors):
            return f"delete({py})"
        if owned.name in active().guards:  # a dialect's guard is a kit object, and may be null
            return f"if {py} is not None: {py}._destruct()"
        return f"{py}._destruct()"

    def _owned(self, ctype: CType) -> CType:
        """The type whose destructor C++ runs for a local of ``ctype``: the local's own, the
        element of an array of them - ``A a[3]``, ``A a[2][3]`` - or the object a smart pointer
        holds, which this kit keeps as the object itself (``std::unique_ptr<TFile>`` is the
        ``TFile``) and as the arrays ``cppstd.objects.ObjectArray`` builds, one per dimension,
        when it is an array of them."""
        if ctype.dims:
            return ctype.element()
        inner = ctype.args[0] if ctype.name in SMART and ctype.args else None
        if isinstance(inner, CType):
            return inner.element() if inner.dims else inner
        return ctype

    def _destructs(self, name: str) -> bool:
        """Does the macro's class ``name``, or one it derives from, have a destructor with a
        body, here or in another source of the program?"""
        return any(func.body is not None or func.special is None
                   for func in self._destructors(name))  # fmt: skip

    def _destructors(self, name: str) -> list[Function]:
        info = self.program.classes.get(name)
        if info is None:
            return []
        found = list(info.methods.get("~" + info.name, []))
        for base in info.decl.bases:
            found += self._destructors(base.ctype.name)
        return found

    def write_variable(self, symbol: Symbol, value: str, decl: VarDecl) -> None:
        if symbol.cell:
            ctype = symbol.ctype
            kind = cell_type(ctype)
            if _mentions(value, symbol.py):
                # C++'s own initialiser may take the address of the variable it initialises -
                # `static int x = (f(&x), 0)` - so the cell is made first and filled after.
                self.out.line(f"{symbol.py} = Cell(0{kind})", decl.where)
                self.out.line(f"{symbol.py}.value = {value}", decl.where)
                return
            value = f"Cell({value}{kind})"
        self.out.line(f"{symbol.py} = {value}", decl.where)

    def _binding(self, decl: VarDecl) -> None:
        assert decl.binding is not None
        if decl.init is None:
            raise self.refuse("a structured binding with nothing to unpack", decl)
        value = self.value(decl.init)
        names = [self.declare(name, "local").py for name in decl.binding]
        self.out.line(f"{', '.join(names)} = {value}", decl.where)

    def declared_type(self, decl: VarDecl) -> CType | None:
        """The type a declaration gives its name: as written - with a type alias of the
        standard's resolved to the type it stands for - or, for ``auto``, as initialised."""
        ctype = decl.ctype
        if not ctype.is_auto:
            written = deduced_type(decl, self.typeof)
            if aliased(written):
                made = resolved(self.folded(written, decl.where), self.program)
                if made is None:
                    why = f"{written.name} whose answer is not a constant this translator reads"
                    raise self.refuse(why, decl)
                return made
            return written
        init = _initialiser(decl)
        found = self.typeof(init) if init is not None else None
        if found is None:
            return None
        if ctype.pointer and not found.pointer:
            return found
        if ctype.reference and found.is_class:
            # An auto reference to a dereferenced object still aliases the pointee.
            return replace(found, reference=True, const=ctype.const or found.const)
        if ctype.const and not found.dims:
            return replace(found, const=True)
        return found.value() if not found.dims else found

    def folded(self, ctype: CType, where: Any) -> CType:
        """``ctype`` with each template argument that is a constant this translator works
        out replaced by the number it is.

        An alias of the standard's answers by its condition - ``std::conditional<C, A, B>``
        is ``A`` where ``C`` is true - and a condition written as a trait,
        ``std::is_same<T, U>::value``, is no constant until something evaluates it. The
        emitter can, so the alias gets the answer rather than a word it cannot read.
        """
        if not ctype.args and not ctype.scope_args:
            return ctype
        args = [self._folded_argument(arg, where) for arg in ctype.args]
        scoped = [self._folded_argument(arg, where) for arg in ctype.scope_args]
        return replace(ctype, args=args, scope_args=scoped)

    def _folded_argument(self, arg: Any, where: Any) -> Any:
        """``arg`` as the constant it is, when this translator can work it out."""
        if isinstance(arg, CType):
            return arg
        value = self.constant_value(arg)
        if value is None:
            return arg
        kind = "bool" if isinstance(value, bool) else "int"
        return Literal(where, kind, value, kind)

    def _folded_type(self, ctype: CType | None, where: Any) -> CType | None:
        """A type a call passes an argument as, its constant template arguments folded."""
        return None if ctype is None else self.folded(ctype, where)

    def alias_of(self, decl: VarDecl, ctype: CType | None) -> Expr | None:
        """The element or member a reference names, when it is a second name for one."""
        init = decl.init
        if not decl.ctype.reference or init is None or not _value_like(ctype, init):
            return None
        if isinstance(init, Name):
            return init
        return init if isinstance(init, (Index, Member)) and self._fixed(init) else None

    def _fixed(self, init: Expr) -> bool:
        for node in walk(init):
            if isinstance(node, (Call, Unary)) or (
                isinstance(node, Name) and node.last in self.cell_names()
            ):
                return False
        return True

    # -- initial values ------------------------------------------------------------

    def initial(self, decl: VarDecl, ctype: CType | None) -> str:
        """The Python for what ``decl`` starts as, converted as C++ would convert it."""
        if ctype is None:
            source = decl.init if decl.init is not None else (decl.args[0] if decl.args else None)
            if source is None:
                raise self.refuse(f"auto {decl.name} with nothing to take its type from", decl)
            kept = self._reference_tuple(source, decl)
            if kept is not None:
                return kept
            if isinstance(source, Name):
                # A declaration makes a new object, even of a type this translation cannot
                # name: an lvalue of an unknown class is copied, not shared under a second
                # name. A class of the program's own `__deepcopy__` decides what the copy
                # shares, which is how a smart pointer keeps pointing where it did.
                return f"value_copy({self.value(source)})"
            return self.value(source)
        if decl.ctype.is_auto and isinstance(decl.init, Name) and self._names_an_array(decl.init):
            # ``auto p = buffer`` is no array: C++ converts the array's name to a pointer at
            # its first element, so ``p += n`` moves along the buffer rather than adding ``n``
            # to every element of a copy of it. ``auto`` deduces the type the name was
            # declared with, an array, so this is answered here rather than where a name's
            # own value is read.
            return f"ItemRef({self.value(decl.init)}, 0)"
        if ctype.dims:
            return self.array_initial(decl, ctype)
        if decl.style in ("()", "{}"):
            return self.constructed(ctype, decl.args, decl)
        if decl.init is not None:
            return self.assigned_initial(ctype, decl.init)
        return self.default(ctype, decl)

    def _names_an_array(self, source: Name) -> bool:
        """Does this name stand for an array - the one thing a use of it makes a pointer of?"""
        named = self.lookup(source.last)
        return named is not None and named.ctype is not None and bool(named.ctype.dims)

    def default(self, ctype: CType, decl: VarDecl) -> str:
        """What a variable declared with no initialiser holds: zero, ``''``, ``None``, ``T()``."""
        if ctype.scalar or ctype.pointer or ctype.is_smart:
            return zero(ctype)
        if ctype.is_string:
            return "''"
        if ctype.name in PAIR_NAMES and len(ctype.args) == 2:
            # ``std::pair<float,int> p;``: the template with its two arguments, so the members
            # are of those types before anything fills them. C++ types ``p.first`` a ``float``
            # whatever the variable's value is, and a call given it picks the float overload;
            # a bare ``Pair()`` would hold two names for nothing and leave ``p.first`` untyped.
            return f"{self.host_name(['std', 'pair'])}{self.targs(ctype.args)}()"
        if ctype.name in self.template_names:
            raise self.refuse(f"a variable of the template parameter type {ctype.name}", decl)
        if ctype.callable:
            return "None"
        if _is_iterator(ctype):
            return "None"  # unset, as C++ leaves it: it means an element once a container is
        return f"{self.class_expr(ctype)}()"

    def constructed(self, ctype: CType, args: list[Expr], decl: VarDecl) -> str:
        """``T x(a, b)`` or ``T x{a, b}``: a scalar converted, an object built."""
        if not args:
            return self.default(ctype, decl)
        if ctype.scalar:
            return self.store(ctype, args[0])
        if ctype.is_string and decl.style == "{}":
            # ``std::string s{'a', 'b'}`` is the text the braces spell, where the parentheses
            # of ``s('a', 'b')`` are the character ``b`` repeated ``a`` times.
            text = self._string_of_items(ctype, args)
            if text is not None:
                return text
        if ctype.pointer or ctype.is_smart or ctype.callable or ctype.is_string:
            return self._held(ctype, args)
        if self._binds_an_object(ctype, args):
            return self.store(ctype, args[0])
        if self._listed(ctype, args, decl):
            return self._container_of(ctype, self.braced_items(ctype, args))
        ranged = self._ranged_constructor(ctype, args, decl)
        if ranged is not None:
            return ranged
        built = f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, args)})"
        element = self._counted_class(ctype, args)
        if element is None:
            return built
        # ``std::vector<T> v(n)`` is ``n`` objects of ``T``, which the container builds of
        # the classes it knows; of any other the runtime builds each, when it finds none
        return f"default_filled({built}, lambda: {self.class_expr(element)}())"

    def _reference_tuple(self, source: Expr, decl: VarDecl) -> str | None:
        """``auto t = std::forward_as_tuple(x, d)``: the reference tuple, which keeps a
        cell in each declared name's place the way ``std::tie`` does, so a later
        ``std::get<0>(t) = 9`` writes into the name.  Anything else is no reference tuple."""
        if not (isinstance(source, Call) and isinstance(source.func, Name)
                and source.func.parts == ["std", "forward_as_tuple"]
                and not self.symbol(source.func)):
            return None
        cells, kept = [], {}
        for index, arg in enumerate(source.args):
            held = f"ft_{index}"
            if isinstance(arg, Name) and self.symbol(arg) is not None:
                cells.append(f"{held} := Cell({self.value(arg)})")
                kept[index] = self.value(arg)
            else:
                cells.append(self.value(arg))
        if kept:
            self.reference_tuples[decl.name] = kept
        return f"forward_as_tuple({', '.join(cells)})"

    def _ranged_constructor(self, ctype: CType, args: list[Expr], decl: VarDecl) -> str | None:
        """``std::regex_iterator<std::string::iterator> it(text.begin(), text.end(), re)``:
        the iterator made of the text and its two ends.  The begin and the end lower to
        positions before the runtime could see the text they are positions in, so the
        rewrite the range calls get happens here instead."""
        if ctype.name.split("::")[-1] not in ("regex_iterator", "sregex_iterator") or len(args) < 3:
            return None
        try:
            container, start, stop = self.iterator_range(args[0], args[1], decl)
        except Refusal:
            return None
        rest = ", ".join(self.value(arg) for arg in args[2:])
        return f"{self.class_expr(ctype)}({container}, {start}, {stop}, {rest})"

    def _listed(self, ctype: CType, args: list[Expr], decl: VarDecl) -> bool:
        """Are the braces a list of a container's elements, not a container to copy?"""
        listed = decl.style == "{}" and is_container(ctype)
        return listed and not copies(ctype, args, self.typeof)

    def _counted_class(self, ctype: CType, args: list[Expr]) -> CType | None:
        """The class a container given only a count holds by value, when it holds one:
        ``T`` of ``std::vector<T> v(4)`` - not a number, a string, or a pointer of any kind."""
        first = ctype.args[0] if len(args) == 1 and len(ctype.args) == 1 else None
        if not isinstance(first, CType) or not is_container(ctype):
            return None
        counted = self.typeof(args[0])
        if counted is None or not counted.integral:
            return None
        held = first.is_class and not (first.pointer or first.is_smart or first.callable)
        return first if held else None

    def _binds_an_object(self, ctype: CType, args: list[Expr]) -> bool:
        """Is this a reference taking the object it already refers to - nothing to build?"""
        return (ctype.reference and not ctype.dims and len(args) == 1
                and self._same_object(ctype, args[0]))  # fmt: skip

    def _same_object(self, ctype: CType, arg: Expr) -> bool:
        """Is ``arg`` already the object a reference to ``ctype`` binds - ``const type_info&
        ti(typeid(T))``, which builds nothing?"""
        found = self.typeof(arg)
        if found is None or bool(found.pointer) != bool(ctype.pointer):
            return False
        return found.name.split("::")[-1] == ctype.name.split("::")[-1]

    def _held(self, ctype: CType, args: list[Expr]) -> str:
        """A pointer, callable or string built from arguments: what the first one is."""
        if not ctype.is_string:
            if ctype.is_object_pointer and _is_null(args[0]):
                return "None"
            return self.value(args[0])
        return f"cstr({self.value(args[0])})" if len(args) == 1 else self._string_of(args)

    def assigned_initial(self, ctype: CType, init: Expr) -> str:
        """``T x = init``: converted, wrapped in its class, or copied, as C++'s rules say."""
        if isinstance(init, InitList) and init.ctype is None:
            return self._braced_initial(ctype, init)
        if self._converted_by_constructor(ctype, init):
            return f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, [init])})"
        if ctype.is_smart and isinstance(init, Name):
            held = self.typeof(init)
            if held is not None and held.is_smart:
                # ``shared_ptr<T> other = one``: one more holder, which use_count answers.
                return f"shared_from({self.value(init)})"
        return self.store(ctype, init)

    def _braced_initial(self, ctype: CType, init: InitList) -> str:
        """``T x = {a, b}``: the first item for a number, the class built from them otherwise."""
        if ctype.scalar:
            return self.store(ctype, init.items[0]) if init.items else zero(ctype)
        text = self._string_of_items(ctype, init.items)
        if text is not None:
            return text
        if is_container(ctype):
            return self.filled_container(ctype, init.items)
        return f"{self.class_expr(ctype)}({self.constructor_arguments(ctype, init.items)})"

    def _converted_by_constructor(self, ctype: CType, init: Expr) -> bool:
        """Does C++ build a ``ctype`` from ``init`` - a string class from ``"a"`` - rather than
        copy one?"""
        found = self.typeof(init)
        strings = active().string_classes
        if ctype.name in strings and not ctype.pointer:
            return found is None or found.name not in strings
        if not _by_value(ctype):
            return False
        return isinstance(init, Literal) or (
            found is not None and (found.arithmetic or found.is_string)
        )

    def array_initial(self, decl: VarDecl, ctype: CType) -> str:
        """``double a[3] = {1, 2}``: an array of zeros, the given values first."""
        init = (
            decl.init
            if decl.init is not None
            else (InitList(decl.where, decl.args) if decl.args else None)
        )
        element = CType(ctype.name, ctype.args, ctype.pointer, False, ctype.const)
        if element.name == "char" and not element.pointer:  # text; uint8_t's are bytes
            return self._char_array(decl, ctype, init)
        dims = self._dimensions(decl, ctype, init)
        values = f", {self.value(init)}" if init is not None else ""
        if element.scalar:
            return f"array({element.name!r}, {dims}{values})"
        if element.pointer or element.is_string:
            return f"array({self.spelled(element)!r}, {dims}{values})"
        made = self.class_expr(element)
        built = None if init is None else self._array_values(element, init, len(ctype.dims))
        given = f", {built}" if built is not None else ""
        return f"array({self.spelled(element)!r}, {dims}{given}, make={made})"

    def _array_values(self, element: CType, init: Expr, rank: int) -> str:
        """``A a[2] = {{1, 2.0}, {3, 4.0}}``: an array of the program's classes, each clause
        built into an element - which a list left as it stands would not be, its members then
        the clauses' own items, so ``a[0].name`` of ``{{{"Si"}}, ...}`` was a list's item.

        A clause of an array of arrays is a row of clauses, one level down: the rank the type
        declares says how deep the braces go, and the last level's clauses are elements.
        """
        if not isinstance(init, InitList) or init.ctype is not None:
            return self.value(init)
        if rank > 1:
            rows = [self._array_values(element, item, rank - 1) for item in init.items]
            return "[" + ", ".join(rows) + "]"
        built = [self.braced(element, item) for item in init.items]
        return "[" + ", ".join(built) + "]"

    def _dimensions(self, decl: VarDecl, ctype: CType, init: Expr | None) -> str:
        dims = []
        for dim in ctype.dims:
            if dim is None:
                # A size an initialiser gives was given it by ``sized``; this has none.
                raise self.refuse(f"the array {decl.name}[] with no size to give it", decl)
            dims.append(str(dim) if isinstance(dim, int) else self.value(dim))
        return dims[0] if len(dims) == 1 else f"({', '.join(dims)})"

    def _char_array(self, decl: VarDecl, ctype: CType, init: Expr | None) -> str:
        """``char name[20]``: a C string, which is a Python ``str`` here - or, handed to a
        library to write into (:attr:`~.program.Program.buffers`), a buffer of its bytes."""
        if decl.name in self.program.buffers and len(ctype.dims) == 1:
            length = self._dimensions(decl, ctype, init)
            if isinstance(init, InitList):
                # A byte list can occupy every element, with no terminating NUL.
                return f"array('char', {length}, {self.value(init)})"
            made = f"array('char', {length})"
            return made if init is None else f"text_into({made}, {self.value(init)})"
        if len(ctype.dims) > 1:
            # A ``char[N][M]`` is a buffer of the characters, so ``name[i]`` is its row and
            # ``name[i][j]`` a byte of it, which a write goes into in place.
            items = f", {self.value(init)}" if init is not None else ""
            return f"char_array({self._dimensions(decl, ctype, init)}{items})"
        if init is None:
            return "''"
        if isinstance(init, InitList):
            codes = _codes(init, decl, self.refuse)
            if _spells_text(codes):
                # C++ appends the NUL its extent counts, and ``std::size`` of the array is
                # one more than the characters: ``c_text`` keeps the extent beside the text.
                text = _characters(init, decl, self.refuse)
                extent = _extent(ctype)
                return f"c_text({text!r}, {extent})" if extent else f"c_text({text!r})"
            # A braced list that is no C string - ``const char bits[] = {0, 1, 3, 7}`` -
            # is an array of bytes, which C++ indexes and does arithmetic with; a ``str``
            # truncated at its first NUL would have nothing to index.
            return f"array('char', {self._dimensions(decl, ctype, init)}, {codes})"
        value = self.value(init)
        extent = _extent(ctype)
        if isinstance(init, Literal) and init.kind == "str":
            # C++ sizes a character array by its extent, and the extent of one initialised
            # from a string literal is the literal's length and the NUL it ends with - one
            # character more than the text a ``str`` holds. ``c_text`` keeps it beside it.
            return f"c_text({value}, {extent})" if extent else f"c_text({value})"
        return value

    def static_local(self, decl: VarDecl) -> None:
        """A ``static`` local: one :class:`Static` for the program's life, made at module level.

        C++ initialises a static local the first time control reaches its
        declaration, and never again; so does the translation, unless the
        value is a constant, which C++ (and the translation) sets before
        anything runs.
        """
        ctype = sized(self.declared_type(decl), decl)
        kind = cell_type(ctype)
        symbol = self.declare(decl.name, "local", ctype, cell=True)
        symbol.py = self.fresh(f"{self._static_owner()}_{decl.name}")
        if _constant_static(decl, ctype):
            value = self.initial(decl, ctype)
            self.module_statics.append((f"{symbol.py} = Static({value}{kind})", decl.where))
            return
        initial = zero(ctype) if ctype is not None and ctype.scalar else "None"
        holder = f"{symbol.py} = Static({initial}{kind}, ready=False)"
        self.module_statics.append((holder, decl.where))
        value = self.initial(decl, ctype)
        self.out.line(f"if not {symbol.py}.ready:", decl.where)
        with self.out.indented():
            self.out.line(f"{symbol.py}.value = {value}", decl.where)
            self.out.line(f"{symbol.py}.ready = True", decl.where)

    def _static_owner(self) -> str:
        """The name a static local's holder is filed under: its class and function."""
        owner = getattr(self.contexts[-1].owner, "name", "lambda")
        stem = f"{self.scope.klass}_{owner}" if self.scope.klass else owner
        return re.sub(r"\W", "_", stem).strip("_") or "static"

    #: The module-level lines the static locals of the declaration being written become.
    module_statics: list[tuple[str, Any]]


def _is_iterator(ctype: CType) -> bool:
    """Is this a library container's iterator type - ``std::list<T>::iterator``?

    Such an iterator is no object a library makes here: a container's ``begin`` hands out one
    that stands for a place in it, so a variable of the type declared with nothing to start
    from holds no place at all until one is assigned - as C++'s default-constructed iterator
    names no element either.
    """
    owner, _, last = ctype.name.rpartition("::")
    return bool(owner) and last in ("iterator", "const_iterator")


def _constant_static(decl: VarDecl, ctype: CType | None) -> bool:
    """Is a static local's first value a constant, which C++ sets before anything runs?"""
    if ctype is None or not (ctype.pointer or ctype.arithmetic or ctype.is_string):
        return False
    return not any(isinstance(node, (Name, Call, New, Lambda, This)) for node in walk(decl))


def _codes(init: InitList, decl: VarDecl, refuse: Any) -> list[int]:
    """The numbers a braced list of characters gives a ``char`` array, one each."""
    if not all(isinstance(item, Literal) and item.kind in ("char", "int") for item in init.items):
        why = f"the character array {decl.name} initialised one char at a time from variables"
        raise refuse(why, decl)
    return [int(item.value) for item in init.items]  # type: ignore[attr-defined]


def _extent(ctype: CType) -> int | None:
    """The ``n`` of ``char x[n]``, or ``None`` when the initialiser is what sizes the array."""
    if len(ctype.dims) != 1 or not isinstance(ctype.dims[0], int):
        return None
    return int(ctype.dims[0])


def _spells_text(codes: list[int]) -> bool:
    """Does a ``char`` array of these values spell a C string - printable characters, then
    NULs to the end - rather than hold bytes?

    ``{'a', 'b', 0}`` is a string and ``{0, 1, 3, 7}`` is not: what follows its first NUL is
    not padding, so the array is data a program indexes and does arithmetic with, as C++ lets
    it. A translation that kept it as text would cut it off at that first NUL.
    """
    joined = "".join(chr(code) for code in codes)
    head, _, tail = joined.partition("\0")
    return _printable(head) and all(char == "\0" for char in tail)


def _printable(text: str) -> bool:
    """Are these characters a C string's own - printable, or one of C's white-space escapes?"""
    return all(char.isprintable() or char in "\t\n\r\f\v" for char in text)


def _characters(init: InitList, decl: VarDecl, refuse: Any) -> str:
    """``char s[8] = {'a', 'b', 0}``: the C string the characters spell, to the first NUL."""
    text = "".join(chr(code) for code in _codes(init, decl, refuse))
    return text.split("\0", 1)[0]


def _value_like(ctype: CType | None, init: Expr) -> bool:
    """Is what a reference is bound to a number or string - not an object, already shared?"""
    if ctype is None:
        return not isinstance(init, Name)
    return ctype.scalar or ctype.is_string


def _by_value(ctype: CType) -> bool:
    """An object held by value: not a pointer, smart pointer or reference to one."""
    held = ctype.pointer or ctype.is_smart or ctype.reference or ctype.callable
    return ctype.is_class and not held


def _spelling(ctype: CType) -> str:
    """A type spelled as a container class names itself: ``vector<Values>``,
    ``map<string,int>`` - no ``std::`` and no spaces, so that the two sides of a
    comparison are the same text."""
    name = "::".join(part for part in ctype.name.split("::") if part != "std")
    if not ctype.args:
        return "".join(name.split())
    return f"{name}<{','.join(_argument(one) for one in ctype.args)}>"


def _argument(one: Any) -> str:
    """One template argument: a type spells itself, and a *value* - which C++ allows as one,
    ``std::array<double,3>`` - is the number it is, not the node the parser read it as."""
    if isinstance(one, CType):
        return _spelling(one)
    return "".join(str(getattr(one, "value", one)).split())


def cell_type(ctype: CType | None) -> str:
    """The type name a :class:`~xrdroot.cppstd.cells.Cell` carries, as a ``Cell`` argument.

    A number's width has to be known because C stores it more narrowly than Python does, so
    ``float x`` and ``double x`` are different cells. An object pointer's *class* has to be
    known for the same reason one level up: ``TBufferJSON::FromJSON(T *&obj, json)`` makes
    an object of the class ``T`` the declared pointer names, and while the cell holds the
    ``None`` the pointer starts as, no value in it can say which class that is. A ``void *``
    - the opaque handle ROOT's ``XML::NodePointer`` is - names no class at all, so it stays
    a bare cell.

    A template's arguments are part of the class its pointer names - a
    ``std::vector<Track> *`` is a pointer to a ``vector<Track>``, not to whatever ``vector``
    alone might mean - so they are spelled with it, the way the class-name world spells a
    container (``vector<Track>``, no ``std::`` and no spaces): the class a read is asked
    for by its pointer is what the read dresses what it finds into.
    """
    if ctype is None or ctype.name == "void" or not (ctype.scalar or ctype.is_object_pointer):
        return ""
    if ctype.scalar:
        return f", {ctype.name!r}"
    return f", {_spelling(ctype)!r}"


def addressable(ctype: CType | None) -> bool:
    """Does ``&x`` need a cell - is ``x`` a value, not an object whose address is itself?"""
    if ctype is None or ctype.dims:
        return False
    return ctype.scalar or ctype.is_string or ctype.pointer > 0 or ctype.is_smart


def sized(ctype: CType | None, decl: VarDecl) -> CType | None:
    """``int a[] = {1, 2, 3}`` has the size its initialiser gives it, which ``sizeof`` needs."""
    return None if ctype is None else sized_type(ctype, decl)


def _mentions(python: str, name: str) -> bool:
    """Does the Python text ``python`` read ``name`` - as a name, not inside a string?"""
    return re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", python) is not None


def _initialiser(decl: VarDecl) -> Expr | None:
    """What an ``auto`` declaration's type is that of: its initialiser - or, for
    ``decltype(m) n;``, the variable ``m``, and for ``decltype(Event::id) n;`` the member."""
    ctype = decl.ctype
    if ctype.name == "decltype" and ctype.args:
        arg = ctype.args[0]
        if isinstance(arg, str):
            return Name(decl.where, arg.split("::"))
        return arg if isinstance(arg, Expr) else None
    return decl.init if decl.init is not None else (decl.args[0] if decl.args else None)


def _holds_an_address(decl: VarDecl, ctype: CType | None, address: Callable[[Expr], bool]) -> bool:
    """Is this declaration a ``char *`` given an object's address?

    C++ keeps the two in one type: ``char *ele = (char *)obj`` is an address and ``char *name =
    text()`` is a string. What tells them apart is the **initialiser**, which ``address`` answers
    for, so the mark goes on the symbol and the emitter's pointer arithmetic asks it.
    """
    if ctype is None or not ctype.is_string or not ctype.pointer or ctype.dims:
        return False
    return decl.init is not None and address(decl.init)
