"""C++ classes and enums as Python classes and constants.

A class is a Python class deriving from the same bases - the macro's own,
or the library's (``class Mine : public Base`` of an undeclared ``Base`` derives
from the host's ``Base``). Its constructor is ``__init__``, running the base
constructors and the member initialisers C++ would, in the order C++ does;
a struct with no constructor takes its members positionally, as aggregate
initialisation does. Operators become the dunder methods Python calls, the
destructor ``_destruct`` (which ``delete`` calls). ``ClassDef`` and
``ClassImp`` have already gone, in the preprocessor.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable as Callable
from typing import Any as Any

from .ctype import CType as CType
from .emit_funcs import FunctionEmitter as FunctionEmitter
from .errors import Refusal as Refusal
from .nodes import Assign as Assign
from .nodes import Block as Block
from .nodes import ClassDecl as ClassDecl
from .nodes import EnumDecl as EnumDecl
from .nodes import Expr as Expr
from .nodes import ExprStmt as ExprStmt
from .nodes import Function as Function
from .nodes import Index as Index
from .nodes import Literal as Literal
from .nodes import Member as Member
from .nodes import Name as Name
from .nodes import Param as Param
from .nodes import Return as Return
from .nodes import Typedef as Typedef
from .nodes import Unary as Unary
from .nodes import UsingDecl as UsingDecl
from .nodes import VarDecl as VarDecl
from .operators import DUNDERS as DUNDERS
from .operators import conversion as conversion
from .program import ClassInfo as ClassInfo
from .program import Program as Program
from .sizes import member_offsets as member_offsets
from .sizes import size_of as size_of
from .symbols import Scope as Scope
from .symbols import Symbol as Symbol
from .symbols import member_name as member_name
from .symbols import python_name as python_name

__all__ = ["ClassEmitter"]

#: The initial a stand-in's static member takes when its value is a parameter's size -
#: ``sizeof_unresolved('T')`` or ``alignof_unresolved('T')`` as the expression emitter
#: writes them - which cannot run when the class is made.
_UNRESOLVED = re.compile(r"(?P<what>sizeof|alignof)_unresolved\('(?P<parameter>[^']*)'\)$")


class ClassEmitter(FunctionEmitter):
    """The emitter's layer for classes and enums."""

    def top(self, decl: object) -> None:
        raise NotImplementedError

    #: The lines of module-level holders the static locals being written need.
    module_statics: list[tuple[str, Any]]

    # -- enums -------------------------------------------------------------------

    def enum_values(self, decl: EnumDecl) -> list[tuple[str, str]]:
        """Each enumerator and its value: counted on from the last, as C++ counts.

        The enum's own arithmetic is unsigned when its underlying type is, but what a script
        receives is a signed 64-bit integer: ``enum E : unsigned long long { BIG = 1ULL << 63 }``
        arrives as ``-9223372036854775808``, which is what the library whose names this kit takes
        answers as well.
        """
        values: list[tuple[str, str]] = []
        last: int | str = -1
        for name, value in decl.items:
            if value is not None:
                known = _constant(value)
                last = known if known is not None else self.value(value)
            elif isinstance(last, int):
                last += 1
            else:
                last = f"{values[-1][0]} + 1"
            values.append((name, _exposed(last, decl.underlying)))
        return values

    def enum_def(self, decl: EnumDecl) -> None:
        values = self.enum_values(decl)
        if decl.scoped and decl.name:
            self.out.blank(2 if self.scope.kind == "module" else 1)
            self.out.line(f"class {python_name(decl.name)}:", decl.where)
            with self.out.indented():
                for name, value in values:
                    self.out.line(f"{member_name(name)} = {value}", decl.where)
        else:
            for name, value in values:
                symbol = self.lookup(name)
                self.out.line(f"{symbol.py if symbol else name} = {value}", decl.where)
        self.declarators(decl.declarators)

    def local_enum(self, decl: EnumDecl) -> None:
        home = python_name(decl.name) if decl.scoped and decl.name else ""
        if home:
            self.scope.add(Symbol(str(decl.name), "class", home))
        for name, _ in decl.items:
            py = f"{home}.{member_name(name)}" if home else python_name(name)
            self.scope.add(Symbol(name, "constant", py, CType("int")))
        self.enum_def(decl)

    def local_class(self, decl: ClassDecl) -> None:
        """``struct Point { ... };`` declared in the function being written.

        The bare name answers this declaration while its function is written: a ``sizeof(Point)``
        or a ``Point p{...}`` after it means this ``Point``, and not the one a later function
        of the same name declares.
        """
        self.program.classes[decl.name] = self.program.info_of(decl)
        self.class_def(decl)

    # -- classes -------------------------------------------------------------------

    def class_def(self, decl: ClassDecl) -> None:
        if decl.template is None:
            self._class_def(decl)
            return
        self.generic(
            lambda: self._class_def(decl),
            lambda why: self._uninstantiated_class(decl, why),
        )

    def generic(self, write: Callable[[], None], instead: Callable[[str], None]) -> None:
        """A template written once for every use whose arguments are not known - or, where
        its body cannot be written without them, ``instead``: a stand-in refusing its use."""
        mark, statics, names = self.out.mark(), len(self.module_statics), set(self.template_names)
        try:
            write()
        except Refusal as why:
            self.out.truncate(mark)
            del self.module_statics[statics:]
            self.template_names = names
            instead(str(why))

    def _uninstantiated_class(self, decl: ClassDecl, why: str) -> None:
        py = self._class_symbol(decl.name).py
        self.out.blank(2 if self.scope.kind == "module" else 1)
        self.out.line(f"class {py}:", decl.where)
        with self.out.indented():
            self.out.line("def __init__(self, *args, **kwargs):", decl.where)
            with self.out.indented():
                what = f"the class template {decl.name}"
                self.out.line(f"uninstantiated({what!r}, {why!r})", decl.where)

    def _class_def(self, decl: ClassDecl) -> None:
        info = self.program.info_of(decl)
        for nested in [*info.types, *_scoped_enums(decl)]:
            self.top(nested)
        py = self._class_symbol(decl.name).py
        bases = self._ordered_bases(decl)
        self.out.blank(2 if self.scope.kind == "module" else 1)
        self.out.line(f"class {py}({', '.join(bases)}):" if bases else f"class {py}:", decl.where)
        template = set(decl.template or [])
        self.template_names |= template
        self.class_template_names |= template
        with self.out.indented(), self.scoped("class", klass=decl.name) as scope:
            self._members(info, scope.symbols)
            self._class_body(info)
        self.template_names -= template
        self.class_template_names -= template
        if any(conversion(name) for name in info.methods):  # ``operator int()`` and kin
            self.out.line(f"convertible({py})", decl.where)
        self.declarators(decl.declarators)

    def declarators(self, decls: list[VarDecl]) -> None:
        """``struct P {...} p;``: the variables declared with a class or enum."""
        raise NotImplementedError

    def _class_symbol(self, name: str) -> Symbol:
        symbol = self.class_symbols.get(name) or self.lookup(name)
        assert symbol is not None, f"every class is declared before it is written: {name}"
        return symbol

    def _ordered_bases(self, decl: ClassDecl) -> list[str]:
        """Base expressions in C3-consistent order: drop a base already inherited via another."""
        ancestors: list[set[str]] = []
        for base in decl.bases:
            if base.ctype.name in (decl.template or ()):
                raise Refusal(f"the dependent base {base.ctype.name} needs an instance", decl.where)
            other = self.program.classes.get(base.ctype.name)
            ancestors.append({k.name for k in self._lineage(other)[1:]} if other else set())
        kept: list[str] = []
        for index, base in enumerate(decl.bases):
            if any(base.ctype.name in anc for other_idx, anc in enumerate(ancestors)
                   if other_idx != index):
                continue
            expr = self._base(base.ctype)
            if expr not in kept:
                kept.append(expr)
        return kept

    def _base(self, ctype: CType) -> str:
        if ctype.name in self.program.classes:
            return self._class_symbol(ctype.name).py
        return self.class_expr(ctype)

    def _members(self, info: ClassInfo, symbols: dict[str, Symbol]) -> None:
        """The names a method of ``info`` sees: its members and its bases' - the nearest winning."""
        for klass in reversed(self._lineage(info)):
            for symbol in [*_data_symbols(klass), *_method_symbols(klass)]:
                symbols[symbol.name] = symbol

    def _class_body(self, info: ClassInfo) -> None:
        spellings = self.program.templates.spellings
        values = _enumerators(self._lineage(info))
        self.out.line(
            f"_cxx_layout_ = {_layout(info, spellings, self.program, values)!r}", info.decl.where)
        bases = tuple(
            (
                spellings.get(
                    base.ctype.name,
                    self.program.qualified_as(base.ctype.name, info.decl.namespace),
                ),
                base.access,
            )
            for base in info.decl.bases
        )
        if bases:
            self.out.line(f"_cxx_bases_ = {bases!r}", info.decl.where)
        self.out.line(
            f"_cxx_offsets_ = {member_offsets(info, self.program)!r}", info.decl.where
        )
        where = info.decl.where
        self.out.line(f"_cxx_decl_ = {(where.file, where.line, info.decl.kind)!r}", where)
        self.out.line(f"_cxx_size_ = {size_of(CType(info.name), self.program)!r}", where)
        self.out.line(f"_cxx_methods_ = {_methods_layout(info, spellings)!r}", info.decl.where)
        method_meta = _methods_meta(info, spellings)
        if method_meta:
            self.out.line(f"_cxx_method_meta_ = {method_meta!r}", info.decl.where)
        template = _class_template(info, spellings)
        if template is not None:
            self.out.line(f"_cxx_template_ = {template!r}", info.decl.where)
        uses = tuple((tuple(use.parts), use.access) for use in info.uses)
        if uses:
            self.out.line(f"_cxx_uses_ = {uses!r}", info.decl.where)
        meta = _member_metadata(info, spellings, values, self.program)
        if meta:
            self.out.line(f"_cxx_member_meta_ = {meta!r}", info.decl.where)
        pure = tuple(sorted({func.name for func in info.overloads.values() if func.special == "0"}))
        if pure:
            self.out.line(f"_cxx_pure_ = {pure!r}", info.decl.where)
        self.out.line("_cxx_destroyed = False", info.decl.where)
        self.out.line("_cxx_released = False", info.decl.where)
        self.out.line("__python_owns__ = Overloaded.ownership", where)
        self.out.line("__dispatch__ = Overloaded.dispatch", where)
        self.out.line("__destruct__ = Overloaded.destruct", where)
        elsewhere = self._elsewhere(info)
        if elsewhere:
            self.out.line(f"_cxx_elsewhere_ = {elsewhere!r}", info.decl.where)
        shared = _shared_members(self._lineage(info))
        if _has_copy_constructor(info):
            self.out.line("def __deepcopy__(self, memo): return type(self)(self)", where)
        elif shared:
            self.out.line(f"__deepcopy__ = copy_sharing{shared!r}", info.decl.where)
        # An enumerator's value and a static's initialiser are written in the class's own
        # Python body, which runs before the class's name is bound: a member read there is the
        # body's own name - ``N = Nbins + 2`` - and ``A.Nbins`` would be the ``NameError`` of a
        # class that is not there yet. The enumerators come first, since a static may name one.
        with self.scoped("class", klass=info.decl.name) as body:
            self._body_names(info, body)
            self._enumerators_and_statics(info)
        self._static_writes(info)
        self._constructors(info)
        for name, funcs in info.methods.items():
            self._method(info, name, [func for func in funcs if func.body is not None])
        self._index_bridge(info)
        self._finalizer(info)

    def _elsewhere(self, info: ClassInfo) -> tuple[str, ...]:
        """The members written below that this source does not define in full: a static member
        it only declares, and a constructor or a method with an overload it only declares.
        Another source of the program does (:mod:`.runtime.linkage`)."""
        found = {
            member_name(name) for name, var in info.statics.items()
            if var.init is None and id(var) not in self.program.class_statics
        }  # fmt: skip
        for name, funcs in info.methods.items():
            found.update(self._declared_only(name == info.name, funcs))
        return tuple(sorted(found))

    def _declared_only(self, constructor: bool, funcs: list[Function]) -> set[str]:
        """The Python name of a set of overloads some of which this source only declares, when
        it writes that name at all: a constructor always, a method where it defines another."""
        declared = [func for func in funcs if func.body is None and func.special is None]
        if constructor:
            return {"__init__"} if declared else set()
        if len(declared) == len(funcs):
            return set()
        return {self._method_name(func) for func in declared}

    def _body_names(self, info: ClassInfo, scope: Scope) -> None:
        """The names a class's Python body can read by themselves: its enumerators and its
        static members, each as an attribute is spelled."""
        for name in info.constants:
            scope.add(Symbol(name, "constant", member_name(name), CType("int")))
        for name, var in info.statics.items():
            scope.add(Symbol(name, "static", member_name(name), self.declared_type(var)))

    def _dependent_aliases(self, info: ClassInfo) -> set[str]:
        """The template's own aliases whose type names a template parameter."""
        return {member.name for member in info.decl.members
                if isinstance(member, Typedef) and self.generic_type(member.ctype)}

    def _enumerators_and_statics(self, info: ClassInfo) -> None:
        """An enumerator's line and a static member's initialiser, in the order the class
        declares them - which is the order C++ needs, a static naming only what came before."""
        dependent_aliases = self._dependent_aliases(info)
        for enum in _scoped_enums(info.decl):  # written before the class: its name here too
            own = python_name(str(enum.name))
            self.out.line(f"{own} = {own}", enum.where)
        for decl in info.decl.members:
            if isinstance(decl, EnumDecl) and not (decl.scoped and decl.name):
                for name, value in self.enum_values(decl):
                    self.out.line(f"{member_name(name)} = {value}", decl.where)
        for name, var in info.statics.items():
            ctype = self.declared_type(var)
            initial = self.initial(var, ctype)
            found = _UNRESOLVED.match(initial)
            tail = ctype.name.split("::")[-1] if ctype is not None else ""
            dependent = (ctype is None or self.generic_type(ctype)
                         or tail in dependent_aliases)
            if found is None and dependent and info.decl.template:
                parameter = info.decl.template[0]
                initial = (f"unresolved_static({member_name(name)!r}, 'a dependent type', "
                           f"{parameter!r})")
            if found is not None:
                # A static of the stand-in whose value is the size of a template parameter: the
                # class body runs its members' initialisers when it is made, so the refusing
                # call cannot stand as the value - the module would refuse at its import. The
                # descriptor keeps the refusal to the first read of the stand-in's own member;
                # every instance gives the member its real value.
                initial = (f"unresolved_static({member_name(name)!r}, {found['what']!r}, "
                           f"{found['parameter']!r})")
            self.out.line(f"{member_name(name)} = {initial}", var.where)

    def _static_writes(self, info: ClassInfo) -> None:
        """``obj.counter = 1`` of a static data member writes the class, as C++ writes it.

        The write goes to the class that declares the member, found along ``type(self)``'s
        lineage: a subclass inherits this ``__setattr__`` rather than getting one of its own,
        so ``D().counter = 1`` reaches the base's ``counter`` as C++'s does, not a field of
        ``D`` - and a subclass declaring its own ``counter`` hides the base's, nearest first.
        A constant is written by nobody, and a class whose statics are all constants is left
        with Python's own way of keeping a field, which is several times as fast.
        """
        names = sorted(
            member_name(name) for name, var in info.statics.items()
            if not _unchanging(self.declared_type(var))
        )  # fmt: skip
        if not names:
            return
        self.out.line(f"_cxx_statics_ = {names!r}", info.decl.where)
        self.out.blank()
        self.out.line("def __setattr__(self, name, value):", info.decl.where)
        with self.out.indented():
            self.out.line("for declared in type(self).__mro__:")
            with self.out.indented():
                self.out.line("if name in declared.__dict__.get('_cxx_statics_', ()):")
                with self.out.indented():
                    self.out.line("setattr(declared, name, value)")
                    self.out.line("return")
            self.out.line("object.__setattr__(self, name, value)")

    def _finalizer(self, info: ClassInfo) -> None:
        """``del obj`` runs the destructor, as cppyy's proxy does for the instance it owns."""
        if not any(func.body is not None for func in info.methods.get("~" + info.name, [])):
            return
        self.out.blank()
        self.out.line("def __del__(self):", info.decl.where)
        with self.out.indented():
            self.out.line("if self._cxx_released:")
            with self.out.indented():
                self.out.line("return")
            self.out.line("self._destruct()", info.decl.where)

    def _abstract_names(self, info: ClassInfo) -> tuple[str, ...]:
        """The pure virtual members this class still leaves for a derived class to write."""
        pure: set[str] = set()
        for klass in reversed(self._lineage(info)):
            own = {func.name for func in klass.overloads.values() if func.special == "0"}
            pure |= own
            for name, funcs in klass.methods.items():
                if any(func.special != "0" and func.body is not None for func in funcs):
                    pure.discard(name)
        return tuple(sorted(pure))

    def _refuse_abstract(self, info: ClassInfo) -> None:
        """Emit the runtime check that refuses instantiating an abstract class."""
        if self._abstract_names(info):
            self.out.line("require_concrete(self)", info.decl.where)

    def _constructors(self, info: ClassInfo) -> None:
        ctors = [f for f in info.methods.get(info.name, []) if f.kind == "constructor"]
        defined = [func for func in ctors if func.body is not None]
        inherited = self._inherited_constructors(info)
        if not defined and not inherited:
            self._default_init(info, aggregate=not ctors and not info.decl.bases)
            return
        # ``T() = default;`` beside one with a body is a constructor to choose like any other,
        # which does what every constructor does before its body and then nothing.
        defined += [
            dataclasses.replace(func, body=Block(func.where, []))
            for func in ctors
            if func.special == "default" and not func.params
        ]
        inherited_bases = {id(func): base for base, func in inherited}
        defined += [func for _, func in inherited]
        self.out.blank()

        def write(func: Function, py: str) -> None:
            base = inherited_bases.get(id(func))
            if base is not None:
                self._inherited_constructor(info, base, func, py)
            else:
                self._constructor(info)(func, py)

        self.overloaded("__init__", "__init__", defined, write, method=True)

    def _inherited_constructors(self, info: ClassInfo) -> list[tuple[Any, Function]]:
        """The base constructors a ``using Base::Base;`` makes this class's own.

        Copy and move constructors stay the compiler's, as C++ keeps them out of inherited
        constructors; a constructor with another default parameter is not one of them.
        """
        found: list[tuple[Any, Function]] = []
        seen: set[int] = set()
        for use in info.uses:
            parts = list(use.parts)
            if len(parts) < 2 or parts[-1].rsplit("::", 1)[-1] != parts[-2].rsplit("::", 1)[-1]:
                continue
            wanted = "::".join(parts[:-1])
            for base in info.decl.bases:
                name = base.ctype.name
                if name != wanted and name.rsplit("::", 1)[-1] != wanted.rsplit("::", 1)[-1]:
                    continue
                other = self._class_below(name)
                if other is None:
                    continue
                for func in other.methods.get(other.name, []):
                    if func.kind != "constructor" or func.body is None or id(func) in seen:
                        continue
                    if _copy_or_move_constructor(func, other.name):
                        continue
                    seen.add(id(func))
                    found.append((base, func))
        return found

    def _inherited_constructor(
        self, info: ClassInfo, base: Any, func: Function, py: str
    ) -> None:
        """A constructor forwarding its arguments to the base it was inherited from."""
        synthetic = dataclasses.replace(func, body=Block(func.where, []), name=info.name)
        names = [param.name or f"arg{index}" for index, param in enumerate(func.params)]

        def prologue() -> None:
            self._refuse_abstract(info)
            symbols = [self.lookup(name) for name in names]
            forwarded = [
                symbol.py if symbol else name
                for symbol, name in zip(symbols, names, strict=True)
            ]
            args = ", ".join(["self", *forwarded])
            self.out.line(f"{self._base(base.ctype)}.__init__({args})", func.where)
            for var in info.fields.values():
                self.out.line(
                    f"self.{member_name(var.name)} = {self.field_value(var, {})}", var.where
                )

        self.function(synthetic, py, method=True, prologue=prologue)

    def _constructor(self, info: ClassInfo) -> Callable[[Function, str], None]:
        """How each constructor of ``info`` is written: as it is, or - a member template, whose
        arguments a call made of a ``T *`` is not known to give - as a stand-in refusing the
        uses the translator cannot work out. A template standing in for itself alone leaves the
        class's other constructors there to call, which ROOT's ``TClass::New`` still needs."""

        def write(func: Function, py: str) -> None:
            def prologue() -> None:
                self._refuse_abstract(info)
                self.initialise(info, func)

            def build() -> None:
                self.function(func, py, method=True, prologue=prologue)

            if func.template is None:
                build()
            else:
                self.generic(build, lambda why: self._uninstantiated_method(func, py, why))

        return write

    def _default_init(self, info: ClassInfo, aggregate: bool) -> None:
        """The constructor C++ writes when a class declares none."""
        fields = list(info.fields.values())
        params = ["self"]
        if aggregate:
            params += [f"{python_name(var.name)}=None" for var in fields]
        self.out.blank()
        self.out.line(f"def __init__({', '.join(params)}):", info.decl.where)
        with self.out.indented(), self.scoped("function"):
            self._refuse_abstract(info)
            self._base_inits(info, {})
            for var in fields:
                value = self.field_value(var, None)
                own = python_name(var.name)
                if aggregate:
                    value = f"{value} if {own} is None else {own}"
                self.out.line(f"self.{member_name(var.name)} = {value}", var.where)

    def initialise(self, info: ClassInfo, func: Function) -> None:
        """What runs before a constructor's body: its bases, then its members, in C++'s order."""
        inits = dict(func.inits)
        own = inits.get(info.name)
        if own is not None:
            args = ", ".join(self.value(arg) for arg in own)
            self.out.line(f"self.__init__({args})", func.where)
            return
        self._base_inits(info, inits)
        for var in info.fields.values():
            self.out.line(
                f"self.{member_name(var.name)} = {self.field_value(var, inits)}", var.where
            )

    def _base_inits(self, info: ClassInfo, inits: dict[str, list[Expr]]) -> None:
        origins = self.program.templates.origins
        # ``: ns::Box<int>(9)`` initialises the base ``Box<int>``, whose key is ``Box__int``.
        unqualified = {written.split("::")[-1]: args for written, args in inits.items()}
        for base in info.decl.bases:
            name = base.ctype.name
            short = origins.get(name, name).split("::")[-1]
            args = inits.get(name, unqualified.get(short, []))
            call = ", ".join(["self", *(self.value(arg) for arg in args)])
            self.out.line(f"{self._base(base.ctype)}.__init__({call})", base.where)

    def field_value(self, var: VarDecl, inits: dict[str, list[Expr]] | None) -> str:
        """A member's first value: from the initialiser list, the class body, or C++'s default."""
        ctype = var.ctype.value()
        if inits and var.name in inits:
            args = inits[var.name]
            if var.ctype.reference and len(args) == 1:
                return self.reference(args[0]) if ctype.scalar else self.value(args[0])
            return self.constructed(ctype, args, VarDecl(var.where, var.name, ctype, style="()"))
        if var.style is not None:
            return self.initial(var, self.declared_type(var))
        if ctype.dims:
            return self.array_initial(var, ctype)
        if ctype.name in self.template_names:
            # C++ leaves a member of a template parameter's type unset: nothing may read it yet.
            return "None"
        return self.default(ctype, var)

    def _method(self, info: ClassInfo, name: str, funcs: list[Function]) -> None:
        funcs = [func for func in funcs if func.kind not in ("constructor",)]
        # ``operator++()`` and ``operator++(int)`` are two Python methods, not one set.
        named: dict[str, list[Function]] = {}
        for func in funcs:
            named.setdefault(self._method_name(func), []).append(func)
        for py, group in named.items():
            self._method_set(info, name, py, group, derived=bool(info.decl.bases))

    def _method_set(
        self,
        info: ClassInfo,
        name: str,
        py: str,
        funcs: list[Function],
        *,
        derived: bool = False,
    ) -> None:
        static = funcs[0].static
        self.out.blank()
        decorator = "@staticmethod" if static and len(funcs) == 1 else None

        def prologue_for(func: Function) -> Callable[[], None] | None:
            return self._comparison_guard(py, func) if derived else None

        def write_destructor() -> None:
            self.function(
                funcs[0],
                "_cxx_destroy_own",
                method=True,
                epilogue=lambda: self._destroy_members(info),
            )
            self.out.blank()
            self.out.line("def _destruct(self):", funcs[0].where)
            with self.out.indented():
                self._destroyed_once()
                self.out.line("self._cxx_destroy_own()")

        def write() -> None:
            if py == "_destruct":
                write_destructor()
                return
            self.overloaded(
                name,
                py,
                funcs,
                lambda func, each: self.function(
                    func,
                    each,
                    method=not static,
                    decorator=decorator,
                    prologue=prologue_for(func),
                    epilogue=self._releases(func),
                ),
                method=not static,
                static=static,
            )

        if any(func.template is not None for func in funcs):
            def wrapped() -> None:
                write()
                self.out.line(f"{py} = function_template({py})", funcs[0].where)

            self.generic(wrapped, lambda why: self._uninstantiated_method(funcs[0], py, why))
        else:
            write()

    def _destroyed_once(self) -> None:
        """``delete``, a scope's end and ``del`` all reach ``_destruct``: the first wins."""
        self.out.line("if self._cxx_destroyed:")
        with self.out.indented():
            self.out.line("return")
        self.out.line("self._cxx_destroyed = True")

    def _destroy_members(self, info: ClassInfo) -> None:
        """Destroy the members and bases after a destructor's body, as C++ does."""
        for var in info.fields.values():
            own = member_name(var.name)
            self.out.line(f"_cxx_member = getattr(self, {own!r}, None)", var.where)
            self.out.line("if _cxx_member is not None and hasattr(_cxx_member, '_destruct'):")
            with self.out.indented():
                self.out.line("_cxx_member._destruct()")
        for base in info.decl.bases:
            other = self._class_below(base.ctype.name)
            if other is None:
                continue
            if any(func.body is not None for func in other.methods.get("~" + other.name, [])):
                self.out.line(f"{self._base(base.ctype)}._cxx_destroy_own(self)", base.where)

    def _class_below(self, name: str) -> ClassInfo | None:
        """The ClassInfo a written base type names, qualified or by its last component."""
        found = self.program.classes.get(name)
        if found is None:
            found = self.program.classes.get(name.rsplit("::", 1)[-1])
        return found

    def _comparison_guard(self, py: str, func: Function) -> Callable[[], None] | None:
        """Return ``NotImplemented`` when a class comparison gets an incompatible operand."""
        if py not in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
            return None
        if func.static or len(func.params) != 1:
            return None
        param = func.params[0]
        target = param.ctype.value()
        if target.pointer or target.name not in self.program.classes:
            return None
        pname = python_name(param.name or "arg0")
        cls_expr = self._class_symbol(target.name).py

        def guard() -> None:
            self.out.line(f"if not isinstance({pname}, {cls_expr}):", func.where)
            with self.out.indented():
                self.out.line("return NotImplemented", func.where)

        return guard

    def _ref_return_func(self, funcs: list[Function]) -> Function | None:
        """Return the non-const reference-returning method whose body ends in an lvalue return."""
        for func in funcs:
            if (
                func.body is not None
                and not func.static
                and func.returns is not None
                and func.returns.reference
                and not func.returns.const
                and func.body.body
                and isinstance(func.body.body[-1], Return)
                and isinstance(func.body.body[-1].value, (Name, Member, Index))
            ):
                return func
        return None

    def _emit_ref_setter(self, helper: str, func: Function) -> None:
        """Emit a setter helper mirroring a reference-returning ``operator[]`` or ``operator()``."""
        assert func.body is not None and func.returns is not None
        last = func.body.body[-1]
        assert isinstance(last, Return) and last.value is not None
        val_param = Param(func.where, "_cxx_val", func.returns.value())
        assign = ExprStmt(
            last.where, Assign(last.where, "=", last.value, Name(last.where, ["_cxx_val"]))
        )
        setter = dataclasses.replace(
            func,
            name=helper,
            kind="function",
            returns=CType("void"),
            params=[*func.params, val_param],
            body=Block(func.body.where, [*func.body.body[:-1], assign]),
        )
        self.out.blank()
        self.function(setter, helper, method=True)

    def _index_bridge(self, info: ClassInfo) -> None:
        """Bridge reference-returning ``operator[]``/``operator()`` to Python indexing."""
        idx_funcs = [f for f in info.methods.get("operator[]", []) if f.body is not None]
        call_funcs = [f for f in info.methods.get("operator()", []) if f.body is not None]
        has_idx = bool(idx_funcs)
        has_call_idx = any(
            len(f.params) >= 2 or (f.returns is not None and f.returns.reference)
            for f in call_funcs
        )
        idx_setter = self._ref_return_func(idx_funcs)
        call_setter = self._ref_return_func(call_funcs) if has_call_idx else None
        if not has_call_idx and idx_setter is None:
            return
        where = info.decl.where
        if idx_setter is not None:
            self._emit_ref_setter("_cxx_set_index", idx_setter)
        if call_setter is not None:
            self._emit_ref_setter("_cxx_set_call", call_setter)
        if has_call_idx and not has_idx:
            self.out.blank()
            self.out.line("def __getitem__(self, _key):", where)
            with self.out.indented():
                self.out.line(
                    "return self.__call__(*(_key if isinstance(_key, tuple) else (_key,)))", where
                )
        elif has_call_idx and has_idx:
            self.out.blank()
            self.out.line("_cxx_getitem = __getitem__", where)
            self.out.line("def __getitem__(self, _key):", where)
            with self.out.indented():
                self.out.line("if isinstance(_key, tuple):", where)
                with self.out.indented():
                    self.out.line("return self.__call__(*_key)", where)
                self.out.line("return self._cxx_getitem(_key)", where)
        if idx_setter is not None or call_setter is not None:
            self.out.blank()
            self.out.line("def __setitem__(self, _key, _value):", where)
            with self.out.indented():
                if call_setter is not None and idx_setter is not None:
                    self.out.line("if isinstance(_key, tuple):", where)
                    with self.out.indented():
                        self.out.line("self._cxx_set_call(*_key, _value)", where)
                    self.out.line("else:", where)
                    with self.out.indented():
                        self.out.line("self._cxx_set_index(_key, _value)", where)
                elif call_setter is not None:
                    self.out.line(
                        "self._cxx_set_call(*(_key if isinstance(_key, tuple) else (_key,)), "
                        "_value)",
                        where,
                    )
                else:
                    self.out.line("self._cxx_set_index(_key, _value)", where)

    def _releases(self, func: Function) -> Callable[[], None] | None:
        """The parameters the heuristic memory policy assumes C++ keeps: non-const pointers."""
        names = [
            python_name(param.name or f"arg{index}")
            for index, param in enumerate(func.params)
            if param.ctype.pointer and not param.ctype.const and not param.ctype.value().scalar
        ]
        if not names:
            return None

        def epilogue() -> None:
            for name in names:
                self.out.line(f"release({name})", func.where)

        return epilogue

    def _uninstantiated_method(self, func: Function, py: str, why: str) -> None:
        """A member template whose body needs its arguments, used where they are not known."""
        self.out.line(f"def {py}(*args, **kwargs):", func.where)
        with self.out.indented():
            what = f"the member template {func.name}"
            self.out.line(f"uninstantiated({what!r}, {why!r})", func.where)

    def _method_name(self, func: Function) -> str:
        if func.kind == "destructor":
            return "_destruct"
        if func.kind != "operator":
            return member_name(func.name)
        dunder = conversion(func.name)
        names = DUNDERS.get(func.name) or ((None, dunder) if dunder is not None else None)
        if names is None and func.name.startswith("operator "):
            raw = func.name[len("operator ") :].replace(" ", "")
            if raw in ("char*", "constchar*", "std::string", "string"):
                names = (None, "__str__")
            else:
                cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw)
                names = (None, f"_convert_{cleaned}")
        if names is None:
            spelled = " ".join(func.name[8:].split())
            raise self.refuse(f"the operator {spelled} defined for a class", func)
        binary, unary = names
        chosen = binary if func.params else unary
        if chosen is None:
            raise self.refuse(f"the operator {func.name[8:]} with this many operands", func)
        return chosen


def _unchanging(ctype: CType | None) -> bool:
    """Is a variable of this type a constant itself - not a pointer to one, which may move?
    A type the translation cannot name is not known to be constant, so it stays writable."""
    return ctype is not None and ctype.const and not ctype.pointer


def _scoped_enums(decl: ClassDecl) -> list[EnumDecl]:
    """The ``enum class``es a class declares, each a class of its own, as a nested class is."""
    return [each for each in decl.members
            if isinstance(each, EnumDecl) and each.scoped and each.name]  # fmt: skip


#: The smart pointers a copy of which points at the same object, as a pointer's copy does.
SHARING = frozenset({"std::shared_ptr", "shared_ptr", "std::weak_ptr", "weak_ptr"})


def _has_copy_constructor(info: ClassInfo) -> bool:
    """An explicit copy constructor owns the side effects of copying into a container."""
    for func in info.methods.get(info.name, []):
        if func.body is None or len(func.params) != 1:
            continue
        param = func.params[0].ctype
        if param.reference and not param.pointer and param.name.split("::")[-1] == info.name:
            return True
    return False


def _shared_members(lineage: list[ClassInfo]) -> tuple[str, ...]:
    """The members, the class's and its bases', that a copy of an object shares with it:
    pointers, references and shared pointers, whose copy is the address C++ copies."""
    found: list[str] = []
    for klass in lineage:
        for name, var in klass.fields.items():
            ctype = var.ctype
            pointing = ctype.pointer or ctype.reference or ctype.name in SHARING
            if pointing and not ctype.dims and member_name(name) not in found:
                found.append(member_name(name))
    return tuple(found)


def _data_symbols(klass: ClassInfo) -> list[Symbol]:
    """A class's members, static members and enumerators, as its methods see them."""
    found = [Symbol(n, "field", member_name(n), v.ctype.value(), cell=bool(
        v.ctype.reference and v.ctype.value().scalar)) for n, v in klass.fields.items()]
    found += [Symbol(n, "static", f"{klass.name}.{member_name(n)}", v.ctype)
              for n, v in klass.statics.items()]  # fmt: skip
    found += [Symbol(n, "static", f"{klass.name}.{member_name(n)}", CType("int"))
              for n in klass.constants]  # fmt: skip
    return found


def _method_symbols(klass: ClassInfo) -> list[Symbol]:
    """A class's methods - not its constructors - as ``self.m`` or, static, ``Class.m``."""
    found = []
    for name, funcs in klass.methods.items():
        if name in (klass.name, "~" + klass.name):
            continue
        static = any(func.static for func in funcs)
        own = member_name(name)
        kind, py = ("static", f"{klass.name}.{own}") if static else ("method", own)
        found.append(Symbol(name, kind, py, owner=klass.name))
    return found


def _constant(value: Expr) -> int | None:
    """An enumerator's value when it is a number written out, ``3`` or ``-1``."""
    if isinstance(value, Literal) and value.kind in ("int", "char"):
        return int(value.value)
    if isinstance(value, Unary) and value.op == "-" and isinstance(value.operand, Literal):
        inner = _constant(value.operand)
        return -inner if inner is not None else None
    return None


#: The names a 64-bit unsigned integer type is written with, as ``enum E : <this>`` spells it.
UNSIGNED_64 = frozenset(
    {"unsigned long long", "unsigned long", "size_t", "uint64_t", "unsigned __int64"}
)


def _exposed(value: int | str, underlying: Any) -> str:
    """``value`` as a script receives it, as text: the top half of an unsigned 64-bit enum reads
    signed, since what reaches a script is a signed 64-bit integer whatever the enum's own type is.

    A value already folded is wrapped here; one the emitter left as text - ``1 << 63`` from
    ``((unsigned long long)1) << 63`` - is wrapped in the expression Python evaluates."""
    if underlying is None or getattr(underlying, "name", "") not in UNSIGNED_64:
        return str(value)
    if isinstance(value, int):
        return str(value - 2**64 if value >= 2**63 else value)
    return f"((({value}) + 2**63) % 2**64 - 2**63)"


#: What a class tells a tree about itself: its C++ name, its bases', and each data member's
#: name, type as written, trailing comment and array dimensions, in declaration order.
Layout = tuple[str, tuple[str, ...], tuple[tuple[str, str, str, tuple[int | None, ...]], ...]]


#: One function a class declares, as a reflection dictionary describes it: its C++ name, its
#: return type as written, each parameter's type, and whether it is const, static, inline and
#: virtual, a template, and its kind - ``function``, ``constructor``, ``destructor``, ``operator``.
Method = tuple[str, str, tuple[str, ...], bool, bool, bool, bool, bool, str]


#: One data member a class body declares, flattened through anonymous structs and unions:
#: its name, type as ROOT's reflection spells it, trailing comment, array dimensions,
#: whether it is a field, static or using-declaration, its access, and flags.
MemberMeta = tuple[
    str, str, str, tuple[int | None, ...], str, str, tuple[str, ...]
]

#: One function's reflection metadata beyond the ``_cxx_methods_`` row: its access, its
#: ``= delete``/``= default``/``= 0`` spelling, parameter names and defaults, template parameter
#: names/defaults/packs, whether it is variadic and whether it is ``constexpr``.
MethodMeta = tuple[
    str,
    str | None,
    tuple[str, ...],
    tuple[str | None, ...],
    tuple[tuple[str, str | None, bool], ...],
    bool,
    bool,
]


def _member_metadata(
    info: ClassInfo, spellings: dict[str, str], values: dict[str, int], program: Program
) -> tuple[MemberMeta, ...]:
    """A class's data members in declaration order, with the access labels a TDataMember reads."""
    enum_access = _enum_accesses(info)
    found: list[MemberMeta] = []
    for name, var in info.fields.items():
        flags = _member_flags(var)
        found.append((
            name, _declared_type(var.ctype, spellings), var.comment,
            _dimensions(var, values), "field", var.access, flags,
        ))
    for name, var in info.statics.items():
        flags = _member_flags(var)
        if var.constexpr:
            flags = (*flags, "constexpr")
        found.append((
            name, _declared_type(var.ctype, spellings), var.comment,
            _dimensions(var, values), "static", var.access, flags,
        ))
    for name in info.constants:
        found.append((name, "", "", (), "enum", enum_access.get(name, "public"), ()))
    for use in info.uses:
        target = _using_target(info, use, program)
        if target is not None:
            name, var = target
            flags = _member_flags(var)
            if var.static:
                flags = (*flags, "static")
            found.append((
                use.parts[-1], _declared_type(var.ctype, spellings), var.comment,
                _dimensions(var, values), "using", use.access, flags,
            ))
    return tuple(found)


def _using_target(
    info: ClassInfo, use: UsingDecl, program: Program, seen: set[int] | None = None
) -> tuple[str, VarDecl] | None:
    """The data member a class's ``using Base::member`` pulls in, or none for a function.

    A using-declaration naming a member another using-declaration brought in is resolved
    through that declaration, as ``Rederived::publicStatic`` names ``Derived``'s use of
    ``Base::publicStatic`` and ROOT reports the base's own member.
    """
    wanted = use.parts[-1]
    owner = use.parts[-2] if len(use.parts) > 1 else ""
    seen = set() if seen is None else seen
    for current in _lineage_info(info, program, set()):
        if owner and current.name != owner and current.name.rsplit("::", 1)[-1] != owner:
            continue
        var = current.fields.get(wanted) or current.statics.get(wanted)
        if var is not None:
            return wanted, var
        found = _using_through(current, wanted, program, seen)
        if found is not None:
            return found
    return None


def _using_through(
    info: ClassInfo, wanted: str, program: Program, seen: set[int]
) -> tuple[str, VarDecl] | None:
    """A member ``info`` pulls in by a using-declaration of its own: follow it to its owner."""
    for inside in info.uses:
        if inside.parts[-1] != wanted or id(inside) in seen:
            continue
        seen.add(id(inside))
        found = _using_target(info, inside, program, seen)
        if found is not None:
            return found
    return None


def _copy_or_move_constructor(func: Function, base_name: str) -> bool:
    """Whether ``func`` is the base's copy or move constructor, which using never inherits."""
    if len(func.params) != 1:
        return False
    param = func.params[0]
    if not param.ctype.reference or param.ctype.pointer:
        return False
    value = param.ctype.value()
    return value.name.rsplit("::", 1)[-1] == base_name.rsplit("::", 1)[-1]


def _lineage_info(info: ClassInfo, program: Program, seen: set[int]):
    """A class and its bases' ClassInfo, breadth-first, once each."""
    todo = [info]
    while todo:
        current = todo.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for base in current.decl.bases:
            found = program.classes.get(base.ctype.name)
            if found is None:
                found = program.classes.get(base.ctype.name.rsplit("::", 1)[-1])
            if found is not None:
                todo.append(found)


def _member_flags(var: VarDecl) -> tuple[str, ...]:
    """What the type alone says about a member: its constness and an anonymous union's grouping."""
    flags: list[str] = []
    if var.ctype.const:
        flags.append("const")
    if var.union_group is not None:
        flags.append("union")
    if var.anonymous:
        flags.append("anonymous")
    return tuple(flags)


def _enum_accesses(info: ClassInfo) -> dict[str, str]:
    """The access label of each enumerator declared directly in ``info``'s body."""
    found: dict[str, str] = {}
    for member in info.decl.members:
        if isinstance(member, EnumDecl):
            if not member.scoped:
                for name, _ in member.items:
                    found[name] = member.access
    return found


def _methods_layout(info: ClassInfo, spellings: dict[str, str]) -> tuple[Method, ...]:
    """A class's functions as a reflection dictionary describes them, so that the ``TMethod``
    made from one knows its signature - what a program searching the class by prototype and
    reading a method's return type asks about. A constructor returns the class it makes and a
    destructor nothing, as ROOT's ``TMethod`` says of them."""
    found: list[Method] = []
    for func in info.overloads.values():
        found.append((
            func.name, _function_return(info, func, spellings),
            tuple(_declared_type(param.ctype, spellings) for param in func.params),
            bool(func.const), bool(func.static), bool(func.inlined),
            bool(func.virtual), func.template is not None, func.kind,
        ))
    return tuple(found)


def _methods_meta(info: ClassInfo, spellings: dict[str, str]) -> tuple[MethodMeta, ...]:
    """The reflection details of each method, in the same order as ``_cxx_methods_``."""
    found: list[MethodMeta] = []
    for func in info.overloads.values():
        found.append((
            func.access,
            func.special,
            tuple(param.name or "" for param in func.params),
            tuple(_default_text(param.default, spellings) for param in func.params),
            _template_parameters(func.template, func.defaults, func.template_packs, spellings),
            bool(func.variadic),
            bool(func.constant_evaluation),
        ))
    return tuple(found)


def _template_parameters(
    names: list[str] | None, defaults: list[Any], packs: list[bool], spellings: dict[str, str]
) -> tuple[tuple[str, str | None, bool], ...]:
    """Each template parameter's name, default text and whether it is a pack."""
    if names is None:
        return ()
    found: list[tuple[str, str | None, bool]] = []
    for index, name in enumerate(names):
        default = defaults[index] if index < len(defaults) else None
        pack = packs[index] if index < len(packs) else False
        found.append((name, _default_text(default, spellings), bool(pack)))
    return tuple(found)


def _class_template(
    info: ClassInfo, spellings: dict[str, str]
) -> tuple[list[str], list[str | None], list[bool]] | None:
    """A class template's parameter names, default texts and packs, or ``None``."""
    names = info.decl.template
    if names is None:
        return None
    defaults = info.decl.defaults
    packs = info.decl.template_packs
    rendered = [_default_text(defaults[i], spellings) if i < len(defaults) else None
                for i in range(len(names))]  # fmt: skip
    flags = [bool(packs[i]) if i < len(packs) else False for i in range(len(names))]
    return list(names), rendered, flags


def _default_text(value: Any, spellings: dict[str, str]) -> str | None:
    """A default argument as C++ writes it, or ``None`` when there is none."""
    if value is None:
        return None
    if isinstance(value, CType):
        return _declared_type(value, spellings)
    if isinstance(value, Literal):
        if value.kind == "str":
            return json.dumps(value.value)
        if value.kind == "char":
            return repr(chr(value.value)) if isinstance(value.value, int) else str(value.value)
        if value.kind == "bool":
            return "true" if value.value else "false"
        if value.kind == "null":
            return "nullptr"
        return str(value.value)
    if isinstance(value, Unary) and value.op == "-":
        inner = _default_text(value.operand, spellings)
        return None if inner is None else f"-{inner}"
    if isinstance(value, Name):
        return value.text
    known = _constant(value)
    return None if known is None else str(known)


def _function_return(info: ClassInfo, func: Function, spellings: dict[str, str]) -> str:
    """What a function returns, as a signature writes it: the class a constructor builds."""
    if func.kind == "constructor":
        return spellings.get(info.name, info.name)
    if func.kind == "destructor":
        return "void"
    return _declared_type(func.returns, spellings)


def _declared_type(ctype: CType, spellings: dict[str, str]) -> str:
    """A type as a function's signature spells it: the typedef it was written as, a ``&`` and a
    leading ``const`` kept - which is what a ``TMethod`` reports its return type as."""
    text = _spelled(ctype, spellings) + "&" * int(ctype.reference)
    return f"const {text}" if ctype.const and not text.startswith("const ") else text


def _layout(
    info: ClassInfo, spellings: dict[str, str], program: Program,
    values: dict[str, int],
) -> Layout:
    """A class's data members as a reflection dictionary would describe them, for a library
    that writes objects member by member - an instance of a template by its C++ name.

    The class's own name, and the names a member's type gives a class of the program's, are
    the ones C++'s scope rules hand the use: a class inside a namespace is that namespace's,
    and a member written inside it with the bare name resolves to it - but a name is no
    namespace's outside it, and a member of a global class keeps the spelling it was
    written with, which is what a file carries.  ``namespace edm2 { struct A { B b; }; }`` is
    ``edm2::A`` with a member of ``edm2::B``, while ``class A { ClassAIns m; }`` written
    beside ``namespace CMS { class ClassAIns; }`` has a member of the ``::ClassAIns`` its
    scope rules resolve the name to.
    """
    where = info.decl.namespace
    bases = tuple(
        spellings.get(base.ctype.name, program.qualified_as(base.ctype.name, where))
        for base in info.decl.bases
    )
    members = tuple(
        (
            name,
            _spelled(var.ctype, spellings, program, where),
            var.comment,
            _dimensions(var, values),
        )
        for name, var in info.fields.items()
    )
    name = spellings.get(info.name, info.name)
    if info.decl.namespace and "::" not in name:
        name = "::".join((*info.decl.namespace, name))
    return name, bases, members


def _dimensions(var: VarDecl, values: dict[str, int]) -> tuple[int | None, ...]:
    """A member's array lengths, each resolved as far as a compile-time constant goes."""
    return tuple(_dimension(each, values) for each in var.ctype.dims)


def _dimension(size: Any, values: dict[str, int]) -> int | None:
    """An array's length as declared: a number, the value of an enumerator, or ``None`` for one
    worked out at run time."""
    if isinstance(size, int):
        return size
    known = _constant(size)
    if known is not None:
        return known
    return values.get("::".join(size.parts)) or values.get(size.parts[-1]) \
        if isinstance(size, Name) else None


def _enumerators(lineage: list[ClassInfo]) -> dict[str, int]:
    """Every enumerator the class and its bases declare, with its value where it is a number.

    ``enum {kSize = 10}; Int_t fMeasures[kSize];`` is an array of ten, and ROOT's layout
    says ten - so a dimension written as an enumerator's name is resolved here rather
    than left to whatever reads the layout.
    """
    found: dict[str, int] = {}
    for info in lineage:
        for decl in info.decl.members:
            if isinstance(decl, EnumDecl):
                _counted_up(decl, info.name, found)
    return found


def _counted_up(decl: EnumDecl, owner: str, found: dict[str, int]) -> None:
    """One enum's enumerators, counted on from the last as C++ counts them, under both the
    name it is written by and the qualified one a macro may write instead."""
    last: int | None = -1
    for name, value in decl.items:
        last = None if last is None else last + 1 if value is None else _constant(value)
        if last is None:
            continue
        for spelled in (name, f"{decl.name}::{name}" if decl.name else f"{owner}::{name}"):
            found.setdefault(spelled, last)


def _template_argument(
    arg: Any, spellings: dict[str, str], program: Program | None = None,
    where: tuple[str, ...] = (),
) -> str:
    """One template argument as C++ writes it: a type, a number, or ``?`` when the argument is
    an expression the layout cannot say (``std::array<int, n>`` of a run-time length)."""
    if isinstance(arg, CType):
        held = "const " if arg.const and program is not None else ""  # which a layout counts
        return held + _spelled(arg, spellings, program, where)
    number = _constant(arg)
    return "?" if number is None else str(number)


def _spelled(
    ctype: CType, spellings: dict[str, str], program: Program | None = None,
    where: tuple[str, ...] = (),
) -> str:
    """A member's type as C++ spells it: the typedef it was written as, its arguments, stars.

    ``program`` resolves a class of the program's written by the bare name as C++'s scope
    rules would at ``where`` - ``B`` to ``edm2::B`` inside ``edm2``, and the bare name
    anywhere the namespace is not - which is given for a data layout and left out for a
    method's signature, whose spellings stay as the program wrote them.
    """
    args = ", ".join(_template_argument(arg, spellings, program, where) for arg in ctype.args)
    name = ctype.written or spellings.get(ctype.name, ctype.name)
    if program is not None:
        name = program.qualified_as(name, where)
    stars = "*" * ctype.pointer + ("const" if ctype.const_pointer else "")
    return (f"{name}<{args}>" if ctype.args else name) + stars

