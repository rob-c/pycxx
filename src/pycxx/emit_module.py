"""A whole macro as a Python module: the top layer of the emitter.

The module starts with the one import every translation has, declares
every name the macro declares at namespace scope - so a function may call
one defined below it, as C++ allows - and then writes the declarations in
the order the macro has them. An unnamed macro's block becomes a function
named after the file, so that every macro is run the same way: by calling
the function of its file's name. At the bottom, ``if __name__ ==
"__main__"`` calls it, so a kept translation runs as a script.
"""

from __future__ import annotations

import re
from collections.abc import Callable as Callable
from typing import Any as Any

from .ctype import CType as CType
from .dialect import active as active
from .emit_expr import zero as zero
from .emit_funcs import noted as noted
from .emit_templates import TemplateEmitter as TemplateEmitter
from .emit_vars import addressable as addressable
from .emit_vars import cell_type as cell_type
from .emit_vars import sized as sized
from .freeops import written_type as written_type
from .nodes import ClassDecl as ClassDecl
from .nodes import DeclStmt as DeclStmt
from .nodes import EnumDecl as EnumDecl
from .nodes import ExprStmt as ExprStmt
from .nodes import Function as Function
from .nodes import Namespace as Namespace
from .nodes import Stmt as Stmt
from .nodes import VarDecl as VarDecl
from .operators import DUNDERS as DUNDERS
from .program import Program as Program
from .symbols import Symbol as Symbol
from .symbols import member_name as member_name
from .symbols import python_name as python_name
from .writer import Writer as Writer

__all__ = ["Translator", "HEADER", "entry_name"]

#: The first lines of every translation, for its file's name and its dialect.
HEADER = [
    "# Translated from {name} by {translator}. Undeclared names are {host}.<name>; the C++",
    "# semantics Python lacks (integer division, printf, cells for &x) are the runtime's.",
    "from {runtime} import *  # noqa: F403",
]


def entry_name(stem: str) -> str:
    """The Python name of the function a macro file runs: its file's name, made an identifier."""
    clean = re.sub(r"\W", "_", stem) or "macro"
    return clean if not clean[0].isdigit() else "_" + clean


class Translator(TemplateEmitter):
    """Everything the emitter does, from the top: :meth:`translate` a whole program."""

    def __init__(self, program: Program, file: str, stem: str) -> None:
        super().__init__(program, file)
        self.stem = stem
        #: What each free function takes: :attr:`~.translation.Translation.functions`.
        self.functions: dict[str, list[list[Any]]] = {}
        self.contexts = []
        self.loops = []
        self.template_names = set()
        #: The template parameters a *class* declares, whose types every instance it makes
        #: is translated with - so a body that asks ``typeid`` of one is answered there, and
        #: only the class's own stand-in cannot name it.
        self.class_template_names: set[str] = set()
        self.namespaces = _namespaces(program.unit.decls)
        self.scope_where = program.unit.where
        self._emitted: set[str] = set()
        self._pending = []
        self.module_statics = []
        self._predeclared_cells: set[str] = set()
        #: How deep :meth:`top` is: a class's nested types are written by it too.
        self._depth = 0
        #: The Python name of the function running the macro runs, once known.
        self.entry: str | None = None
        #: The type the entry returns as the dialect spells it, to print its value and exit with.
        self.entry_returns: str | None = None

    def function_named(self, symbol: Symbol) -> list[Any]:
        if symbol.owner is not None:
            info = self.program.classes.get(symbol.owner)
            return info.methods.get(symbol.name, []) if info is not None else []
        return self.program.overloads(symbol.name)

    # -- the module ----------------------------------------------------------------

    def translate(self) -> Writer:
        dialect = active()
        name = self.file.rsplit("/", 1)[-1]
        for line in HEADER:
            filled = {"translator": dialect.translator, "host": dialect.host}
            self.out.line(line.format(name=name, runtime=dialect.runtime, **filled))
        self.predeclare()
        self._usings()
        self._openings()
        self._predeclare_values()
        for index, decl in enumerate(self.program.order):
            self._instances(index)
            self.top(decl)
        self._instances(len(self.program.order))
        self._unnamed()
        self._footer()
        return self.out

    def _usings(self) -> None:
        """``using namespace A::B;``: the host told to look in ``A.B`` too for the names the
        program does not declare. The standard's are the host's already; a namespace of the
        program's is its own. (``using A::B::C;`` names ``A::B::C`` where ``C`` is read.)"""
        dialect = active()
        for parts, _ in self.program.unit.usings:
            rest = parts[1:] if parts[0] == dialect.host_namespace else parts
            if rest and rest[0] != "std" and rest[0] not in self.namespaces:
                self.out.line(f"use_namespace({dialect.host}, {'.'.join(rest)!r})")

    def _openings(self) -> None:
        """The namespaces the program opens inside the host's own and keeps variables in, made
        before anything is written there."""
        dialect = active()
        paths = (var.namespace for var in self.program.globals.values())
        opened = {".".join(path[1:]) for path in paths
                  if len(path) > 1 and path[0] == dialect.host_namespace}  # fmt: skip
        for path in sorted(opened):
            self.out.line(f"open_namespace({dialect.host}, {path!r})")

    def _instances(self, index: int) -> None:
        """The class templates' instances the declaration at ``index`` is the first to need,
        written before it - each after those it needs - as C++ instantiates them there."""
        templates = self.program.templates
        for key in templates.made:
            if templates.points[key] <= index and key not in self._emitted:
                self._emitted.add(key)
                self.top(self.program.classes[key].decl)

    def predeclare(self) -> None:
        """Every name the macro declares at namespace scope, before any is used."""
        add = self.scope.add
        scoped = [name for name, enum in self.program.enums.items() if enum.scoped]
        for name in [*self.program.classes, *scoped]:
            self.class_symbols[name] = add(Symbol(name, "class", python_name(name)))
        for name, home in self.program.constants.items():
            py = f"{home}.{member_name(name)}" if home else python_name(name)
            add(Symbol(name, "constant", py, CType("int")))
        for name in self.program.functions:
            # ``class WorldMap`` and ``void WorldMap()``: the class keeps the Python name.
            clash = "_function" if name in self.class_symbols else ""
            add(Symbol(name, "function", python_name(name) + clash))
        self._predeclare_globals()
        self._predeclare_writers()

    def _predeclare_writers(self) -> None:
        """Each ``operator<<`` the macro writes a type with, named before ``cout << t`` calls it."""
        for func in self.program.functions.get("operator<<", []):
            kind = written_type(func)
            if kind is not None:
                self.stream_writers[kind] = "ostream_" + python_name(kind.replace("::", "_"))

    def _predeclare_globals(self) -> None:
        add = self.scope.add
        cells = self.program.global_cells
        for name, var in self.program.globals.items():
            cell = name in cells and addressable(var.ctype)
            add(Symbol(name, "global", self._global_python(name, var), var.ctype, cell=cell))

    def _predeclare_values(self) -> None:
        """Give every namespace-scope variable its zero value before any code runs.

        C++ zero-initialises static storage before dynamic initialisation, so a
        constructor that runs earlier may read or write a variable declared
        below it. Binding the names here, in declaration order, keeps the
        module's order for destroying objects at exit while letting a global
        stand in for one whose constructor has yet to run.
        """
        for name, var in self.program.globals.items():
            if id(var) in self.program.class_statics or self._defined_elsewhere(var):
                continue
            symbol = self.lookup(name)
            if symbol is None or symbol.kind != "global":
                continue
            ctype = var.ctype
            if ctype.is_auto or ctype.reference or ctype.dims:
                continue
            value = self._zero_value(ctype)
            if symbol.cell:
                self.out.line(f"{symbol.py} = Cell({value}{cell_type(ctype)})", var.where)
                self._predeclared_cells.add(symbol.py)
            else:
                self.out.line(f"{symbol.py} = {value}", var.where)

    def _zero_value(self, ctype: CType) -> str:
        """What a namespace-scope variable of ``ctype`` holds before its initialiser."""
        if ctype.is_string:
            return "''"
        if ctype.callable:
            return "None"
        if ctype.pointer or ctype.is_smart or ctype.scalar or ctype.is_bool or ctype.floating:
            return zero(ctype)
        return "Unconstructed()"

    def _global_python(self, name: str, var: VarDecl) -> str:
        """What a namespace-scope variable is called in Python.

        A name the host owns - ``ROOT::Internal::RDF::Testing::myInt`` - is that
        namespace's *attribute*: the host object is a plain Python object, so the
        declaration has to assign ``ROOT.Internal.RDF.Testing.myInt`` and not a bare
        module-level ``myInt``, which nothing reads back under the qualified name.
        Any other namespace keeps the flat name: no one addresses it by path.
        """
        where, dialect = var.namespace, active()
        if where and where[0] == dialect.host_namespace:
            return ".".join([dialect.host, *where[1:], python_name(name)])
        return python_name(name)

    def top(self, decl: object) -> None:
        """One declaration at namespace scope, the static locals in it made just before it."""
        self._outermost(lambda: self._top(decl))

    def _outermost(self, write: Callable[[], None]) -> None:
        """What ``write`` writes, preceded - if it is at the top - by its static locals' holders."""
        mark = self.out.mark()
        self._depth += 1
        try:
            write()
        finally:
            self._depth -= 1
        if not self._depth:
            self._statics_at(mark)
            if not self.splicing:
                self.splice_instances(mark)

    def _statics_at(self, mark: int) -> None:
        """The holders of the static locals just written, put at module level at ``mark``."""
        for offset, (line, where) in enumerate(self.module_statics):
            self.out.insert(mark + offset, line, where)
        self.module_statics = []

    def _top(self, decl: object) -> None:
        if isinstance(decl, ClassDecl):
            self.class_def(decl)
        elif isinstance(decl, EnumDecl):
            self.enum_def(decl)
        elif isinstance(decl, DeclStmt):
            self._globals(decl)
        elif isinstance(decl, Function):
            self._free_function(decl)
        elif isinstance(decl, ExprStmt):
            # Run as the module is loaded, as an interpreter runs it as the file is read.
            self.out.blank(2)
            self.expression_statement(decl.expr)

    def declarators(self, decls: list[VarDecl]) -> None:
        if self.scope.kind == "module":
            self._globals(DeclStmt(self.scope_where, decls))
        else:
            for var in decls:
                self.local_variable(var)

    def _globals(self, decl: DeclStmt) -> None:
        if self.out.lines and self.out.lines[-1].startswith(" "):
            self.out.blank(2)
        for var in decl.decls:
            if id(var) in self.program.class_statics or self._defined_elsewhere(var):
                continue
            symbol = self.lookup(var.name)
            assert symbol is not None
            ctype = sized(self.declared_type(var), var)
            symbol.ctype = ctype
            value = self.initial(var, ctype)
            if symbol.py in self._predeclared_cells:
                self.out.line(f"{symbol.py}.value = {value}", var.where)
            else:
                self.write_variable(symbol, value, var)

    def _defined_elsewhere(self, var: VarDecl) -> bool:
        """``extern T x;`` gives no storage: the definition does, here or in another file.

        One of an unknown size could not be made even if it did, so C++'s
        declaration of an array defined elsewhere writes nothing at all.
        """
        if "extern" not in var.storage or var.init is not None or var.args:
            return False
        return self.program.globals.get(var.name) is not var or bool(
            var.ctype.dims and var.ctype.dims[0] is None
        )

    def _free_function(self, decl: Function) -> None:
        if decl.scope and (decl.scope[-1] in self.program.classes or decl.scope_args):
            return
        if decl.name in self._emitted or decl.body is None:
            return
        if decl.kind == "operator":
            self._free_operator(decl)
            return
        self._emitted.add(decl.name)
        symbol = self.lookup(decl.name)
        py = symbol.py if symbol is not None else python_name(decl.name)
        self.out.blank(2)
        self._overload_set(decl, py, self.program.overloads(decl.name))
        self.out.blank()

    def _overload_set(self, decl: Function, py: str, funcs: list[Function]) -> None:
        """A free function's overloads - written for every use, if a template's among them."""
        if any(func.template is not None for func in funcs):
            self.generic(
                lambda: self.overloaded(decl.name, py, funcs, self.function),
                lambda why: self._uninstantiated_function(decl, py, why),
            )
            # ``f["int"]`` from Python - a library naming an instance - is the generic one.
            self.out.line(f"{py} = function_template({py})", decl.where)
        else:
            self.overloaded(decl.name, py, funcs, self.function)
            if decl.name != "main" and not any(func.scope or func.namespace for func in funcs):
                self.functions[py] = noted(py, funcs)
            elif decl.namespace and len(funcs) == 1:
                prototype = noted(py, funcs)[0][6]
                entry = self._candidate(funcs[0], py, False)
                self.out.line(
                    f"{py}.__overload__ = Overloaded({decl.name!r}, {entry}, "
                    f"signatures=(({prototype!r}, False),)).__overload__",
                    decl.where,
                )

    def _uninstantiated_function(self, decl: Function, py: str, why: str) -> None:
        self.out.line(f"def {py}(*args, **kwargs):", decl.where)
        with self.out.indented():
            what = f"the function template {decl.name}"
            self.out.line(f"uninstantiated({what!r}, {why!r})", decl.where)

    def _free_operator(self, decl: Function) -> None:
        """An operator defined outside a class: a function of its own, which ``a == b`` calls
        where the types say it is the one C++ chooses - or a stream's writer."""
        own = next((op.py for op in self.free_ops.get(decl.name, []) if op.func is decl), None)
        if own is None:
            self._stream_operator(decl)
            return
        self.out.blank(2)
        self.function(decl, own)
        self._operator_methods(decl, own)
        self.out.blank()

    def _operator_methods(self, decl: Function, own: str) -> None:
        """Python callers of translated classes need the free overloads on both operands."""
        binary, unary = DUNDERS[decl.name]
        method = unary if len(decl.params) == 1 else binary
        if not method or not method.startswith("__"):
            return
        candidate = self._candidate(decl, own, False)
        for pos, param in enumerate(decl.params):
            name = param.ctype.name
            if name not in self.class_symbols or param.ctype.pointer:
                continue
            if pos and (method.startswith("__i") or name == decl.params[0].ctype.name):
                continue
            target = self.class_symbols[name].py
            self.out.line(
                f"Overloaded.operator({target}, {method!r}, {candidate}, {bool(pos)})",
                decl.where,
            )

    def _stream_operator(self, decl: Function) -> None:
        """``ostream &operator<<(ostream &os, const T &t)``: a function ``cout << t`` calls.

        It is called where the type of what is written says it is a ``T``, and
        for one of the macro's classes the runtime is told of it too, for the
        values whose type the translation cannot see.
        """
        kind = written_type(decl)
        if kind is None:
            raise self.refuse(f"the operator {decl.name[8:]} defined outside a class", decl)
        py = self.stream_writers[kind]
        self.out.blank(2)
        self.function(decl, py)
        if kind in self.program.classes:
            self.out.line(f"stream_formatter({self.class_expr(CType(kind))}, {py})", decl.where)
        self.out.blank()

    def _unnamed(self) -> None:
        block = self.program.unit.unnamed
        if block is None:
            return
        name = entry_name(self.stem)
        func = Function(block.where, name, CType("void"), [], block)
        self.program.cells[id(func)] = self.program.cell_names(self.program.unit)
        self.out.blank(2)
        self._outermost(lambda: self.function(func, name))
        self.entry = name

    def _footer(self) -> None:
        if self.entry is None:
            symbol = self.lookup(self.stem)
            if symbol is not None and symbol.kind == "function":
                self.entry = symbol.py
                returns = self.program.overloads(self.stem)[0].returns
                self.entry_returns = active().spelling(returns)
        if self.entry is None:
            return
        self.out.blank(2)
        self.out.line('if __name__ == "__main__":')
        with self.out.indented():
            self.out.line(f"{self.entry}()")


def _namespaces(decls: list[Stmt]) -> set[str]:
    found: set[str] = set()
    for decl in decls:
        if isinstance(decl, Namespace):
            if decl.name:
                found.update(decl.name.split("::"))
            found |= _namespaces(decl.body)
    return found
