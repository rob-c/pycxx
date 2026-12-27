"""Functions, methods and lambdas as ``def``s; overload sets as one name that dispatches.

A parameter taken by non-const reference to a number is a cell: the caller
hands one over, and the function reads and writes ``.value``. A parameter
whose address the function takes is put in a cell on entry. A global the
function assigns is declared ``global``, and a lambda capturing by
reference and assigning is given ``nonlocal``. Overloads are written as
``f__1``, ``f__2``... and ``f`` becomes an :class:`Overloaded` over them,
choosing by argument count and then by the Python types of the arguments.
"""

from __future__ import annotations

import ast
from collections.abc import Callable as Callable
from typing import Any as Any

from .base import Out as Out
from .base import P as P
from .ctype import STD_TYPEDEFS as STD_TYPEDEFS
from .ctype import CType as CType
from .dialect import active as active
from .emit_expr import is_container as is_container
from .emit_vars import Context as Context
from .emit_vars import VariableEmitter as VariableEmitter
from .emit_vars import _mentions as _mentions
from .emit_vars import _spelling as _spelling
from .emit_vars import addressable as addressable
from .labels import lower as lower
from .nodes import Call as Call
from .nodes import Capture as Capture
from .nodes import Cast as Cast
from .nodes import Expr as Expr
from .nodes import Function as Function
from .nodes import InitList as InitList
from .nodes import Lambda as Lambda
from .nodes import Literal as Literal
from .nodes import Name as Name
from .nodes import Param as Param
from .nodes import Return as Return
from .nodes import Unary as Unary
from .nodes import VarDecl as VarDecl
from .nrvo import candidate as candidate
from .program import by_reference as by_reference
from .program import parameters_key as parameters_key
from .program import walk as walk

__all__ = ["FunctionEmitter", "kind_of", "noted"]

#: The Python the overload dispatcher checks an argument of each kind of parameter against.
KINDS = {"integral": "INTEGRAL", "floating": "REAL", "string": "str", "object": "AN_OBJECT"}


def kind_of(ctype: CType) -> str:
    """What Python type an argument for a ``ctype`` parameter must be, to pick an overload.

    An integral *reference* is integral still - ``f(const int&)`` beside ``f(const double&)``
    is picked by the number the argument is, where a candidate that takes any Python value
    would take the call from both."""
    if ctype.integral:
        return KINDS["integral"]
    if ctype.floating:
        return KINDS["floating"]
    if ctype.is_string:
        return KINDS["string"]
    if _object(ctype):
        return KINDS["object"]
    return "None"


def _arity(func: Function, method: bool) -> tuple[int, int]:
    """How many arguments a candidate takes with and without its defaults, counting ``self``
    for a method - and a variadic one takes any number beyond its own."""
    own = 1 if method else 0
    fewest = own + sum(1 for param in func.params if param.default is None and not param.pack)
    has_pack = any(param.pack for param in func.params)
    most = 255 if (func.variadic or has_pack) else own + len(func.params)
    return fewest, most


def _matched(func: Function, method: bool) -> tuple[list[str], list[str]]:
    """What Python type each parameter takes, and the C++ type each object one is declared
    with - ``None`` for both where anything goes, and ``self`` for a method's first."""
    kinds = [kind_of(param.ctype) for param in func.params]
    declared = [_declared(param.ctype) for param in func.params]
    return (["None", *kinds], ["None", *declared]) if method else (kinds, declared)


def noted(py: str, funcs: list[Function]) -> list[list[Any]]:
    """What each function of an overload set takes, as plain JSON: what the dispatcher is
    written with, and the parameters' types, for the sets a session makes of its programs'."""
    from .emit_classes import _declared_type

    ordered = _ordered(py, funcs)
    notes: list[list[Any]] = []
    for func, name in ordered:
        kinds, declared = _matched(func, False)
        types = [ast.literal_eval(each) for each in declared]
        prototype = ",".join(_declared_type(param.ctype, {}) for param in func.params)
        ret = _declared_type(func.returns, {}) if func.returns is not None else ""
        notes.append(
            [name, *_arity(func, False), kinds, types, parameters_key(func), prototype, ret]
        )
    return notes


def _ordered(py: str, funcs: list[Function]) -> list[tuple[Function, str]]:
    """An overload set in the order it is tried, each function with its Python name: the
    set's own for the only one."""
    if len(funcs) == 1:
        return [(funcs[0], py)]
    # A mutable receiver prefers its non-const overload when the parameters tie.
    ordered = sorted(funcs, key=lambda f: (_specificity(f), f.const))
    return [(func, f"{py}__{index}") for index, func in enumerate(ordered, start=1)]


def _listed(names: list[str]) -> str:
    """A tuple of names as Python writes one: a single element keeps its trailing comma."""
    return f"({', '.join(names)}{',' if len(names) == 1 else ''})"


def _declared(ctype: CType) -> str:
    """The C++ type an object parameter is declared with, as the dispatcher compares it.

    A parameter of any other kind is ``None``: a number's and a string's Python kind
    already tells them apart, and a type this emitter could not name would be a name
    the generated module might not have.
    """
    return repr(_spelling(ctype)) if _object(ctype) and ctype.name else "None"


def _object(ctype: CType) -> bool:
    """Is a ``ctype`` parameter an object - held, referred or pointed to - which no number and
    no string is, short of a string class a C string converts to?"""
    if ctype.name in active().string_classes or ctype.dims:
        return False
    return ctype.is_object_pointer or (ctype.is_class and not ctype.pointer)


class FunctionEmitter(VariableEmitter):
    """The emitter's layer for functions."""

    def parameters(self, params: list[Param], method: bool) -> list[str]:
        """The Python parameter list, declaring each parameter in the scope just opened.

        A default C++ works out at each call - a call, an increment, a variable, an object
        - is ``UNGIVEN`` in the list and given its value as the body starts
        (:meth:`given_defaults`): Python works a default out once, as the function is
        defined, and would share one object among the calls."""
        items = ["self"] if method else []
        cells = self.cell_names()
        self.deferred: list[tuple[str, str, Param]] = []
        for index, param in enumerate(params):
            name = param.name or f"arg{index}"
            if param.pack:
                symbol = self.declare(name, "param", CType("auto"), cell=False, pack=param.ctype)
                items.append("*" + symbol.py)
                continue
            default = self._default(name, param) if param.default is not None else None
            cell = by_reference(param.ctype) or (name in cells and addressable(param.ctype))
            symbol = self.declare(name, "param", param.ctype.value(), cell=cell)
            if default is not None and self._put_off(param, default):
                self.deferred.append((symbol.py, default, param))
                default = "UNGIVEN"
            items.append(symbol.py + ("" if default is None else "=" + default))
        return items

    def _put_off(self, param: Param, default: str) -> bool:
        """Is a default given in the body rather than in the list?

        One C++ works out at each call is - a call, an increment, a variable, an object.
        So is one ROOT's inheritance chain answers with ``self``, ``kIterForward`` being a
        name a macro's class inherits: the list is built as the class is defined, where
        there is no ``self`` to ask, and C++ reads the default in the class's own scope.
        """
        return (not self._constant(param.default) or _mentions(default, "self")
                or self.generic_type(param.ctype))  # fmt: skip

    def _constant(self, node: Expr | None) -> bool:
        """Is a default the same at every call: a literal, or a name of a constant?"""
        if isinstance(node, Unary) and node.op in ("-", "+", "~", "!"):
            return self._constant(node.operand)
        if isinstance(node, Literal):
            return True
        if not isinstance(node, Name):
            return False
        symbol = self.symbol(node)
        variable = symbol is not None and symbol.kind in ("local", "param", "global", "field",
                                                          "static", "member")  # fmt: skip
        return not variable or bool(symbol is not None and symbol.ctype is not None
                                    and symbol.ctype.const)  # fmt: skip

    def given_defaults(self) -> None:
        """Each default put off to the call, given as the body starts."""
        for py, default, param in self.deferred:
            self.out.line(f"if {py} is UNGIVEN: {py} = {default}", param.where)
        self.deferred = []

    def _default(self, name: str, param: Param) -> str:
        """A parameter's default: ``std::vector<bool> opt = {1, 1}`` is a vector, as a
        variable braced so is, and anything else what storing it into the type makes."""
        ctype = param.ctype.value()
        assert param.default is not None
        if isinstance(param.default, InitList) and ctype.is_class and not ctype.pointer:
            braced = VarDecl(param.where, name, ctype, init=param.default, style="=")
            return self.initial(braced, ctype)
        return self.store(ctype, param.default)

    def function(
        self,
        func: Function,
        py: str,
        method: bool = False,
        decorator: str | None = None,
        prologue: Callable[[], None] | None = None,
        epilogue: Callable[[], None] | None = None,
    ) -> None:
        """``def py(...):`` and the body of ``func``, in a scope of its own."""
        context = Context(func, func.returns if func.kind != "constructor" else None)
        context.nrvo_candidate = candidate(func, self.program, method)
        context.cells = self.program.cell_names(func)
        self.contexts.append(context)
        try:
            with self.scoped("function", function=func):
                self._function_body(func, py, method, decorator, prologue, epilogue)
        finally:
            self.contexts.pop()

    def _function_body(
        self,
        func: Function,
        py: str,
        method: bool,
        decorator: str | None,
        prologue: Callable[[], None] | None,
        epilogue: Callable[[], None] | None = None,
    ) -> None:
        context = self.contexts[-1]
        template = set(func.template or [])
        self.template_names |= template
        params = self.parameters(func.params, method)
        receiver = func.friend_receiver
        if receiver is not None and receiver.name:
            self.declare(receiver.name, "param", receiver.ctype).py = "self"
        if func.variadic:
            params.append("*varargs")
        params.extend(self._value_parameters(func, "*varargs" in params))
        if decorator:
            self.out.line(decorator, func.where)
        self.out.line(f"def {py}({', '.join(params)}):", func.where)
        with self.out.indented():
            head = self.out.mark()
            self.given_defaults()
            # Concrete template instances already convert their arguments at the call site.
            if not self.splicing:
                self._convert_scalars(func.params)
            self._wrap_parameters(func.params)
            if not template:
                self._vector_parameters(func.params)
            self._deduce_values(func)
            if prologue is not None:
                prologue()
            assert func.body is not None, "only a function with a body is written"
            lower(func.body, self.refuse)
            self.statements(func.body.body)
            self._declare_scopes(context, head, func)
            if epilogue is not None:
                epilogue()
        self.template_names -= template
        if func.kind != "constructor":
            self._carried(context, py, func.where)

    def _value_parameters(self, func: Function, starred: bool) -> list[str]:
        """``template <unsigned N>``: ``N`` as a keyword the call's ``f<3>(...)`` gives."""
        if not func.values:
            return []
        items = [] if starred else ["*"]
        for param in func.values:
            symbol = self.declare(str(param.name), "param", param.ctype.value())
            default = self.value(param.default) if param.default is not None else "None"
            items.append(f"{symbol.py}={default}")
        return items

    def _deduce_values(self, func: Function) -> None:
        """A value parameter no call gave is deduced, as C++ deduces it, from an array's size."""
        for value in func.values:
            source = next((p for p in func.params if _sized_by(p, str(value.name))), None)
            if source is None:
                continue
            own, array = self.lookup(str(value.name)), self.lookup(source.name or "")
            assert own is not None and array is not None
            self.out.line(f"if {own.py} is None:", value.where)
            with self.out.indented():
                self.out.line(f"{own.py} = len({array.py})", value.where)

    def _convert_scalars(self, params: list[Param]) -> None:
        """Python bool is a subclass of int. A C++ value parameter has its declared type."""
        for index, param in enumerate(params):
            t = param.ctype
            if t.dims or t.pointer or t.reference or param.pack:
                continue
            symbol = self.lookup(param.name or f"arg{index}")
            if symbol is None:
                continue
            name = symbol.py
            if t.callable and t.name == "function":
                self.out.line(f"Overloaded.function_pointer({name})", param.where)
            elif t.name == "bool":
                self.out.line(f"{name} = Overloaded.boolean({name})", param.where)
            elif t.name == "int":
                line = f"if {name} is True or {name} is False: {name} = int({name})"
                self.out.line(line, param.where)

    def _wrap_parameters(self, params: list[Param]) -> None:
        """A parameter passed by value whose address is taken goes into a cell on entry; one
        of a dialect's string classes handed a string is built from it, as C++ converts the
        argument."""
        strings = active().string_classes
        for param in params:
            symbol = self.lookup(param.name or "")
            if symbol is not None and symbol.cell and not by_reference(param.ctype):
                self.out.line(f"{symbol.py} = Cell({symbol.py})", param.where)
            elif symbol is not None and param.ctype.pointer and param.ctype.reference:
                self.out.line(
                    f"if hasattr(type({symbol.py}), '_cxx_layout_'): "
                    "raise TypeError('A pointer reference requires mutable pointer storage.')",
                    param.where,
                )
            elif symbol is not None and param.ctype.name in strings and not param.ctype.pointer:
                made = self.host_name(param.ctype.name.split("::"))
                line = f"if isinstance({symbol.py}, str): {symbol.py} = {made}({symbol.py})"
                self.out.line(line, param.where)

    def _vector_parameters(self, params: list[Param]) -> None:
        """Only value and const reference parameters can bind a temporary vector."""
        for param in params:
            t = param.ctype
            if t.name != "std::vector" and t.name not in active().vector_spellings:
                continue
            if t.pointer or t.dims or (t.reference and not t.const):
                continue
            symbol = self.lookup(param.name or "")
            if symbol is not None:
                name = symbol.py
                line = f"if isinstance({name}, (list, tuple, range)): "
                self.out.line(
                    line + f"{name} = Overloaded.vector({self.class_expr(t)}, {name})",
                    param.where,
                )

    def _container_parameters(self, params: list[Param]) -> None:
        """A lambda's parameter of a standard container handed the list a braced list becomes
        is that container, which is the ``initializer_list`` constructor C++ picks for it.

        A function's call site converts instead, where the parameter's type is written down;
        a lambda's call site has no signature to read, so the conversion is made in the body.
        """
        for param in params:
            symbol = self.lookup(param.name or "")
            if symbol is not None and _receives_a_list(param.ctype):
                self._container_parameter(param, symbol.py)

    def _container_parameter(self, param: Param, name: str) -> None:
        """One lambda parameter taken as a standard container, with its own elements built."""
        made = self.class_expr(param.ctype)
        values = self._list_elements(param.ctype, name)
        line = f"if isinstance({name}, list): {name} = {made}({values})"
        self.out.line(line, param.where)

    def _list_elements(self, ctype: CType, name: str) -> str:
        """A list as the container's elements: a class of the program's built from each row."""
        first = ctype.args[0] if len(ctype.args) == 1 else None
        own = (
            isinstance(first, CType)
            and not is_container(first)
            and self.own_class(first) is not None
        )
        if not own:
            return name
        made = self.class_expr(first)
        return f"[{made}(*item) if isinstance(item, list) else item for item in {name}]"

    def _declare_scopes(self, context: Context, head: int, node: Any) -> None:
        if context.nonlocals:
            names = ", ".join(sorted(context.nonlocals))
            self.out.insert(head, f"nonlocal {names}", node.where)
        # a variable of a namespace that is an object is an attribute, which needs no saying
        declared = sorted(name for name in context.globals if name.isidentifier())
        if declared:
            self.out.insert(head, f"global {', '.join(declared)}", node.where)

    # -- overloads ---------------------------------------------------------------

    def overloaded(
        self,
        name: str,
        py: str,
        funcs: list[Function],
        emit: Callable[[Function, str], None],
        method: bool = False,
        static: bool = False,
    ) -> None:
        """Every function of an overload set, and the dispatcher that chooses between them."""
        if len(funcs) == 1:
            emit(funcs[0], py)
            return
        from .emit_classes import _declared_type

        candidates = []
        signatures = []
        protos = []
        for func, each in _ordered(py, funcs):
            spellings = self.program.templates.spellings
            params = [_declared_type(p.ctype, spellings) for p in func.params]
            signatures.append((",".join(params), bool(func.const)))
            named = [
                f"{ptype} {p.name}" if p.name else ptype
                for ptype, p in zip(params, func.params, strict=True)
            ]
            ret = _declared_type(func.returns, spellings) if func.returns is not None else "void"
            qual = f"{self.scope.klass}::{func.name}" if self.scope.klass else func.name
            protos.append(f"{ret} {qual}({', '.join(named)})")
            emit(func, each)
            self.out.blank()
            candidates.append(self._candidate(func, each, method))
        doc = "\n".join(protos)
        extra = ", static=True" if static else ""
        self.out.line(
            f"{py} = Overloaded({name!r}, {', '.join(candidates)}, "
            f"signatures={tuple(signatures)!r}, doc={doc!r}{extra})",
            funcs[0].where,
        )

    @staticmethod
    def _candidate(func: Function, py: str, method: bool) -> str:
        """``(f__1, fewest, most, kinds, declared)``, counting ``self`` for a method."""
        fewest, most = _arity(func, method)
        kinds, declared = _matched(func, method)
        return f"({py}, {fewest}, {most}, {_listed(kinds)}, {_listed(declared)})"

    # -- lambdas -----------------------------------------------------------------

    def lambda_(self, node: Lambda) -> Out:
        """A lambda as a ``def`` written just before the statement that uses it."""
        py = self.fresh("lambda")
        outer_cells = self.cell_names()
        inits = self._initialised(node)
        context = Context(node, node.returns, kind="lambda", cells=set(outer_cells))
        self.contexts.append(context)
        try:
            with self.scoped("function", function=node):
                params = self.parameters(node.params, False)
                params.extend(self._captured(node))
                for capture, value in inits:
                    ctype = self.typeof(capture.init) if capture.init is not None else None
                    symbol = self.declare(capture.name, "param", ctype)
                    shared = self._shared_cell(capture)
                    if shared is not None:  # ``[&i = n]``: the *same* cell ``n`` is
                        symbol.cell = True
                        value = shared
                    elif node.mutable or capture.byref:
                        symbol.cell = True
                        value = f"Cell({value})"
                    params.append(f"{symbol.py}={value}")
                self.out.line(f"def {py}({', '.join(params)}):", node.where)
                with self.out.indented():
                    self._lambda_body(node, context)
                self._note_parameters(py, node)
                self._carried(context, py, node.where)
        finally:
            self.contexts.pop()
        if node.params:
            signature = tuple((self.spelled(p.ctype), by_reference(p.ctype)) for p in node.params)
            self.out.line(f"{py}.__cpp_parameters__ = {signature!r}", node.where)
        result = _lambda_return(node)
        if result:
            self.out.line(f"{py}.__cpp_return_type__ = {result!r}", node.where)
        return py, P.ATOM

    def _note_parameters(self, py: str, node: Lambda) -> None:
        """``__cpp_parameters__``: the C++ type each parameter is declared with.

        A lambda is a local ``def``, so nothing but this line says what its parameters'
        types are - and a caller that must make a value of one (an ``Aggregate``'s ``U()``)
        has no other way to learn it.
        """
        from .emit_classes import _declared_type

        types = tuple(_declared_type(param.ctype, {}) for param in node.params)
        self.out.line(f"{py}.__cpp_parameters__ = {types!r}")

    def _carried(self, context: Context, py: str, where: Any) -> None:
        """Say what the function answers with, for a library that asks it.

        A C++ caller reads a lambda's return type off its signature - ROOT's frames write a
        column of the type ROOT's own compilation deduced - and the translation keeps no
        signature, so the type is written beside the ``def`` as the answer to a question the
        Python itself can be asked.
        """
        found = context.carried()
        if found is not None:
            self.out.line(f"{py}.__cxx_returns__ = {_answered(found)!r}", where)

    def _lambda_body(self, node: Lambda, context: Context) -> None:
        """A lambda's statements, with no loop around them for ``break`` to leave."""
        head = self.out.mark()
        self.given_defaults()
        self._wrap_parameters(node.params)
        self._container_parameters(node.params)
        lower(node.body, self.refuse)
        self.loops, saved = [], self.loops
        try:
            self.statements(node.body.body)
        finally:
            self.loops = saved
        self._declare_scopes(context, head, node)

    def _initialised(self, node: Lambda) -> list[tuple[Capture, str]]:
        """``[n = expr]``: each new name and its value, worked out where the lambda is made -
        bound as a default, as ``[x]`` is. A ``mutable`` lambda keeps a change to one for its
        next call, which a default does not, so a mutable lambda's capture is bound as a
        :class:`~cppstd.cells.Cell` instead and every use of it goes through ``.value``.
        """
        return [(capture, self.value(capture.init)) for capture in node.captures
                if capture.init is not None]  # fmt: skip

    def _shared_cell(self, capture: Any) -> str | None:
        """What a ``[&i = name]`` capture shares, when it shares something.

        A local of the macro's is shared through the cell it became. A name written with a
        namespace - ``ROOT::Internal::RDF::Testing::myInt`` - is the kit's own global, which
        the namespace holds as a cell already, so the expression itself is what is bound.
        """
        init = capture.init
        if not isinstance(init, Name):
            return None
        found = self.symbol(init)
        if found is not None:
            return found.py if found.cell else None
        return self.value(init) if len(init.parts) > 1 else None

    def _captured(self, node: Lambda) -> list[str]:
        """``[x]`` and ``[=]`` capture by value: bound now, as a default, not looked up later."""
        found: list[str] = []
        taken = {"=", "&", "this"}
        for capture in node.captures:
            taken.add(capture.name)
            if capture.byref or capture.init is not None or capture.name in ("=", "&", "this"):
                continue
            symbol = self.lookup(capture.name)
            if symbol is not None and symbol.kind in ("local", "param") and not symbol.cell:
                found.append(f"{symbol.py}={symbol.py}")
        if any(capture.name == "=" for capture in node.captures):
            own = self.contexts[-1].declared
            for name in _referenced_names(node.body):
                if name in taken:
                    continue
                taken.add(name)
                symbol = self.lookup(name)
                if (
                    symbol is not None
                    and id(symbol) not in own
                    and symbol.kind in ("local", "param")
                    and not symbol.cell
                ):
                    found.append(f"{symbol.py}={symbol.py}")
        return found


def _referenced_names(node: Any) -> list[str]:
    """The unqualified names a lambda body mentions, each once, for a default capture."""
    names: list[str] = []
    for child in walk(node):
        if isinstance(child, Name) and len(child.parts) == 1 and child.parts[0] not in names:
            names.append(child.parts[0])
    return names


def _lambda_return(node: Lambda) -> str | None:
    """An explicit scalar result survives even when a cast needs no Python operation."""
    result = node.returns
    if result is None and len(node.body.body) == 1:
        statement = node.body.body[0]
        value = statement.value if isinstance(statement, Return) else None
        if isinstance(value, Call) and isinstance(value.func, Name):
            return STD_TYPEDEFS.get("::".join(value.func.parts))
        if isinstance(value, Cast):
            result = value.ctype
    if result is None or result.pointer or result.reference:
        return None
    return result.name if result.integral or result.floating else None


def _answered(ctype: CType) -> str:
    """A type as C++ spells it, which is how a library names it: the typedef it was written
    as, its template arguments and its stars - ``ROOT::VecOps::RVec<float>``, ``Float_t``."""
    args = ", ".join(_answered(each) if isinstance(each, CType) else str(each)
                     for each in ctype.args)  # fmt: skip
    name = ctype.written or ctype.name
    spelled = f"{name}<{args}>" if ctype.args else name
    return spelled + "*" * ctype.pointer


def _receives_a_list(ctype: CType) -> bool:
    """Is a parameter of this type built from a braced list: a standard container, by value?"""
    return is_container(ctype) and not ctype.pointer and not ctype.dims and not ctype.reference


def _sized_by(param: Param, name: str) -> bool:
    """Is ``param`` an array whose first dimension is the template parameter ``name``?"""
    dims = param.ctype.dims
    return bool(dims) and isinstance(dims[0], Name) and dims[0].parts == [name]


def _specificity(func: Function) -> tuple[int, ...]:
    """Overloads with integer parameters are tried before ones taking any number."""
    return tuple(0 if kind_of(p.ctype) == "INTEGRAL" else 1 for p in func.params)
