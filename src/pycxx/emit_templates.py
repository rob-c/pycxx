"""Calls of function templates, each made a call of the instance for its template arguments.

``twice(2.5)`` of ``template <class T> T twice(T x)`` calls ``twice<double>``,
an instance written as a function of its own, ``twice__double``, the first
time a call needs it: its arguments given in the call's ``<...>``, or deduced
from the types of the call's arguments as C++ deduces them, or the template's
defaults. It is written at module level, before the declaration that first
calls it, with any class instance it is the first to need before it. A call
whose template arguments cannot all be worked out - an argument of a type
the translator does not know - calls the template itself, written once for
every such use (:meth:`~.emit_classes.ClassEmitter.generic`).

That stand-in is the template's alone. A template beside other functions of
its name - ROOT's ``generate<T>(T *&)`` beside ``generate(void *, TClass *)``
- is the one a call names only where no other function of the name takes the
call: ``generate(p)`` is the template, ``generate(void *, TClass *)`` taking
two arguments where the call passes one, and the others are written as they
are. Written once for every set of arguments, the template has no
``typeid(T)`` to write and refuses its own uses, but a call that is the other
function's still reaches it.

What binds a call to a function of a name is the arguments', not only their
number: ``test_value(in, ref)`` of ``test_value(const std::string &, const
char *)`` passes a ``char *`` where the template ``test_value(T, V)`` would
take it as ``V`` and ask for ``std::numeric_limits<char *>`` - no such thing.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from typing import Any as Any

from .base import Out as Out
from .base import P as P
from .ctype import CType as CType
from .dialect import active as active
from .emit_classes import ClassEmitter as ClassEmitter
from .emit_funcs import _ordered as _ordered
from .emit_funcs import kind_of as kind_of
from .instantiate import Known as Known
from .instantiate import _specificity as _specificity
from .instantiate import deduce_call as deduce_call
from .instantiate import most_specialised as most_specialised
from .instantiate import ordering_pattern as ordering_pattern
from .nodes import Call as Call
from .nodes import Expr as Expr
from .nodes import Fold as Fold
from .nodes import Function as Function
from .nodes import Literal as Literal
from .nodes import Member as Member
from .nodes import Name as Name
from .nodes import SizeOf as SizeOf
from .program import walk as walk
from .sizes import size_of as size_of
from .substitute import substituted as substituted
from .symbols import Scope as Scope
from .symbols import Symbol as Symbol
from .symbols import python_name as python_name
from .writer import Writer as Writer

__all__ = ["TemplateEmitter"]


def _typed_in_body(func: Function) -> set[str]:
    """Every name a type written in ``func``'s body mentions - ``sizeof(F)``'s ``F``, the
    ``F`` of ``F value;`` - whose meaning only an instance's argument gives."""
    names: set[str] = set()
    for node in walk(func.body) if func.body is not None else ():
        ctype = getattr(node, "ctype", None)
        if isinstance(ctype, CType):
            names |= _type_names(ctype)
    return names


def _type_names(ctype: CType) -> set[str]:
    """A type's own name and every argument's, at any depth."""
    found = {ctype.name, ctype.name.split("::")[0]}
    for arg in ctype.args:
        if isinstance(arg, CType):
            found |= _type_names(arg)
    return found


def _run_typed(value: Any) -> bool:
    """Is this argument of a template the type the run carries - ``auto``, which a callable's
    own argument's type is bound to? It names nothing, so it is no type to check."""
    return isinstance(value, CType) and value.name == "auto" and not value.args


def _takes(func: Function, count: int) -> bool:
    """Can ``func`` be called with ``count`` arguments: as many as its parameters, or fewer
    where the ones left out have defaults."""
    fewest = sum(1 for param in func.params if param.default is None)
    most = 255 if func.variadic else len(func.params)
    return fewest <= count <= most


def _binds(func: Function, given: list[CType | None]) -> bool:
    """Can arguments of the types ``given`` be passed to the parameters of ``func``, each to
    the parameter it is the argument of - one whose type the translator does not know may
    be, and one whose type is the function's own template parameter takes anything, as
    C++ deduces that parameter from whatever the argument is."""
    names = set(func.template or [])
    return all(
        arg is None
        or _run_typed(arg)
        or param.ctype.name in names
        or _passes(param.ctype, arg)
        for param, arg in zip(func.params, given, strict=False)
    )


def _fits(func: Function, given: list[CType | None]) -> bool:
    """Does a call of the arguments ``given`` reach ``func`` at all."""
    return _takes(func, len(given)) and _binds(func, given)


def _fitting(
    funcs: list[Function], given: list[CType | None], templated: bool
) -> list[Function]:
    """The functions of ``funcs`` a call of the arguments ``given`` reaches: the templates with
    a body, or the ones that are no templates, since a body is what makes a template one here."""
    return [func for func in funcs if _is_template(func) is templated and _fits(func, given)]


def _is_template(func: Function) -> bool:
    """Is ``func`` a function template with a body: the kind a call of its name instantiates.
    A full specialisation writes no template parameters - ``template <>`` - and is an
    ordinary function with concrete ones, which C++ prefers over a template, not a
    template that vacuously deduces against any call."""
    return bool(func.template) and bool(func.body)


def _sole_template(func: Function) -> Function | None:
    """The one function of a name, if that is a template with a body."""
    return func if _is_template(func) else None


def _passes(param: CType, arg: CType) -> bool:
    """Does an argument of type ``arg`` pass for a parameter of type ``param``: what the run's
    overload dispatcher compares, and a number of either kind for a number, as C++ converts
    one, and a C string for a string class, which it converts to."""
    wanted, came = kind_of(param), kind_of(arg)
    if "None" in (wanted, came):
        return True
    numbers = (kind_of(CType("int")), kind_of(CType("double")))
    return wanted == came or (wanted in numbers and came in numbers)


def _same_exact_type(param: CType, arg: CType) -> bool:
    """Whether a parameter and argument name the same type, including a vector's alias."""
    if param.pointer != arg.pointer or param.dims != arg.dims:
        return False
    one, other = _vector_family(param), _vector_family(arg)
    if one is not None or other is not None:
        return one == other
    return param.name == arg.name


def _vector_family(ctype: CType) -> tuple[str, str] | None:
    """The dialect vector and element a type names, by template spelling or alias."""
    dialect = active()
    family, _, name = ctype.name.rpartition("::")
    if family == "std" or (family and family not in dialect.vector_namespaces):
        return None
    if name in dialect.vector_aliases:
        return dialect.vector or "vector", dialect.vector_aliases[name]
    if name == dialect.vector and len(ctype.args) == 1 and isinstance(ctype.args[0], CType):
        return name, ctype.args[0].name
    return None


def _taking_exactly(funcs: list[Function], given: list[CType | None]) -> bool:
    """Does one of the name's ordinary functions take these arguments as they stand, every
    type its own, with no conversion?  C++ prefers such a function to a template that also
    fits, but not one a number merely converts into: there the template's exact deduction
    is the better match, and the template is the call's - ``name(1)`` of a ``name(double)``
    specialisation beside ``template <typename T> name(T)`` is the primary's, ``any``.
    A full specialisation is no veto: the template it is of deduces the call, and the
    instance that makes is the specialisation's own body, which is C++'s pick."""
    return any(
        not _is_template(func)
        and func.specialises is None
        and _takes(func, len(given))
        and all(
            one is not None and _same_exact_type(param.ctype, one)
            for param, one in zip(func.params, given, strict=False)
        )
        for func in funcs
    )


#: The integral types C++ promotes to ``int`` - or, being already that wide, to
#: ``unsigned int`` - where a call passes them to such a parameter.
PROMOTED = {
    "bool": "int",
    "char": "int",
    "signed char": "int",
    "unsigned char": "int",
    "short": "int",
    "short int": "int",
    "unsigned short": "int",
    "unsigned short int": "int",
    "unsigned": "unsigned int",
}


def _conversion(param: CType, arg: CType) -> int | None:
    """What a call of an argument of type ``arg`` costs for a parameter of type ``param``,
    as C++ ranks the implicit conversion sequences: 0 when the argument already is the
    parameter's type, 1 for a promotion - a ``char`` is an ``int``, a ``float`` a
    ``double`` - and 2 for the other conversions between numbers.

    ``None`` is an argument whose conversion no rank here can speak of: one that is no
    number for a number, a pointer for anything but a pointer of its own type, or an
    argument a mutable reference cannot be bound to.  Two ranks are only compared where
    both are known, since a class or a pointer converts by rules this does not weigh.

    The rank is what tells ``increment(ev, value)`` of ``void increment(long, bool &)``
    from the template beside it: the template converts the first argument exactly as the
    ordinary function does, so the two sequences are indistinguishable and C++'s own
    tie-break - the function that is no template - takes the call.
    """
    if _same_exact_type(param, arg):
        return 0
    if param.is_string and arg.is_string:
        return 1
    if param.pointer or param.dims or arg.pointer or arg.dims:
        return None
    if param.reference and not param.const:
        # A mutable reference is bound to the argument itself, which C++ converts for no
        # parameter: a ``float`` is no ``bool &``, however readily it is a ``bool``.
        return None
    if not (param.arithmetic and arg.arithmetic):
        return None
    if PROMOTED.get(arg.name) == param.name or (arg.name == "float" and param.name == "double"):
        return 1
    return 2


def _costs(params: list[Any], given: list[CType | None]) -> list[int] | None:
    """The rank of each argument's conversion for the parameters ``params``, or ``None``
    when one of them does not pass."""
    costs: list[int] = []
    for param, arg in zip(params, given, strict=False):
        if arg is None:
            return None
        cost = _conversion(param.ctype if hasattr(param, "ctype") else param, arg)
        if cost is None:
            return None
        costs.append(cost)
    return costs


def _sole_best(ranked: list[tuple[list[int], Function]]) -> Function | None:
    """The one function whose conversion ranks are as good as every other's, or ``None``
    where none is or two tie: C++ refuses a call two candidates rank alike for."""
    best = [
        func
        for costs, func in ranked
        if all(
            each <= mine for other, _ in ranked for each, mine in zip(costs, other, strict=False)
        )
    ]
    return best[0] if len(best) == 1 else None


def _more_specialised(func: Function) -> int:
    """How much of its parameters a template fixes, for the partial ordering that chooses
    among template overloads which all deduce: ``vector<NestedCont>&`` fixes more of its
    argument than ``NestedCont&``, so a call with a vector names the first."""
    return _specificity([param.ctype for param in func.params])


def _qualified_candidates(funcs: list[Function], given: list[CType | None]) -> list[Function]:
    """For T* versus const T*, a mutable pointer needs no conversion for the first."""

    def conversions(func: Function) -> set[int]:
        return {
            i
            for i, (p, t) in enumerate(zip(func.params, given, strict=False))
            if t is not None and t.pointer and not t.const and p.ctype.pointer and p.ctype.const
        }

    costs = {f: conversions(f) for f in funcs}
    return [f for f in funcs if not any(cost < costs[f] for cost in costs.values())]


class TemplateEmitter(ClassEmitter):
    """The emitter's layer for instances of function templates."""

    #: How deep the declaration being written is: a class's nested types are written too.
    _depth: int
    #: The instances asked for while the declaration at the top is written, to go before it,
    #: each with the class it is a member template of, if it is one.
    _pending: list[tuple[Function, str | None]]
    #: Whether instances are being written: what they ask for is written with them.
    splicing = False

    def _template_of(
        self, func: Name, symbol: Symbol | None, given: list[CType | None]
    ) -> Function | None:
        """The function template a call of ``symbol`` and the arguments ``given`` calls: the
        one template of its name that takes the call as it is - ``generate(p)`` of
        ``generate<T>(T *&)`` beside ``generate(void *, TClass *)`` is the template, ``T``
        deduced from ``p`` - a template with a body, since only the run chooses between a
        set's ordinary functions."""
        if symbol is None or symbol.kind not in ("function", "static", "method", "member"):
            return None
        return self._template_taking(func, self.function_named(symbol), given)

    def _template_taking(
        self, func: Name | Member, funcs: list[Function], given: list[CType | None]
    ) -> Function | None:
        """The one template among ``funcs`` a call of the arguments ``given`` names: a
        template with a body, and where the name has several the one whose parameters
        deduce from those arguments, as C++ refuses a template overload its deduction
        cannot run - so ``fillHistoNestedAssoCont(vector<NestedCont>&)`` is the call with a
        vector and ``fillHistoNestedAssoCont(NestedCont&)`` the call with a map - with the
        most specialized of them where more than one deduces. None of the name's ordinary
        functions may take the arguments as they stand, which C++ prefers to a template,
        or ``test_value(in, ref)`` of ``test_value(const std::string &, const char *)``
        would be the template, a ``V`` no ``numeric_limits`` is written for; and an
        argument whose type the translator cannot name leaves the ranking unable to say,
        so there the ordinary function that takes them at all is preferred, as the run's
        own dispatcher prefers it by kind."""
        if len(funcs) == 1:
            return _sole_template(funcs[0])
        if func.targs is None and self._taken_by_ordinary(funcs, given):
            return None
        if func.targs is None and self._no_worse_than_a_template(funcs, given):
            return None
        fitting = _fitting(funcs, given, True)
        if not fitting:
            return None
        return self._the_deducing(func, fitting, given)

    @staticmethod
    def _taken_by_ordinary(funcs: list[Function], given: list[CType | None]) -> bool:
        """Is the call an ordinary function's, which C++ prefers to a template - one that
        takes the arguments as they stand, or, where an argument's type cannot be named,
        one that takes them at all?"""
        if _taking_exactly(funcs, given):
            return True
        return any(one is None or _run_typed(one) for one in given) and bool(
            _fitting(funcs, given, False)
        )

    def _no_worse_than_a_template(
        self, funcs: list[Function], given: list[CType | None]
    ) -> bool:
        """Is one of the name's ordinary functions a call's no worse than the template that
        would make it, argument by argument?  C++ ranks each argument's conversion and
        prefers the ordinary function where the template is better at none of them - the
        tie-break ``_taking_exactly`` cannot make, since it asks for every type its own,
        and ``increment(ev, value)`` of ``void increment(long, bool &)`` beside ``template
        <class T> void increment(long, T &)`` converts its first argument just as the
        template does.  A template whose parameters do not deduce from the call is no
        candidate at all, and one that needs a conversion the ordinary function does not
        leaves the call the template's, as ``name(1)`` of ``name(double)`` beside
        ``template <class T> name(T)`` is."""
        return self._ordinary_taking(funcs, given) is not None

    def _ordinary_taking(
        self, funcs: list[Function], given: list[CType | None]
    ) -> Function | None:
        """The ordinary function a call of the arguments ``given`` is C++'s, among a name's
        templates and its ordinary functions: the one whose conversion of every argument is
        no worse than any other ordinary function's and than the template's that would make
        the call - ``None`` where the template is the better match, or where two ordinary
        functions tie.

        Naming it here is what makes the call its own function's - ``increment__1(ev,
        value)`` rather than the run's dispatcher, which answers the same function for
        seven microseconds a call where the call itself costs thirty nanoseconds."""
        templates = [func for func in funcs if _is_template(func)]
        if not templates:
            return None
        ranked = [
            (costs, func)
            for func in funcs
            if not _is_template(func) and func.specialises is None and _fits(func, given)
            if (costs := _costs(func.params, given)) is not None
        ]
        chosen = _sole_best(ranked)
        if chosen is None:
            return None
        mine = _costs(chosen.params, given)
        if mine is None:
            return None
        known = self.program.templates.arguments
        if all(self._no_better(mine, known, given, one) for one in templates):
            return chosen
        return None

    def _no_better(
        self,
        mine: list[int],
        known: Known,
        given: list[CType | None],
        template: Function,
    ) -> bool:
        """Is the template no better a match than the ordinary function's ranks ``mine``?"""
        bindings = deduce_call(template, [], given, known)
        if bindings is None:
            return True
        params = [substituted(param.ctype, bindings) for param in template.params]
        costs = _costs(params, given)
        if costs is None:
            return True
        return all(ours <= theirs for ours, theirs in zip(mine, costs, strict=False))

    def _the_deducing(
        self, func: Name | Member, fitting: list[Function], given: list[CType | None]
    ) -> Function | None:
        """The one template of those that fit whose parameters deduce, the most specialized
        where more than one does."""
        if len(fitting) == 1:
            return fitting[0]
        deduced = self._deducing(func, fitting, given)
        if len(deduced) == 1:
            return deduced[0]
        if not deduced:
            return None
        if any(one is None for one in given):
            return max(deduced, key=_more_specialised)
        deduced = _qualified_candidates(deduced, given)
        best = most_specialised([ordering_pattern(one, len(given)) for one in deduced])
        if best is None:
            raise self.refuse(f"an ambiguous call of the template {deduced[0].name}", func)
        return deduced[best]

    def _deducing(
        self, func: Name | Member, funcs: list[Function], given: list[CType | None]
    ) -> list[Function]:
        """The templates of ``funcs`` whose parameters deduce from a call of the arguments
        ``given``, as ``deduce_call`` reads it for the call's own ``<...>`` arguments."""
        known = self.program.templates.arguments
        return [
            one
            for one in funcs
            if deduce_call(one, list(func.targs or []), given, known) is not None
        ]

    def _bindings(
        self, func: Name | Member, node: Call, template: Function
    ) -> dict[str, Any] | None:
        """The template's arguments for this call, if they can all be worked out here.

        One that only the run can type - the ``F`` of ``F &&test``, where the argument is a
        lambda or a function's own name - is no reason to keep the dispatcher: the rest of
        the arguments name the instance, and the parameter the run types is written as any
        other parameter is.
        """
        given = [self._folded_type(self.typeof(arg), arg.where) for arg in node.args]
        known = self.program.templates.arguments
        written = [self._written_argument(arg) for arg in func.targs or []]
        found = deduce_call(template, written, given, known, run_typed=True)
        if found is None:
            return None
        if not all(self._concrete(value) for value in found.values() if not _run_typed(value)):
            return None
        run_typed = {name for name, value in found.items() if _run_typed(value)}
        if run_typed & _typed_in_body(template):
            return None  # the body works from the type, which only an instance can name
        return found

    def _written_argument(self, argument: Any) -> Any:
        """One explicit template argument as the call writes it: ``sizeof`` of a type the
        translator knows is the number it is, which C++ folds before it picks the instance -
        so ``CopyBswap<sizeof(CppT)>`` is a body written for that width, not a dispatch the
        run makes through the template's own name."""
        sizeable = isinstance(argument, SizeOf) and argument.operand is None
        if not sizeable or argument.ctype is None or not self._concrete(argument.ctype):
            return argument
        found = size_of(argument.ctype, self.program)
        if found is None:
            return argument
        return Literal(argument.where, "int", found, "int")

    def _concrete(self, value: Any) -> bool:
        """An argument that names no parameter of a template being written generically -
        and no ``auto``, which is a parameter the run types, not a type an instance can
        be made of: a call inside a generic lambda keeps the dispatcher."""
        if isinstance(value, CType):
            if value.name == "auto":
                return False
            names = {value.name, value.name.split("::")[0]}
            return not (names & self.template_names) and all(
                self._concrete(arg) for arg in value.args
            )
        return not isinstance(value, Name) or value.parts[0] not in self.template_names

    def function_instance(
        self, func: Name, node: Call, symbol: Symbol | None
    ) -> tuple[str, Function] | None:
        """Resolve a known arithmetic overload or request a concrete template instance.

        The selected body and its parameters together tell the call which conversions
        to apply. The runtime still chooses calls with unknown argument types - and a
        name that declares templates as well as ordinary functions, where C++'s answer
        is the ordinary one, is written as that function's own call when its conversion
        ranks say so.
        """
        funcs = (
            self.function_named(symbol)
            if symbol is not None and symbol.kind == "function" and func.targs is None
            else []
        )
        if funcs:
            chosen = self.arithmetic_overload(symbol, node, funcs)
            if chosen is not None:
                return dict(_ordered(symbol.py, funcs))[chosen], chosen
        given = [self._folded_type(self.typeof(arg), arg.where) for arg in node.args]
        template = self._template_of(func, symbol, given)
        if template is None and funcs:
            chosen = self._ordinary_taking(funcs, given)
            if chosen is not None:
                return dict(_ordered(symbol.py, funcs))[chosen], chosen
        bindings = self._bindings(func, node, template) if template is not None else None
        if template is None or bindings is None:
            return None
        owner = symbol.owner if symbol is not None else None
        found = self.program.templates.function(template, bindings, owner)
        if found is None:
            return None
        key, made = found
        if made is not None:
            self._made(key, made, owner)
        return key, self.program.templates.functions[key]

    def _made(self, key: str, made: Function, owner: str | None) -> None:
        """A new instance, to be written before the declaration being written: its name, and
        those of the class instances it made, known from now on."""
        self.program.analyse(made)
        root = self._root()
        root.add(Symbol(key, "function", key))
        for name in self.program.classes:
            if name not in self.class_symbols:
                self.class_symbols[name] = root.add(Symbol(name, "class", python_name(name)))
        self._pending.append((made, owner))

    def method_instance(self, owner: CType | None, func: Member, node: Call) -> str | None:
        """The Python function a call of a member template calls - its instance for the call's
        arguments, written at module level and handed the object - or ``None``."""
        info = self.program.classes.get(owner.name) if owner is not None else None
        funcs = info.methods.get(func.name, []) if info is not None else []
        if not any(_is_template(one) for one in funcs):
            return None
        template = self._template_taking(func, funcs, [self.typeof(arg) for arg in node.args])
        bindings = self._bindings(func, node, template) if template is not None else None
        if info is None or template is None or bindings is None:
            return None
        found = self.program.templates.function(template, bindings, info.name)
        if found is None:
            return None
        key, made = found
        if made is not None:
            self._made(key, made, info.name)
        return key

    def instance_returns(self, func: Name, node: Call, symbol: Symbol | None) -> CType | None:
        """What a call of a function template returns: its return type, the arguments in."""
        template = self._template_of(func, symbol, [self.typeof(arg) for arg in node.args])
        bindings = self._bindings(func, node, template) if template is not None else None
        if template is None or bindings is None or template.returns.is_auto:
            return None
        return substituted(template.returns, bindings)

    def overloaded(
        self,
        name: str,
        py: str,
        funcs: list[Function],
        emit: Callable[[Function, str], None],
        method: bool = False,
        static: bool = False,
    ) -> None:
        """An overload set whose template cannot be written for arguments the translator does
        not know - one with a ``typeid(T)`` in it, say - keeps its other functions callable:
        the template refuses its own uses, typed by its own arity, and a call of the
        arguments of another function of the set still reaches that function."""
        super().overloaded(name, py, funcs, self._templated(emit, method), method, static=static)

    def _templated(
        self, emit: Callable[[Function, str], None], member: bool
    ) -> Callable[[Function, str], None]:
        """``emit``, with a template of the set standing in for itself where it cannot be
        written once for every set of arguments."""

        def one(func: Function, py: str) -> None:
            if func.template is None:
                emit(func, py)
                return
            self.generic(
                lambda: emit(func, py), lambda why: self._stand_in(func, py, why, member)
            )

        return one

    def _stand_in(self, func: Function, py: str, why: str, member: bool) -> None:
        """A template of an overload set, as the function refusing a use whose arguments were
        not worked out - the set's other functions written as they are."""
        what = f"the {'member' if member else 'function'} template {func.name}"
        self.out.line(f"def {py}(*args, **kwargs):", func.where)
        with self.out.indented():
            self.out.line(f"uninstantiated({what!r}, {why!r})", func.where)

    def _root(self) -> Scope:
        scope = self.scope
        while scope.parent is not None:
            scope = scope.parent
        return scope

    # -- a template's own name ---------------------------------------------------

    def name(self, node: Name) -> Out:
        """A function template's name written with its arguments where a *value* stands -
        ``df.Define("x", KahanHelper<double>, {"rdfentry_"})`` hands the frame a function -
        is the instance those arguments make, as C++ reads the template-id as a function of
        its own. Any other name is the one it was."""
        instance = self._named_instance(node)
        if instance is None:
            return super().name(node)
        return instance, P.ATOM

    def _named_instance(self, node: Name) -> str | None:
        """The Python function the template-id ``node`` is, where the name it writes is a
        function template of the program's and every argument of the template is written -
        so ``f<int>`` is the instance and a bare ``f`` stays the name of the set."""
        symbol = self.symbol(node) if node.targs else None
        template = self._template_of(node, symbol, []) if symbol is not None else None
        if template is None:
            return None
        known = self.program.templates.arguments
        bindings = deduce_call(template, list(node.targs or []), [], known)
        if bindings is None or not all(self._concrete(value) for value in bindings.values()):
            return None
        found = self.program.templates.function(template, bindings, symbol.owner)
        if found is None:
            return None
        key, made = found
        if made is not None:
            self._made(key, made, symbol.owner)
        return key

    # -- folding a pack ----------------------------------------------------------

    def expr(self, node: Any) -> Out:
        """A fold expression, whose pack is one the copy of a template's body has not
        written out: only a template the call's arguments leave unknown still holds one."""
        if isinstance(node, Fold):
            return self._fold_over(node)
        return super().expr(node)

    def _fold_over(self, node: Fold) -> Out:
        """``(pattern, ...)`` of a pack the call's arguments do not give: the run writes the
        pattern out for each argument of the pack, as it writes ``pattern...``, and
        ``comma`` is the comma operator's value - the last one's.

        Every other operator is one the copy of the body would have written out with the
        pack's arguments in, so one that reaches here is refused rather than guessed at.
        """
        if node.op != "," or node.init is not None:
            raise self.refuse(
                f"the fold of {node.op!r} over a parameter pack a call has yet to give the "
                "arguments of",
                node,
            )
        return f"comma({self._expansion(node.pattern)})", P.POSTFIX

    # -- writing them ------------------------------------------------------------

    def splice_instances(self, mark: int) -> None:
        """The instances asked for while the declaration from ``mark`` was written, put
        before it - class instances first, as a class may be needed as the module is loaded
        and a function only once it is called."""
        end = mark
        self.splicing = True
        try:
            while self._pending or self._unwritten_classes():
                classes = self._unwritten_classes()
                block = self._apart(lambda chosen=classes: self._next_instances(chosen))
                self.out.splice(mark if classes else end, block)
                mark += len(block.lines) if classes else 0
                end += len(block.lines)
        finally:
            self.splicing = False

    def _next_instances(self, classes: list[str]) -> None:
        """The class instances not written yet - or else the next function instance."""
        self._emitted.update(classes)
        for key in classes:
            self.top(self.program.classes[key].decl)
        if not classes:
            self._instance_function(*self._pending.pop(0))

    def _instance_function(self, func: Function, owner: str | None) -> None:
        """A function instance at module level - a member template's taking the object as
        ``self``, its class's members in scope."""
        self.out.blank(2)
        if owner is None:
            self.function(func, func.name)
        else:
            with self.scoped("class", klass=owner) as scope:
                self._members(self.program.classes[owner], scope.symbols)
                self.function(func, func.name, method=not func.static)
        self.out.blank()

    def _unwritten_classes(self) -> list[str]:
        """Class instances made while a function instance was looked over, not written yet."""
        templates = self.program.templates
        return [
            key
            for key in templates.made
            if key not in self._emitted and templates.points[key] > len(self.program.order)
        ]

    def _apart(self, write: Any) -> Writer:
        """What ``write`` writes, at module level, into a writer of its own."""
        saved = (self.out, self.scope, self.contexts, self.loops, self.template_names,
                 self.module_statics, self.destructed, self.vector_names)  # fmt: skip
        self.out, self.scope, self.contexts, self.loops = Writer(), self._root(), [], []
        self.template_names, self.module_statics, self.destructed = set(), [], None
        self.vector_names = {}
        try:
            write()
            for offset, (line, where) in enumerate(self.module_statics):
                self.out.insert(offset, line, where)
            return self.out
        finally:
            (self.out, self.scope, self.contexts, self.loops, self.template_names,
             self.module_statics, self.destructed, self.vector_names) = saved  # fmt: skip

    #: The names written so far of the free functions and class instances.
    _emitted: set[str]
