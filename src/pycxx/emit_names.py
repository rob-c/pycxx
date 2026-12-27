"""Names and literals: what Python a C++ name or constant stands for.

A name the program declared is its symbol's Python (``x``, ``x.value`` for a
cell, ``self.x`` for a member). One it did not declare is the standard
library's - ``std::cout`` is the runtime's ``cout``, ``std::string`` is
``str``, ``std::vector<double>`` is ``CXX.std.vector['double']`` - or C's,
from the runtime (``printf``, ``sqrt``, ``M_PI``), or else the library's,
found in the dialect's host: ``CXX.name``.
"""

from __future__ import annotations

import keyword
from collections.abc import Callable as Callable
from dataclasses import replace as replace
from typing import Any as Any

from .base import Out as Out
from .base import P as P
from .base import taken as taken
from .ctype import CType as CType
from .dialect import active as active
from .errors import Where as Where
from .infer import Inference as Inference
from .limits import is_limit as is_limit
from .limits import limit_text as limit_text
from .nodes import Binary as Binary
from .nodes import Function as Function
from .nodes import Literal as Literal
from .nodes import Name as Name
from .nodes import Node as Node
from .nodes import SizeOf as SizeOf
from .nodes import Typedef as Typedef
from .nodes import Unary as Unary
from .operators import python_operator as python_operator
from .sizes import OPERATIONS as ARITHMETIC
from .sizes import size_of as size_of
from .symbols import Symbol as Symbol
from .symbols import member_name as member_name
from .symbols import python_name as python_name
from .traits import is_trait as is_trait
from .traits import resolved as resolved
from .traits import trait as trait

__all__ = ["NameEmitter", "STD", "type_text"]

#: ``std::`` names that the runtime (or Python) provides, and what they are called there.
STD = {
    **{
        name: name
        for name in """cout cerr clog endl ends flush fixed scientific left right
        boolalpha noboolalpha hex dec oct showpos noshowpos uppercase nouppercase setw
        setprecision setfill
        defaultfloat ostringstream ofstream ifstream istringstream sqrt cbrt exp exp2 expm1 log
        log10 log2 log1p pow sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh fabs
        floor ceil trunc fmod remainder hypot erf erfc tgamma lgamma isnan isinf isfinite
        isnormal copysign nextafter nexttoward
        fmin fmax to_string stoi stod min max strlen strcmp atoi atof malloc calloc free
        tolower toupper isalnum
        isalpha isblank iscntrl isdigit isgraph islower isprint ispunct isspace isupper isxdigit
        getenv thread mutex recursive_mutex lock_guard unique_lock scoped_lock atomic
        condition_variable ref cref""".split()
    },
    "string": "str",
    "string_view": "str",
    "abs": "cabs",
    "round": "cround",
    "stof": "stod",
    "stol": "stoi",
    "stoll": "stoi",
    "pair": "Pair",
    "make_pair": "Pair",
    "runtime_error": "RuntimeError",
    "logic_error": "RuntimeError",
    "invalid_argument": "ValueError",
    "out_of_range": "IndexError",
    "exception": "Exception",
    "stringstream": "ostringstream",
}

#: The ``std::`` namespaces whose members the runtime has, as objects of those names.
STD_NAMESPACES = frozenset({"chrono", "this_thread"})

#: The members of a ``std::`` namespace that a ``using namespace`` of it brings into the
#: program's scope, which the runtime has under the qualified name: ``_1`` of
#: ``std::placeholders``, where the qualified spelling binds and the bare one does not.
USED_STD_MEMBERS = {"placeholders": frozenset(f"_{digit}" for digit in range(1, 10))}

#: The typedefs the standard's functor bases give a class deriving from them, each the
#: template argument in its place: ``std::unary_function<int, int>::argument_type`` is
#: the first ``int`` - the base ROOT's older functors derive from, whose names a
#: program reaches through its own class.
FUNCTOR_TYPEDEFS = {
    "std::unary_function": ("argument_type", "result_type"),
    "std::binary_function": ("first_argument_type", "second_argument_type", "result_type"),
}

#: C's names that are the runtime's under another name.
C_NAMES = {
    "abs": "cabs",
    "round": "cround",
    "assert": "cassert",
    "time": "c_time",
    "errno": "c_errno.value",
    "stdout": "'stdout'",
    "stderr": "'stderr'",
}

#: The methods a GoogleTest fixture inherits and calls unqualified: ``GetParam()`` in a
#: ``TEST_P`` body is the fixture's own, not a free function of the library's.
INHERITED = frozenset({"GetParam", "HasFailure", "HasFatalFailure", "HasNonfatalFailure",
                       "IsSkipped", "RecordProperty"})  # fmt: skip

#: The standard's containers a macro's class may derive from - ``class Ex : public vector<int>``.
SEQUENCE_BASES = frozenset({
    "vector", "list", "deque", "forward_list", "array", "set", "multiset", "map", "multimap",
    "unordered_set", "unordered_multiset", "unordered_map", "unordered_multimap",
})

#: What such a base gives the class it derives from, which C++ looks in the class for before the
#: namespace: ``size()`` in a method is the object's own, never ``std::size(...)``, which wants an
#: argument.
SEQUENCE_MEMBERS = frozenset({
    "size", "empty", "clear", "push_back", "pop_back", "push_front", "pop_front", "front", "back",
    "at", "resize", "reserve", "capacity", "assign", "insert", "erase", "count", "find",
})


def _known_plain(name: str) -> str | None:
    """An unqualified name C, the dialect or the runtime itself gives a Python for."""
    dialect = active()
    if name in C_NAMES:
        return C_NAMES[name]
    found = dialect.functions.get(name) or dialect.constants.get(name)
    if found is not None:
        return found
    return name if name in taken() else None


def type_text(ctype: Any, spellings: dict[str, str] | None = None) -> str:
    """A type as C++ spells it, for a template argument: ``double``, ``std::pair<int,float>``,
    an instance of a template as the template-id it is, ``Box<int>``.

    An enumeration is spelled by its own name and not by the integer it is held as here: a
    library a template argument is given to told ``int`` cannot tell the enumeration from
    the plain number, and the two are different types to it.
    """
    if not isinstance(ctype, CType):
        return str(getattr(ctype, "value", ctype))
    name = ctype.enum if ctype.enum is not None else ctype.name
    text = (spellings or {}).get(name, name)
    if ctype.args:
        text += "<" + ",".join(type_text(arg, spellings) for arg in ctype.args) + ">"
    # An array is written as C++ writes it, ``unsigned char[4]``: a field of one is a
    # ``std::array``, and a library told only the element type would not make it.
    text += "".join(f"[{_dimension(dim)}]" for dim in ctype.dims)
    return text + "*" * ctype.pointer


def _dimension(dim: Any) -> Any:
    """An array's extent as C++ writes it: a number, or the expression that gives it."""
    return getattr(dim, "value", dim)


def _lineage(program: Any, name: str) -> list[Any]:
    """The class ``name`` and the program's classes it derives from, nearest first."""
    found: list[Any] = []
    seen: set[str] = set()
    pending = [name]
    while pending:
        klass = pending.pop(0)
        if klass in seen or klass not in program.classes:
            continue
        seen.add(klass)
        info = program.classes[klass]
        found.append(info)
        pending.extend(base.ctype.name for base in info.decl.bases)
    return found


class NameEmitter(Inference):
    """The emitter's layer for names and literals."""

    def expr(self, node: Any) -> Out:
        raise NotImplementedError

    def value(self, node: Any) -> str:
        return self.expr(node)[0]

    def at(self, node: Any, precedence: int) -> str:
        """``node`` as Python, bracketed if it binds more loosely than ``precedence``."""
        text, own = self.expr(node)
        return text if own >= precedence else f"({text})"

    # -- resolving -----------------------------------------------------------

    def symbol(self, name: Name) -> Symbol | None:
        """The macro's own declaration ``name`` refers to, or ``None`` if it is not the macro's."""
        parts = self._unqualified(name.parts)
        if len(parts) == 1:
            if len(name.parts) > 1:
                # ``utility::SetOrVerify``: the namespace's own function, which the
                # translation writes at module scope - never the class's member of that
                # name, which C++ does not consider for a call the namespace qualified.
                return self.scope.global_lookup(parts[0])
            return self.scope.global_lookup(parts[0]) if name.rooted else self.lookup(parts[0])
        owner = self.program.classes.get(parts[-2])
        if owner is not None:
            return self._class_member(owner.name, parts[-1])
        enum = self.program.enums.get(parts[-2])
        if enum is not None:
            own = member_name(parts[-1])
            py = f"{parts[-2]}.{own}" if enum.scoped else python_name(parts[-1])
            return Symbol(parts[-1], "constant", py, CType("int"))
        return None

    def _unqualified(self, parts: list[str]) -> list[str]:
        """``ns::f`` as ``f`` when ``ns`` is one of the macro's own (flattened) namespaces."""
        known = self.program.classes.keys() | self.program.enums.keys()
        while len(parts) > 1 and parts[0] not in known and self._own_namespace(parts[0]):
            parts = parts[1:]
        return parts

    def _own_namespace(self, name: str) -> bool:
        return name in self.namespaces

    def nested(self, name: str) -> str | None:
        """``Outer::Inner`` of a class the macro declares, as the name that class has here.

        A nested class is a class of the program like any other, written at the top level
        under its own name - C++ spells it ``Outer::Inner``, and both spellings are it.
        """
        parts = name.split("::")
        owner = self.program.classes.get(parts[-2]) if len(parts) > 1 else None
        if owner is None or parts[-1] not in self.program.classes:
            return None
        return parts[-1] if any(member.name == parts[-1] for member in owner.types) else None

    #: The namespaces the macro declares.
    namespaces: set[str]

    def _class_member(self, klass: str, name: str) -> Symbol | None:
        info = self.program.classes[klass]
        if name == klass:
            return self.lookup(klass)
        if name in info.statics or name in info.constants:
            found = info.statics.get(name)
            return Symbol(name, "static", self._class_body_name(klass, name),
                          found.ctype if found else None)  # fmt: skip
        if name in info.methods:
            kind = self._method_kind(info.methods[name])
            return Symbol(name, kind, f"{klass}.{member_name(python_operator(name))}",
                          owner=klass)  # fmt: skip
        field = self._field_member(klass, name)
        if field is not None:
            return Symbol(name, "field", member_name(name), field.ctype.value(),
                          cell=bool(field.ctype.reference and field.ctype.value().scalar))
        return None

    def _field_member(self, klass: str, name: str) -> Any:
        """The field ``klass::name`` names on the object whose method is being written.

        C++ allows a non-static data member to be named through its class - ``TestFixture::m1``
        of a typed GoogleTest body - and reads it on ``*this``, not as a class attribute.
        """
        current = self.scope.klass
        if current is None or getattr(self.scope.function, "static", False):
            return None
        if not any(one.name == klass for one in _lineage(self.program, current)):
            return None
        for one in _lineage(self.program, klass):
            if name in one.fields:
                return one.fields[name]
        return None

    def _method_kind(self, overloads: list[Any]) -> str:
        """How ``Cls::method`` is reached: ``member`` when it is called on the object C++
        gives it, ``static`` when there is no object to give.

        A member function named through its own class - ``Init()`` of ``TJsonEx4`` calling
        ``TJsonEx1::Init()`` - is called on ``*this`` in C++, and ``this`` is what the call
        has to hand over: ``Base.Init`` is the plain Python function, not a method of an
        object, so writing ``Base.Init()`` loses the object and is the ``TypeError`` of a
        missing ``self``. A static member is reached through the class and takes no object,
        and one named where ``this`` is no object - a static member function, a free
        function - is left as it was, since such a call is not one C++ allows either.
        """
        if all(func.static for func in overloads):
            return "static"
        function = self.scope.function
        if self.scope.klass is None or getattr(function, "static", False):
            return "static"
        return "member"

    def _class_body_name(self, klass: str, name: str) -> str:
        """Where ``klass``'s member ``name`` is read from in the body of ``klass`` itself.

        A class's Python body runs before its name is bound, so ``A::k`` written in it -
        ``static int n = A::k;`` - could not be read by the name ``A``; the body's own name
        for it is ``k``, which C++'s lookup in the class finds first anyway.
        """
        own = member_name(name)
        if self.scope.kind == "class" and self.scope.klass == klass:
            return own
        return f"{klass}.{own}"

    def use(self, symbol: Symbol) -> Out:
        """What a use of ``symbol`` reads: its Python name, through a cell or ``self``."""
        if symbol.alias is not None:
            return self.expr(symbol.alias)
        if symbol.kind == "field":
            return f"self.{symbol.py}{'.value' if symbol.cell else ''}", P.POSTFIX
        if symbol.kind == "method":
            return f"self.{symbol.py}", P.POSTFIX
        if self._mangled_in_class(symbol):
            name = f"globals()[{symbol.py!r}]"
            return f"{name}.value" if symbol.cell else name, P.POSTFIX
        if symbol.cell:
            return f"{symbol.py}.value", P.POSTFIX
        return symbol.py, P.ATOM if "." not in symbol.py else P.POSTFIX

    def _mangled_in_class(self, symbol: Symbol) -> bool:
        """Would Python read this module-level name as a private name of the class body?

        A class body mangles every identifier of the form ``__name`` to ``_Class__name``.
        C++ has no such rule: ``__itt_resume`` declared at file scope and called from a
        member function is the free function it names, so a free function, global or class
        the program declared at namespace scope is read through the module's ``globals()``.
        A name with a dot is an attribute, and a local or parameter is mangled with its uses.
        """
        return (
            self.scope.klass is not None
            and symbol.kind in ("function", "global", "class")
            and "." not in symbol.py
            and symbol.py.startswith("__")
            and not symbol.py.endswith("__")
        )

    def name(self, node: Name) -> Out:
        # An enumerator or static initialiser in the primary cannot look up a
        # value parameter on the host. Its value belongs to a concrete instance.
        if self.scope.kind == "class" and node.parts[0] in self.template_names:
            raise self.refuse(f"the dependent name {node.parts[0]} needs an instance", node)
        if len(node.parts) == 1 and node.last in self.vector_names:
            return self.vector_names[node.last], P.ATOM  # the array a fill loop draws into
        symbol = self.symbol(node)
        if symbol is not None:
            return self.use(symbol)
        return self.library(node)

    def library(self, node: Name) -> Out:
        """A name the program did not declare: the standard library's, C's, or the host's."""
        parts = node.parts
        if is_limit(parts, node.targs):
            return self.limit(node, node, ""), P.ATOM
        known = self.trait_value(node) if is_trait(node) else None
        if known is not None:
            return str(known), P.ATOM
        found = self._standard(node) if parts[0] == "std" else None
        if found is not None:
            return found
        if len(parts) == 1:
            return self._plain(node)
        typedef = self.member_typedef(parts[-2], parts[-1]) if not node.targs else None
        if typedef is not None:
            return self._typified(typedef, node)
        return self._in_host(node), P.POSTFIX

    def member_typedef(
        self, klass: str, name: str, seen: frozenset[str] = frozenset()
    ) -> CType | None:
        """The type ``klass::name`` stands for when ``name`` is a typedef of the class's: one
        it declares, or one a base gives it - the standard's functor bases' among them.

        C++ looks in a class and then its bases, so ``Square::argument_type`` of a functor
        deriving from ``std::unary_function<int, int>`` is the base's - the first template
        argument - although ``Square`` declares nothing of the name. What nothing of the
        chain declares answers as nothing, and the name is left to the host.
        """
        info = self.program.classes.get(klass)
        if info is None or klass in seen:
            return None
        seen = seen | {klass}
        for member in info.decl.members:
            if isinstance(member, Typedef) and member.name == name:
                return member.ctype
        for base in info.decl.bases:
            given = self.member_typedef(base.ctype.name, name, seen)
            if given is not None:
                return given
            names = FUNCTOR_TYPEDEFS.get(base.ctype.name)
            if names is None or name not in names:
                continue
            index = names.index(name)
            argument = base.ctype.args[index] if index < len(base.ctype.args) else None
            return argument if isinstance(argument, CType) else None
        return None

    def _typified(self, under: CType, node: Name) -> Out:
        """A member typedef's name, as the Python that builds the type it stands for:
        ``Box::value_type`` of ``typedef int value_type`` builds as ``int`` does.

        What the typedef names is spelled exactly as writing that type would be - the
        program's class by its name, the standard's by the host's - so a value made of it
        behaves as one of the underlying type everywhere after.
        """
        if not under.pointer and not under.reference and not under.dims:
            name = self.nested(under.name) or under.name
            if name in self.program.classes:
                symbol = self.class_symbols.get(name) or self.lookup(name)
                return self._builder(symbol.py if symbol is not None else name)
            if under.is_string:
                return "str", P.ATOM
            if under.is_bool:
                return "bool", P.ATOM
            if under.integral:
                return "int", P.ATOM
            if under.floating:
                return "float", P.ATOM
            if not under.callable:
                return self.library(Name(node.where, under.name.split("::"), under.args or None))
        return self._in_host(node), P.POSTFIX

    def _builder(self, text: str) -> Out:
        """A type's builder as an expression: dotted names bind as loosely as a call."""
        return text, P.ATOM if "." not in text else P.POSTFIX

    def _in_host(self, node: Name) -> str:
        """A qualified name of the library's, its parts joined in the host - or, for a template
        instance's member, the member of the class the arguments make."""
        # The class the member is reached through is the part before it, which is the first
        # part for ``TCpu<double>::SetRandomSeed`` and the last-but-one for a qualified one,
        # ``ROOT::Math::SMatrix<double,4,4>::kSize`` after an alias of that instance.
        if node.scope_targs and node.parts[-2] in active().templates:
            return self._member_of_instance(node)
        return self.host_name(node.parts) + self.targs(node.targs)

    def _member_of_instance(self, node: Name) -> str:
        """``TCpu<double>::SetRandomSeed``: the member of the instance ``ROOT.TCpu['double']``.

        A library template's member is reached through the class the arguments make, as the
        host builds it on a subscript - so the arguments go on the template's name, not after
        the member's."""
        text = self.host_name(node.parts[:-1]) + self.targs(node.scope_targs)
        text += "".join(f".{python_operator(part)}" for part in node.parts[-1:])
        own = None if node.targs is node.scope_targs else node.targs
        return text + self.targs(own)

    def trait_value(self, node: Name) -> bool | None:
        """A type trait of types all known here - not a parameter of a template being written
        for every use - as the constant it is."""
        args = [*(node.targs or []), *(node.scope_targs or [])]
        worked = [self.worked_out(arg) if isinstance(arg, CType) else arg for arg in args]
        if any(self.generic_type(arg) for arg in worked if isinstance(arg, CType)):
            return None
        own = worked[: len(node.targs or [])]
        scoped = worked[len(own):]
        asked = replace(
            node,
            targs=own if node.targs else None,
            scope_targs=scoped if node.scope_targs else None,
        )
        return trait(asked, self.program)

    def generic_type(self, arg: CType) -> bool:
        """Does a type name a parameter of a template being written generically?"""
        if {arg.name, arg.name.split("::")[0]} & self.template_names:
            return True
        for inner in (*arg.args, *arg.scope_args):
            if isinstance(inner, CType):
                if self.generic_type(inner):
                    return True
                continue
            from .program import walk

            if any(isinstance(node, Name) and node.last in self.template_names
                   for node in walk(inner)):
                return True
        return False

    #: Template parameter names in scope, in a template written for every use.
    template_names: set[str]
    #: The functions (and lambdas) being written, outermost first.
    contexts: list[Any]

    def constant_value(self, node: Any) -> Any:
        """``node``'s value, if it is a constant known here - a number, a trait, ``sizeof`` -
        or ``None``: what ``if constexpr`` chooses its branch by."""
        rule = _CONSTANTS.get(type(node))
        return rule(self, node) if rule is not None else None

    def _constant_literal(self, node: Literal) -> Any:
        return node.value if node.kind in ("int", "bool", "char") else None

    def _constant_name(self, node: Name) -> Any:
        """The constant a ``Name`` is: a trait's answer, or the value a ``const`` or
        ``constexpr`` local of the program's own was given."""
        if is_trait(node):
            return self.trait_value(node)
        symbol = self.symbol(node)
        return symbol.const_value if symbol is not None else None

    def _constant_size(self, node: SizeOf) -> Any:
        if node.ctype is None or self.generic_type(node.ctype):
            return None
        return size_of(node.ctype, self.program)

    def _constant_unary(self, node: Unary) -> Any:
        inner = self.constant_value(node.operand) if node.op in ("!", "-") else None
        if inner is None:
            return None
        return not inner if node.op == "!" else -inner

    def _constant_binary(self, node: Binary) -> Any:
        operation = CONSTANT_OPERATIONS.get(node.op)
        left, right = self.constant_value(node.left), self.constant_value(node.right)
        if operation is None or left is None or right is None:
            return None
        return operation(left, right)

    def limit(self, name: Name, node: Node, called: str) -> str:
        """``std::numeric_limits<T>::member``, the constant it is - or refused, when ``T`` is
        no arithmetic type or not one known yet.

        A ``T`` written as one of the standard's aliases is the type the alias stands for,
        as C++ answered before ``numeric_limits`` saw the spelling:
        ``numeric_limits<std::underlying_type_t<E>>`` is the range of the enum's own type.
        """
        assert name.targs
        kind = resolved(name.targs[0], self.program)
        found = limit_text(kind, name.last)
        if found is None:
            why = f"std::numeric_limits<{type_text(kind)}>::{name.last}{called}"
            raise self.refuse(why, node)
        return found

    def _standard(self, node: Name) -> Out | None:
        """A ``std::`` name the runtime has - ``cout``, ``npos``, ``chrono::seconds`` - if it is."""
        parts = node.parts
        if len(parts) == 2 and parts[1] in STD:
            return STD[parts[1]], P.ATOM
        if parts[-1] == "npos":
            return "npos", P.ATOM
        if len(parts) < 3 or parts[1] not in STD_NAMESPACES:
            return None
        # ``std::chrono::milliseconds``, ``std::this_thread::sleep_for``: the runtime's.
        text = parts[1]
        for part in parts[2:]:
            text = f"getattr({text}, {part!r})" if keyword.iskeyword(part) else f"{text}.{part}"
        return text + self.targs(node.targs), P.POSTFIX

    def _plain(self, node: Name) -> Out:
        name = node.last
        macro = self._function_macro(name)
        if macro is not None:
            return repr(macro), P.ATOM
        dialect = active()
        known = _known_plain(name)
        if known is not None:
            return known, P.ATOM
        inherited = dialect.member_pattern.match(name) or name in INHERITED
        if self.scope.klass and inherited and self.derives_from_library():
            return f"self.{name}", P.POSTFIX
        if self._library_member(name):
            # A library base's member, or else the library's own name: C++ looks in the
            # class and its bases first, and only the object knows what its base has.
            return f"inherited(self, {name!r}, {dialect.host})" + self.targs(node.targs), P.POSTFIX
        used = self._used_parts(name)
        if used is not None:
            # A ``using namespace`` brings the name in from the namespace it names, which
            # the host has under the qualified one: ``_1`` of ``std::placeholders``.
            return self.host_name(used) + self.targs(node.targs), P.POSTFIX
        found = dialect.associated.get(name, name)
        if found == name:
            within = self._enclosing_namespace()
            if within:
                return (
                    f"namespace_member({dialect.host}, {'.'.join(within)!r}, {name!r})"
                    + self.targs(node.targs)
                ), P.POSTFIX
        return self.host_name(found.split("::")) + self.targs(node.targs), P.POSTFIX

    def _enclosing_namespace(self) -> tuple[str, ...]:
        """The namespaces of the class or function being written, outermost first."""
        if self.scope.klass is not None:
            info = self.program.classes.get(self.scope.klass)
            return info.decl.namespace if info is not None else ()
        function = self.scope.function
        return tuple(getattr(function, "namespace", ())) if function is not None else ()

    def _used_parts(self, name: str) -> list[str] | None:
        """The qualified parts of ``name`` where a ``using`` of the standard's brings it in:
        the namespace's, when the namespace has the name - ``std::placeholders`` for
        ``_1`` after ``using namespace std::placeholders`` - or nothing, and the name is
        the host's own as before.
        """
        for parts, whole in self.program.unit.usings:
            if not parts or parts[0] != "std":
                continue
            if whole and name in USED_STD_MEMBERS.get(parts[-1], ()):
                return [*parts, name]
            if not whole and parts[-1] == name:
                return list(parts)
        return None

    def _function_macro(self, name: str) -> str | None:
        """``__func__``, ``__FUNCTION__``, ``__PRETTY_FUNCTION__`` inside a C++ function."""
        if name not in ("__func__", "__FUNCTION__", "__PRETTY_FUNCTION__"):
            return None
        func = self.scope.function
        if not isinstance(func, Function):
            return ""
        if name != "__PRETTY_FUNCTION__":
            return func.name
        qual = f"{self.scope.klass}::{func.name}" if self.scope.klass else func.name
        params = ", ".join(type_text(param.ctype) for param in func.params)
        if func.kind in ("constructor", "destructor"):
            return f"{qual}({params})"
        ret = type_text(func.returns) if func.returns is not None else "void"
        return f"{ret} {qual}({params})"

    def _library_member(self, name: str) -> bool:
        """Is an undeclared ``name`` in a method of a class derived from a library's class,
        where it may be a member that base has? Not a type's name, nor in a static method."""
        if not self.scope.klass or active().class_pattern.match(name):
            return False
        owner = self.contexts[0].owner if self.contexts else None
        if not isinstance(owner, Function) or owner.static:
            return False
        return self.derives_from_library()

    def is_sequence_member(self, func: Name) -> bool:
        """Is ``func`` a member a **standard container base** gives the class this method is in?

        C++ looks in the class and its bases before the namespace, so ``size()`` written in a
        method of a class deriving from ``std::vector`` is the object's own - never the library's
        ``std::size``, which takes one argument and cannot be the call a program writes with none.

        This is a **predicate and nothing else**: it must not emit, because inference asks the same
        questions while it is working out a type, and an argument emitted there lands in the macro
        being built (round 95's lesson). The emission belongs to the caller.
        """
        if len(func.parts) != 1 or func.targs or func.last not in SEQUENCE_MEMBERS:
            return False
        function = self.scope.function
        if not self.scope.klass or function is None or getattr(function, "static", False):
            return False
        return any(name.split("::")[-1] in SEQUENCE_BASES for name in self.library_bases())

    def inherited_call(self, func: Name) -> str | None:
        """What ``f`` names, called in a method of a class derived from a library's class: as
        C++ looks in the class before the namespace, the object's own ``f`` - its class's, or
        one the library's base gives it - if it has one, else the library's function ``f``.
        ``Base::f`` of a library's base is ``Base``'s ``f`` called on the object."""
        function = self.scope.function
        if not self.scope.klass or function is None or getattr(function, "static", False):
            return None
        if func.targs or func.rooted or not self.derives_from_library():
            return None  # ``::f`` is the namespace's, whatever the class has
        if len(func.parts) == 1 and func.last in active().member_functions:
            return f"getattr(self, {func.last!r}, {self.library(func)[0]})"
        if len(func.parts) == 1:
            return self._inherited_name(func.last)
        owner = func.parts[:-1]
        if "::".join(owner) not in self.library_bases():
            return None
        return f"base_member({self.host_name(owner)}, {func.last!r}, self)"

    def _inherited_name(self, name: str) -> str | None:
        dialect = active()
        known = (C_NAMES, dialect.functions, dialect.constants, INHERITED)
        if any(name in names for names in known) or name in taken():
            return None
        if dialect.member_pattern.match(name):
            return None  # a member of the library's class's, which ``self`` has
        return f"inherited(self, {name!r}, {dialect.host})"

    def library_bases(self) -> set[str]:
        """The library's classes the class whose method is being written derives from."""
        found: set[str] = set()
        queue = [self.scope.klass]
        seen: set[str] = set()
        while queue:
            klass = queue.pop()
            if klass is None or klass in seen:
                continue
            seen.add(klass)
            info = self.program.classes.get(klass)
            for base in info.decl.bases if info is not None else ():
                name = base.ctype.name
                (queue.append if name in self.program.classes else found.add)(name)
        return found

    def derives_from_library(self) -> bool:
        """Is the class whose method is being written derived, somewhere up, from a class of
        the library's - one the program did not declare?"""
        klass = self.scope.klass
        seen: set[str] = set()
        while klass is not None and klass not in seen:
            seen.add(klass)
            info = self.program.classes.get(klass)
            if info is None:
                return True
            bases = [base.ctype.name for base in info.decl.bases]
            if not bases:
                return False
            klass = next((b for b in bases if b not in self.program.classes), bases[0])
        return False

    def spelled(self, ctype: CType) -> str:
        """``ctype`` as a library's template is given it: instances of the program's templates
        by their C++ names."""
        return type_text(
            self.worked_out(ctype, expressions=False), self.program.templates.spellings
        )

    def worked_out(self, ctype: CType, *, expressions: bool = True) -> CType:
        """``ctype`` with every ``decltype(m)`` in it, at any depth, the type ``m`` was declared
        with - ``MakeField<decltype(Event::id)>`` is given the member's type, not a word to
        guess from. One naming nothing the macro declares is ``auto``, as before.

        An expression inside ``decltype`` is worked out for a type trait, which asks what the
        expression's type is; a template spelling still says ``auto`` for one, since a template
        argument is not where an expression's type can be worked out, as
        ``vector<decltype(x + 1)>`` has always been written here."""
        if ctype.name == "decltype" and ctype.args:
            arg = ctype.args[0]
            if isinstance(arg, CType):
                return self.worked_out(arg, expressions=expressions)
            if isinstance(arg, str):
                named = Name(Where("<decltype>", 0), arg.split("::"))
                if len(named.parts) == 1:
                    symbol = self.symbol(named)
                    if symbol is not None and symbol.ctype is not None:
                        return symbol.ctype
                found = self.typeof(named)
            elif not expressions:
                return CType("auto")
            else:
                found = self.typeof(arg)
            return found if found is not None else CType("auto")
        if not ctype.args:
            return ctype
        args = [self.worked_out(arg, expressions=expressions)
                if isinstance(arg, CType) else arg for arg in ctype.args]
        return replace(ctype, args=args)

    def targs(self, targs: list[Any] | None) -> str:
        """``<double, 3>`` as the subscript ``['double', 3]`` a library's template takes."""
        if not targs:
            return ""
        items = [
            repr(self.spelled(arg)) if isinstance(arg, CType) else self.value(arg) for arg in targs
        ]
        return "[" + ", ".join(items) + "]"

    # -- literals ------------------------------------------------------------

    def literal(self, node: Literal) -> Out:
        return _LITERALS[node.kind](node), P.ATOM


#: The operators a constant condition is written with, as Python computes them.
CONSTANT_OPERATIONS: dict[str, Callable[[Any, Any], Any]] = {
    **{key: operation for key, operation in ARITHMETIC.items() if key != "/"},
    "/": lambda a, b: a // b if isinstance(a, int) and isinstance(b, int) and b else a / b,
    "&&": lambda a, b: bool(a and b),
    "||": lambda a, b: bool(a or b),
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}


def _floating(node: Literal) -> str:
    """A floating literal as the number it is: ``0.1f`` is a ``float``, so the arithmetic it
    is part of is C++'s single precision - ``f32(0.1)``, the nearest float to a tenth - and
    not a double's, which a comparison with a float value answers differently."""
    if node.ctype == "float":
        return f"f32({node.value!r})"
    return repr(float(node.value))


def _character(node: Literal) -> str:
    value = node.value
    if 32 <= value < 127 and chr(value) not in "'\\":
        return f"ord({chr(value)!r})"
    return str(value)


_LITERALS: dict[str, Callable[[Literal], str]] = {
    "int": lambda node: str(node.value),
    "float": _floating,
    "str": lambda node: repr(node.value),
    "char": _character,
    "bool": lambda node: "True" if node.value else "False",
    "null": lambda node: "None",
}


#: How each kind of expression gives its constant value, if it has one.
_CONSTANTS: dict[type, Callable[[NameEmitter, Any], Any]] = {
    Literal: NameEmitter._constant_literal,
    Name: NameEmitter._constant_name,
    SizeOf: NameEmitter._constant_size,
    Unary: NameEmitter._constant_unary,
    Binary: NameEmitter._constant_binary,
}
