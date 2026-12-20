"""Templates instantiated: a class or function template made concrete for one set of arguments.

C++ compiles a template once for each set of template arguments it is used
with, and so does this translator. Before any Python is written, a pass over
the whole program finds every class template named with arguments that are
all known - ``Box<int>``, ``Grid<double, 3>``, not ``Box<T>`` inside another
template - and makes the class C++ would: the template's syntax tree copied
with each parameter replaced by its argument (:mod:`.substitute`), from the
partial specialisation that matches best if one does, or the explicit one
written for exactly those arguments. The copy is an ordinary class of the
program's, under a *key* that is a Python identifier, ``Box__int``, and every
type, constructor call and ``Box<int>::member`` that named it now names the
key; its C++ spelling, ``Box<int>``, is kept for ``typeid`` and for the
library's reflection. A function template is instantiated where it is
called, its arguments given or deduced from the types of the call's
(:mod:`.emit_templates`). Inside an instantiation ``T`` is a type like any
other, so ``sizeof(T)``, ``std::numeric_limits<T>``, ``T x;`` and the
arithmetic of a ``T`` are C++'s; each instantiation has static members of
its own.

The memo is the key: a set of arguments spelled the same way is one
instantiation, made once.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator as Iterator
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from typing import Any as Any

from .ctype import CType as CType
from .errors import Refusal as Refusal
from .errors import Where as Where
from .nodes import Binary as Binary
from .nodes import Call as Call
from .nodes import ClassDecl as ClassDecl
from .nodes import Comma as Comma
from .nodes import Expr as Expr
from .nodes import Fold as Fold
from .nodes import Function as Function
from .nodes import Literal as Literal
from .nodes import Name as Name
from .nodes import Node as Node
from .nodes import Pack as Pack
from .nodes import Typedef as Typedef
from .nodes import VarDecl as VarDecl
from .parse_types import defaulted as defaulted
from .sizes import constant as constant
from .substitute import Bindings as Bindings
from .substitute import TemplateBinding as TemplateBinding
from .substitute import as_literal as as_literal
from .substitute import bound as bound
from .substitute import copied as copied
from .substitute import substituted as substituted

__all__ = ["ClassTemplate", "Templates", "argument_text", "mangled", "deduce_call",
           "sequence_ints"]  # fmt: skip


@dataclass(eq=False)
class ClassTemplate:
    """A class template: its primary definition and what is written for it elsewhere."""

    decl: ClassDecl
    #: The partial specialisations, ``template <class T> struct Box<T*>``.
    partials: list[ClassDecl] = field(default_factory=list)
    #: Its member functions defined outside it, ``template <class T> T Box<T>::get()``.
    members: list[Function] = field(default_factory=list)
    #: Its static members defined outside it, with that definition's parameter names.
    statics: list[tuple[list[str], VarDecl]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.decl.name

    @property
    def parameters(self) -> list[str]:
        return list(self.decl.template or [])


def _display_pattern(match: re.Match[str]) -> str:
    return match[0].replace("const ", "").replace("&", "")


def mangled(spelling: str) -> str:
    """A C++ spelling made a Python identifier no C++ name has: ``Box<int*>`` is
    ``Box__int_p``, its double underscore a name C++ reserves to the implementation."""
    text = spelling.replace("*", " p ").replace("&", " r ").replace("-", " minus ")
    head, _, rest = text.partition("<")
    tail = re.sub(r"\W+", "_", rest).strip("_")
    return re.sub(r"\W+", "_", head).strip("_") + "__" + (tail or "0")


def argument_text(arg: Any, spellings: dict[str, str], program: Any) -> str | None:
    """A template argument as C++ spells it in a type's name: ``int``, ``std::vector<double>``,
    ``3`` - or ``None`` when it is a value this translator cannot work out."""
    if isinstance(arg, CType):
        return type_spelling(arg, spellings, program)
    if isinstance(arg, Literal) and arg.kind == "bool":
        return "true" if arg.value else "false"
    if isinstance(arg, (list, tuple)):
        # A pack's own arguments, which a parameter's type spells as its tail.
        texts = [argument_text(one, spellings, program) for one in arg]
        return None if None in texts else ", ".join(str(text) for text in texts)
    value = constant(arg, program)
    return str(value) if value is not None else None


def _numbered(arg: Any, program: Any) -> Any:
    """A value argument that names a constant as the constant - kept as written otherwise."""
    if isinstance(arg, Name):
        value = constant(arg, program)
        return arg if value is None else as_literal(value, arg.where)
    return arg


def type_spelling(ctype: CType, spellings: dict[str, str], program: Any) -> str | None:
    """A type as C++ spells it: ``const std::pair<int, double>*``, an instantiation's key
    spelled as the template-id it stands for."""
    name = ctype.enum or spellings.get(ctype.name, ctype.name)
    args = [argument_text(arg, spellings, program) for arg in ctype.args]
    dims = [constant(dim, program) for dim in ctype.dims]
    if None in args or None in dims:
        return None
    listed = f"<{', '.join(map(str, args))}>" if args else ""
    sizes = "".join(f"[{dim}]" for dim in dims)
    return ("const " * ctype.const + "volatile " * ctype.volatile
            + name + listed + "*" * ctype.pointer + sizes)


class Templates:
    """The program's templates, and every instantiation of them made so far."""

    def __init__(self, program: Any) -> None:
        self.program = program
        self.classes: dict[str, ClassTemplate] = {}
        #: The C++ spelling of each instantiation by its key, and its template's name.
        self.spellings: dict[str, str] = {}
        self.origins: dict[str, str] = {}
        #: The key of each spelling.
        self.keys: dict[str, str] = {}
        #: The members explicitly specialised for one instance, by the instance's spelling.
        self.members: dict[str, list[Function]] = {}
        #: The function instances, by key; the explicit specialisations, by their spelling.
        self.functions: dict[str, Function] = {}
        self.specialisations: dict[str, Function] = {}
        #: Each class instance's template and its arguments, by key.
        self.arguments: Known = {}
        #: The class instantiations, each as it was finished - so after those it needs.
        self.made: list[str] = []
        #: Where each class instantiation is written: before the declaration at this index of
        #: the program's, after its template's own.
        self.points: dict[str, int] = {}
        #: The index of the declaration being looked over, and of each template's definition.
        self.current = 0
        self.defined: dict[str, int] = {}

    # -- collecting ------------------------------------------------------------

    def add_class(self, decl: ClassDecl) -> None:
        self.classes[decl.name] = ClassTemplate(decl)
        self.defined[decl.name] = self.current

    def partial(self, decl: ClassDecl) -> None:
        """A partial specialisation, kept with its primary template."""
        template = self.classes.get(decl.name)
        if template is None:
            why = f"a partial specialisation of {decl.name}, a template the program does not define"
            raise Refusal(why, decl.where)
        template.partials.append(decl)

    def explicit(self, decl: ClassDecl) -> ClassDecl:
        """``template <> struct Box<int> {...}``: the class for exactly those arguments - an
        ordinary class, under its key."""
        assert decl.specialises is not None
        template = self.classes.get(decl.name)
        args = self._arguments(template, decl.specialises) if template else decl.specialises
        key = self.key(decl.name, args or decl.specialises)
        if key is None:
            why = f"a specialisation of {decl.name} for arguments this translator cannot work out"
            raise Refusal(why, decl.where)
        self.arguments[key] = (decl.name, list(args or decl.specialises))
        return _renamed(copied(decl, {decl.name: CType(key)}), key)

    def specialised(self, func: Function) -> None:
        """``template <> int f<int>(int)``: what ``f<int>`` is, in place of the template's.

        A specialisation is of the template its own parameters deduce against - the
        ``unordered_set`` one for ``IsSame<double>(const unordered_set<double>&, ...)``,
        the primary for ``IsSame<>(const double&, ...)`` written ``<>`` - and it is keyed
        as that template's instance for its arguments is, whether the arguments are
        written out or carried deduced in the parameters.  A specialisation whose
        parameters deduce against no template of its name is keyed by what it wrote,
        which no instance answers to, as before.  One whose arguments this translator
        cannot work out - ``f<sizeof(int)>`` - is refused, as a class specialisation for
        such arguments is: it cannot be told which instance it replaces.
        """
        assert func.specialises is not None
        binding = self._specialisation_binding(func)
        if binding is not None:
            template, args = binding
            key = self.key(self._template_spelled(template, None), args)
            if key is None:
                why = (f"a specialisation of {func.name} for arguments this translator "
                       "cannot work out")
                raise Refusal(why, func.where)
            self.specialisations[self.spellings[key]] = func
            return
        texts = [argument_text(arg, self.spellings, self.program) for arg in func.specialises]
        self.specialisations[f"{func.name}<{', '.join(map(str, texts))}>"] = func

    def _specialisation_binding(self, func: Function) -> tuple[Function, list[Any]] | None:
        """The template a specialisation is of, and the arguments it is for: those its
        own parameters deduce against that template, with the arguments it wrote in -
        or ``None`` where no template of its name takes them."""
        assert func.specialises is not None
        matches = []
        for template in self.program.functions.get(func.name, []):
            if (
                template.specialises is not None
                or template.template is None
                or template.body is None
            ):
                continue
            found = deduce_call(
                template, list(func.specialises), [p.ctype for p in func.params], self.arguments
            )
            if found is not None:
                matches.append((template, [found[name] for name in template.template]))
        if not matches:
            return None
        patterns = [ordering_pattern(template, len(func.params)) for template, _ in matches]
        best = most_specialised(patterns)
        if best is None:
            raise Refusal(f"An explicit specialisation of {func.name} is ambiguous.", func.where)
        return matches[best]

    def _template_spelled(self, func: Function, owner: str | None) -> str:
        """The spelling of a function template's own identity: its name, and where another
        template of the same name is declared, the types of its parameters too, which tell
        the two apart in an instance's key as C++'s mangling does.  A template alone keeps
        its plain name, so the instances of every single-template name spell as before."""
        base = f"{owner}::{func.name}" if owner is not None else func.name
        if not self._shares_name(func, owner):
            return base
        joined = ", ".join(_pattern_text(param.ctype) for param in func.params)
        return f"{base}[{joined}]"

    def _shares_name(self, func: Function, owner: str | None) -> bool:
        """Does the program declare another function template of this one's name, that an
        instance's key must tell it apart from?"""
        if owner is not None:
            methods = self.program.classes[owner].methods.get(func.name, [])
            return any(one.template and one is not func for one in methods)
        return any(
            isinstance(one, Function) and one.template and one.name == func.name and one is not func
            for one in self.program.order
        )

    def instance_member(self, func: Function) -> bool:
        """``Box<int>::f()`` defined outside the class: a member of an explicit specialisation
        - given to it now - or the explicit specialisation of one member, kept for the
        instance ``Box<int>`` to have in place of the template's. Is ``func`` one?"""
        if not func.scope or not func.scope_args or func.template:
            return False
        spelling = self._owner_spelling(func)
        info = self.program.classes.get(self.keys.get(spelling or ""))
        if info is not None:
            info.add_method(_renamed_function(func, func.scope[-1], info.name))
            return True
        if spelling is None or func.scope[-1] not in self.classes:
            return False
        self.members.setdefault(spelling, []).append(func)
        return True

    def _owner_spelling(self, func: Function) -> str | None:
        """How the class ``func`` is a member of is spelled: ``Box<int>`` of ``Box<int>::f``."""
        template = self.classes.get(func.scope[-1])
        args = self._arguments(template, func.scope_args) if template else func.scope_args
        return self._spelling(func.scope[-1], args) if args is not None else None

    def member(self, func: Function) -> bool:
        """An out-of-class member of a class template: kept, to be part of each instance."""
        template = self.classes.get(func.scope[-1]) if func.scope else None
        if template is None or func.template is None:
            return False
        template.members.append(func)
        return True

    def static(self, names: list[str], var: VarDecl, where: Where) -> None:
        """``template <class T> int Box<T>::count = 0;``: each instance's ``count``."""
        template = self.classes.get(var.name.split("::")[-2])
        if template is None:
            return
        if not names:
            why = f"a static member {var.name} defined for one instance of a class template"
            raise Refusal(why, where)
        template.statics.append((names, var))

    # -- keys ------------------------------------------------------------------

    def _spelling(self, name: str, args: list[Any]) -> str | None:
        texts = [argument_text(arg, self.spellings, self.program) for arg in args]
        if any(text is None for text in texts):
            return None
        return f"{name}<{', '.join(str(text) for text in texts)}>"

    def key(self, name: str, args: list[Any]) -> str | None:
        """The key of the instantiation of ``name`` for ``args``: made up the first time."""
        spelling = self._spelling(name, args)
        if spelling is None:
            return None
        found = self.keys.get(spelling)
        if found is not None:
            return found
        # Keep the established readable name for reference parameters. The
        # full spelling still keys lookup and distinguishes cv/ref overloads.
        display = re.sub(r"\[[^]]*\]", _display_pattern, spelling) if "[" in name else spelling
        key = mangled(display)
        while key in self.spellings or key in self.program.classes:
            key += "_"
        self.keys[spelling], self.spellings[key], self.origins[key] = key, spelling, name
        return key

    # -- instantiating ---------------------------------------------------------

    def instance(self, name: str, args: list[Any], params: frozenset[str]) -> str | None:
        """The key of ``name<args>`` - instantiated now if it has not been - or ``None`` if
        ``name`` is no class template's, or ``args`` are not all known. A namespace the
        program declares is no part of a name, as the program's namespaces are flattened."""
        if not args or not all(_concrete(arg, params) for arg in args):
            return None
        own = name if name.startswith("std::") else name.split("::")[-1]
        template = self.classes.get(own)
        if template is None:
            return self._specialised(own, args)
        return self._made_for(template, args)

    def _made_for(self, template: ClassTemplate, args: list[Any]) -> str | None:
        """The key of the instance of ``template`` for ``args``, made now if it was not."""
        full = self._arguments(template, args)
        key = self.key(template.name, full) if full is not None else None
        if full is not None and key is not None and key not in self.program.classes:
            self._instantiate(template, full, key)
        return key

    def _specialised(self, name: str, args: list[Any]) -> str | None:
        """``std::hash<Mine>``, or a template declared and never defined: an explicit
        specialisation the program wrote, if there is one for ``args``."""
        spelling = self._spelling(name, args)
        known = self.keys.get(spelling) if spelling is not None else None
        return known if known in self.program.classes else None

    # -- function templates ------------------------------------------------------

    def function(
        self, func: Function, bindings: Bindings, owner: str | None = None
    ) -> tuple[str, Function | None] | None:
        """The key of the instance of the function template ``func`` - a member template of
        the class ``owner``, if given - for ``bindings``, and the instance itself the first
        time it is asked for; or ``None`` when an argument is a value not worked out here."""
        names = list(func.template or [])
        spelled = self._template_spelled(func, owner)
        key = self.key(spelled, [bindings[name] for name in names])
        if key is None:
            return None
        if key in self.functions:
            return key, None
        written = self.specialisations.get(self.spellings[key])
        if written is not None:
            made = copied(written, {})
        else:
            made = copied(folded_out(func, bindings), self._unpacked(func, bindings))
        made.name, made.template, made.values, made.defaults = key, None, [], []
        made.specialises = None
        self.functions[key] = made
        self.resolve(made, frozenset())
        return key, made

    # -- resolving ---------------------------------------------------------------

    def resolve(self, node: Any, params: frozenset[str]) -> None:
        """Every type and name in ``node`` that is a class template with known arguments made
        its instance's key, ``params`` being the template parameters in scope there."""
        if isinstance(node, CType):
            self._type(node, params)
        elif isinstance(node, list):
            for item in node:
                self.resolve(item, params)
        elif isinstance(node, Node) and not _partial(node):
            self._node(node, params | frozenset(getattr(node, "template", None) or ()))

    def _node(self, node: Node, params: frozenset[str]) -> None:
        if isinstance(node, Call):
            self._typed_test(node, params)
        if isinstance(node, Name):
            self._name(node, params)
        for item in dataclasses.fields(node):
            if item.name != "where":
                self.resolve(getattr(node, item.name), params)

    def _typed_test(self, call: Call, params: frozenset[str]) -> None:
        """GoogleTest's ``RegisterTyped<Test, ::testing::Types<int, double>>(...)``: the test
        class template instantiated for each type, the instances handed to the call - or,
        for ``RegisterTypedSuite<Types>(prefix, "Suite", ...)``, each test of the suite's,
        with its name and the type's place in the list."""
        func = call.func
        if not isinstance(func, Name) or func.last not in TYPED or not func.targs:
            return
        types = func.targs[-1]
        tests = func.targs[:-1] or self._suite(call)
        func.targs = None
        for test in tests:
            call.args.extend(self._typed(test, types, call, params))

    def _typed(self, test: Any, types: Any, call: Call, params: frozenset[str]) -> list[Expr]:
        """One typed test's instances, each named by its key - and, for a suite's, after
        the type's place in the list and the test's name."""
        named = isinstance(call.func, Name) and call.func.last == "RegisterTypedSuite"
        name = _test_name(test.name, call) if named else ""
        found: list[Expr] = []
        for index, kind in enumerate(types.args if isinstance(types, CType) else []):
            key = self.instance(test.name, [kind], params)
            if named:
                found += [
                    Literal(call.where, "int", index, "int"),
                    Literal(call.where, "str", name, "char*"),
                ]
            found.append(Name(call.where, [str(key)]))
        return found

    def _suite(self, call: Call) -> list[Any]:
        """The typed tests of the suite a ``RegisterTypedSuite`` call names, as written."""
        fixture = _fixture(call)
        return [
            CType(name)
            for name, template in self.classes.items()
            if template.decl.bases
            and template.decl.bases[0].ctype.name == fixture
            and name.startswith(f"{fixture}_")
            and name.endswith("_Test")
        ]

    def _type(self, ctype: CType, params: frozenset[str]) -> None:
        for arg in [*ctype.args, *ctype.scope_args]:
            self.resolve(arg, params)
        ctype.args = self._library_defaulted(ctype.name, ctype.args)
        key = self.instance(ctype.name, ctype.args, params)
        if key is not None:
            ctype.name, ctype.args = key, []
        elif ctype.scope_args:
            self._nested_type(ctype, params)

    def _library_defaulted(self, name: str, args: list[Any]) -> list[Any]:
        """The trailing template arguments a standard container was given that C++ defaults,
        off a type spelled out where the parser's own reading cannot reach it - a braced
        list's, a call's - where the program declared no template of the container's name:
        the parser takes them off every type it reads."""
        if self.classes.get(name.split("::")[-1]) is not None:
            return args
        return defaulted(name, args)

    def _nested_type(self, ctype: CType, params: frozenset[str]) -> None:
        """``List<int>::Node``: the class ``List<int>`` has inside it."""
        head, _, last = ctype.name.rpartition("::")
        key = self.instance(head.split("::")[-1], ctype.scope_args, params)
        if key is not None:
            # A nested alias is the type it names in this particular instance.  Keep
            # qualifiers of the use as well as the alias's own, as for a parameter.
            info = self.program.classes[key]
            for member in info.decl.members:
                if isinstance(member, Typedef) and member.name == last:
                    resolved = substituted(ctype, {ctype.name: member.ctype})
                    vars(ctype).update(vars(resolved))
                    return
            nested = f"{key}__{last}"
            ctype.name = nested if nested in self.program.classes else f"{key}::{last}"
            ctype.scope_args = []

    def _name(self, name: Name, params: frozenset[str]) -> None:
        """``Box<int>(1)`` and ``Box<int>::count``: the class the arguments are a template's."""
        self.resolve(name.targs or [], params)
        self.resolve(name.scope_targs or [], params)
        own = "::".join(name.parts) if name.parts[0] == "std" else name.last
        if name.targs and name.targs is not name.scope_targs:
            name.targs[:] = self._library_defaulted(own, name.targs)
        key = self.instance(own, name.targs or [], params)
        if key is not None and name.targs is not name.scope_targs:
            name.parts, name.targs = [key], None
        elif len(name.parts) > 1 and name.scope_targs:
            self._scope(name, params)

    def _scope(self, name: Name, params: frozenset[str]) -> None:
        """``Box<int>::count``: the class whose member is named, an instance."""
        key = self.instance(name.parts[-2], name.scope_targs or [], params)
        if key is not None:
            name.parts[-2] = key
            name.targs = None if name.targs is name.scope_targs else name.targs
            name.scope_targs = None

    def _arguments(self, template: ClassTemplate, args: list[Any]) -> list[Any] | None:
        """``args`` with the template's defaults for those not given."""
        args = [_numbered(arg, self.program) for arg in valued(template.decl, args)]
        bindings = bound(template.parameters, template.decl.defaults, args)
        if bindings is None:
            return None
        return [bindings[name] for name in template.parameters]

    def templated(self, func: Function, bindings: Bindings) -> Bindings:
        """``bindings`` for the copy of ``func``'s body: each *template* parameter's argument
        wrapped, so that ``Cont<double>`` becomes the class template it stands for written with
        ``double``.
        """
        found = self.typed(bindings)
        for name in func.class_templates:
            found[name] = TemplateBinding(bindings[name].name)
        return found

    def _unpacked(self, func: Function, bindings: Bindings) -> Bindings:
        """The bindings a copy of ``func``'s body is written with: the fold expressions over
        each parameter pack already written out by :func:`folded_out`, so the pack - whose
        arguments no single name stands for - is no longer there to be put in."""
        found = self.templated(func, bindings)
        return {name: value for name, value in found.items() if not _is_pack(value)}

    def typed(self, bindings: Bindings) -> Bindings:
        """``bindings`` with the types each class of the program's given for a parameter
        declares: ``T::value_type`` of a ``T`` that is ``Traits`` is ``Traits``'s typedef.

        An alias answered may name a class whose own aliases are what C++ looks through
        next - ``TestFixture`` stands for a class of this instance's whose ``Helper_t`` is
        an alias of its own - so each answer is asked in turn, as far as the aliases go.
        """
        found = dict(bindings)
        pending = dict(bindings)
        # A chain of aliases cannot be longer than the classes the program declares, each
        # one looked through once; ``Traits<T>::Base`` written as ``Traits<T>`` names its
        # own class, which is where a chain of them would never end.
        for _ in range(len(self.program.classes) + 1):
            if not pending:
                break
            deeper = {
                f"{name}::{member}": ctype
                for name, value in pending.items()
                for member, ctype in self._bound_aliases(value)
                if not _same_class(value, ctype)
            }
            pending = {key: ctype for key, ctype in deeper.items() if key not in found}
            found.update(pending)
        return found

    def _bound_aliases(self, value: Any) -> list[tuple[str, CType]]:
        """The aliases of the class a binding stands for, each the type it is here.

        The class is the one the binding names - ``Traits`` - or the instance a class
        template's ``Box<int>`` has been made into; one no instance of has been made yet
        answers with the template's own aliases, its arguments put in, since making an
        instance now would make this instantiation depend on itself.
        """
        if not isinstance(value, CType):
            return []
        if value.args:
            return self._template_aliases(value)
        info = self.program.classes.get(value.name)
        return _aliases(info.decl, {}) if info is not None else []

    def _template_aliases(self, value: CType) -> list[tuple[str, CType]]:
        """The aliases of ``Box<int>``: the instance's, when one has been made - whose own
        text the arguments are already put in - or the template's with them put in here."""
        spelling = self._spelling(value.name.split("::")[-1], list(value.args))
        key = self.keys.get(spelling) if spelling is not None else None
        info = self.program.classes.get(key) if key is not None else None
        if info is not None:
            return _aliases(info.decl, {})
        template = self.classes.get(value.name.split("::")[-1])
        if template is None:
            return []
        args = bound(template.parameters, template.decl.defaults, list(value.args))
        return _aliases(template.decl, args) if args is not None else []

    def _instantiate(self, template: ClassTemplate, args: list[Any], key: str) -> None:
        chosen, bindings = self._chosen(template, args)
        bindings = self.typed(bindings)
        bindings[template.name] = CType(key)
        # The class's own aliases are what C++ looks through next - ``TestFixture`` stands for
        # a class whose ``Helper_t`` is an alias of its own - so the copy of its members below
        # is made once every alias those name has been answered too.
        own = self.typed(_own_types(chosen, bindings))
        bindings.update(own)
        nested = self._nested(chosen, key, bindings)
        decl = _renamed(copied(chosen, bindings), key)
        decl.members = [
            _renamed(member, nested[member.name])
            if isinstance(member, ClassDecl) and member.name in nested
            else member
            for member in decl.members
        ]
        decl.template, decl.specialises, decl.values, decl.defaults = None, None, [], []
        decl.members = [*decl.members, *self._members(template, args, key, chosen, own)]
        info = self.program.register(decl)
        info.origin = template.name
        self.arguments[key] = (template.name, args)
        for names, var in template.statics if chosen is template.decl else []:
            own = copied(var, {**dict(zip(names, args, strict=False)), template.name: CType(key)})
            own.name = own.name.split("::")[-1]
            info.statics[own.name] = own
        self.points[key] = max(self.current, self.defined.get(template.name, 0) + 1)
        self.resolve(decl, frozenset())
        self.made.append(key)

    def _nested(self, decl: ClassDecl, key: str, bindings: Bindings) -> dict[str, str]:
        """The classes declared inside a class template, each instance's own: ``Node`` of
        ``List<int>`` is a class named for it, and its name in the template's body names it."""
        nested = {}
        for member in decl.members:
            if isinstance(member, ClassDecl) and not member.template and not member.specialises:
                own = f"{key}__{member.name}"
                nested[member.name] = own
                bindings[member.name] = CType(own)
                self.spellings[own] = f"{self.spellings[key]}::{member.name}"
        return nested

    def _members(
        self,
        template: ClassTemplate,
        args: list[Any],
        key: str,
        chosen: ClassDecl,
        own: Bindings,
    ) -> Iterator[Function]:
        """The template's members defined outside it, for this instance: its own parameters
        named as the definition names them, and the class's own types - ``own`` - in."""
        if chosen is not template.decl:
            return
        for func in [*template.members, *self.members.get(self.spellings[key], [])]:
            names = func.template or []
            bindings: Bindings = {**own, **dict(zip(names, args, strict=False))}
            bindings[template.name] = CType(key)
            made = copied(func, bindings)
            made.template, made.scope = None, [*func.scope[:-1], key]
            yield _renamed_function(made, template.name, key)

    def _chosen(self, template: ClassTemplate, args: list[Any]) -> tuple[ClassDecl, Bindings]:
        """The declaration an instance is made from: the most specialised partial
        specialisation that matches, or the primary template."""
        matches = self._matches(template, args)
        if not matches:
            return template.decl, dict(zip(template.parameters, args, strict=False))
        if len(matches) == 1:
            return matches[0]
        patterns = [
            (set(part.template or []), self._arguments(template, part.specialises or []) or [])
            for part, _ in matches
        ]
        best = most_specialised(patterns)
        if best is None:
            why = f"an instance of {template.name} more than one partial specialisation matches"
            raise Refusal(why, template.decl.where)
        return matches[best]

    def _matches(
        self, template: ClassTemplate, args: list[Any]
    ) -> list[tuple[ClassDecl, Bindings]]:
        """The partial specialisations ``args`` fit, each with its parameters' values."""
        matches = []
        for partial in template.partials:
            patterns = self._arguments(template, partial.specialises or [])
            found = deduce(patterns, args, set(partial.template or []), self.arguments)
            if found is not None:
                matches.append((partial, found))
        return matches


def valued(decl: ClassDecl, args: list[Any]) -> list[Any]:
    """``args`` with each given for a value parameter as a value: ``B<N>`` names ``N``, which
    reads like a type until the template says it is a value."""
    values = {param.name for param in decl.values}
    names = decl.template or []
    return [
        Name(decl.where, arg.name.split("::")) if _named_value(arg, index, names, values) else arg
        for index, arg in enumerate(args)
    ]


def _named_value(arg: Any, index: int, names: list[str], values: set[str | None]) -> bool:
    plain = isinstance(arg, CType) and not (arg.args or arg.pointer or arg.const or arg.dims)
    return plain and index < len(names) and names[index] in values


#: GoogleTest's registrations of typed tests, which name class templates to instantiate.
TYPED = frozenset({"RegisterTyped", "RegisterTypedSuite"})


def _fixture(call: Call) -> str:
    """The suite a ``RegisterTypedSuite(prefix, "Suite", ...)`` call names."""
    suite = call.args[1] if len(call.args) > 1 else None
    return str(suite.value) if isinstance(suite, Literal) else ""


def _test_name(test: str, call: Call) -> str:
    """``Name`` of the class template ``Suite_Name_Test`` a typed test is."""
    return test[len(_fixture(call)) + 1 : -len("_Test")]


def _same_class(one: Any, other: Any) -> bool:
    """Do two types name the same class, template arguments and all - ``Traits<int>`` and
    ``Traits<int>``?"""
    if not isinstance(one, CType) or not isinstance(other, CType):
        return False
    return (
        one.name.split("::")[-1] == other.name.split("::")[-1]
        and [str(arg) for arg in one.args] == [str(arg) for arg in other.args]
    )


def _aliases(decl: ClassDecl, bindings: Bindings) -> list[tuple[str, CType]]:
    """Each ``typedef`` and ``using X =`` a class declares, as the type it is with
    ``bindings`` put in its text."""
    return [
        (member.name, copied(member.ctype, bindings))
        for member in decl.members
        if isinstance(member, Typedef)
    ]


def _own_types(decl: ClassDecl, bindings: Bindings) -> Bindings:
    """The typedefs a class template declares, each the type it is in this instance: what
    its members' bodies mean by ``TypeParam``."""
    return {
        member.name: substituted(member.ctype, bindings)
        for member in decl.members
        if isinstance(member, Typedef)
    }


def _renamed(decl: ClassDecl, key: str) -> ClassDecl:
    """A class's copy named ``key``, its constructors and destructor with it."""
    old = decl.name
    decl = dataclasses.replace(decl, name=key)
    decl.members = [
        _renamed_function(member, old, key) if isinstance(member, Function) else member
        for member in decl.members
    ]
    return decl


def _renamed_function(func: Function, old: str, key: str) -> Function:
    if func.kind == "constructor" and func.name == old:
        func.name = key
    elif func.kind == "destructor" and func.name == "~" + old:
        func.name = "~" + key
    return func


def _concrete(arg: Any, params: frozenset[str]) -> bool:
    """Does a template argument name no template parameter of the templates around it?"""
    if isinstance(arg, CType):
        head = arg.name.split("::")[0]
        if arg.name in params or head in params or arg.is_auto:
            return False
        return all(_concrete(inner, params) for inner in arg.args)
    return not any(isinstance(node, Name) and node.parts[0] in params for node in _walk(arg))


def _walk(node: Any) -> Iterator[Any]:
    """``node`` and every node inside it."""
    yield node
    if isinstance(node, list):
        for item in node:
            yield from _walk(item)
    elif isinstance(node, Node):
        for item in dataclasses.fields(node):
            yield from _walk(getattr(node, item.name))


#: Each class instance's template and arguments, by its key: what ``Box<T>`` is matched to.
Known = dict[str, tuple[str, list[Any]]]


def deduce(
    patterns: list[Any] | None, args: list[Any], params: set[str], known: Known
) -> Bindings | None:
    """The values of ``params`` that make ``patterns`` the arguments ``args`` - ``T`` of
    ``<T*>`` for ``<int*>`` - or ``None`` if no values do, or there are no patterns."""
    if patterns is None:
        return None
    found: Bindings = {}
    for pattern, arg in zip(patterns, args, strict=True):
        if not match(pattern, arg, params, found, known):
            return None
    return found if params <= found.keys() else None


def match(
    pattern: Any,
    arg: Any,
    params: set[str],
    found: Bindings,
    known: Known,
    vacuous: frozenset[str] = frozenset(),
) -> bool:
    """Does ``arg`` fit ``pattern``, with its parameters given the values in ``found`` -
    adding those it settles?  ``vacuous`` names the parameters a spare slot of a container
    pattern would have deduced, which this kit's one-argument containers cannot."""
    if isinstance(pattern, CType) and isinstance(arg, CType):
        return _match_type(pattern, arg, params, found, known, vacuous)
    if isinstance(pattern, Name) and len(pattern.parts) == 1 and pattern.last in params:
        return _settle(pattern.last, arg, found)
    return _same_value(pattern, arg)


def _match_type(
    pattern: CType,
    arg: CType,
    params: set[str],
    found: Bindings,
    known: Known,
    vacuous: frozenset[str] = frozenset(),
) -> bool:
    if not _match_dims(pattern, arg, params, found):
        return False
    if pattern.name in params and not pattern.args:
        return _match_parameter(pattern, arg, found)
    name, args = known.get(arg.name, (arg.name, arg.args)) if pattern.args else (arg.name, [])
    # C<T> deduces the template C separately from the arguments of its instance.
    if pattern.name in params:
        if not _settle(pattern.name, CType(name), found):
            return False
        pattern = dataclasses.replace(pattern, name=name)
    return _match_args(pattern, arg, name, args, params, found, known, vacuous)


def _match_args(
    pattern: CType,
    arg: CType,
    name: str,
    args: list[Any],
    params: set[str],
    found: Bindings,
    known: Known,
    vacuous: frozenset[str],
) -> bool:
    """The argument's own head and slots against the pattern's, the spare trailing
    parameters settled, and each remaining pair matched recursively."""
    name, args = _sequence_args(name, args)
    # A sequence of integers is one type whichever of its names either side was written
    # with - ``std::index_sequence<N...>`` and ``std::make_index_sequence<3>`` are the
    # ``std::integer_sequence<size_t, ...>`` the standard aliases them to.
    pattern = _canonical_sequence(pattern)
    # The spare trailing parameters go unmatched: the argument carries no slot for them.
    spare = _vacuous_tail(pattern, args, params, vacuous)
    packed = _packed_slot(pattern.args)
    count = len(pattern.args) if packed is None else packed
    if spare is not None:
        count = len(args)
    # A pack's slot stands for however many arguments its tail is, so only the slots
    # before it are compared one for one.
    slots = len(args) if spare is not None or packed is not None else count
    shape = (pattern.name, pattern.pointer, pattern.const, slots)
    if shape != (name, arg.pointer, arg.const, len(args)):
        return False
    pairs = zip(pattern.args[:count], args[:count], strict=True)
    if not all(match(p, a, params, found, known, vacuous) for p, a in pairs):
        return False
    if packed is not None and not _match_pack(pattern.args[packed], args[packed:], params, found):
        return False
    return all(_settle(one, held, found) for one, held in spare or ())


def _is_pack(value: Any) -> bool:
    """Is ``value`` the arguments a call gave a parameter pack, rather than one class
    template - a ``TemplateBinding``, which is a tuple but stands for a single template's
    own head, not a list of arguments?"""
    return isinstance(value, list) or (
        isinstance(value, tuple) and not isinstance(value, TemplateBinding)
    )


def _packed_slot(slots: list[Any]) -> int | None:
    """Where a template's type spells its parameter pack, ``N...`` of
    ``std::integer_sequence<int, N...>`` - the tail's own arguments fill it."""
    if slots and isinstance(slots[-1], Pack):
        return len(slots) - 1
    return None


def _match_pack(pattern: Any, values: list[Any], params: set[str], found: Bindings) -> bool:
    """``N...`` against the arguments a pack's tail stands for: ``N`` is all of them, which
    is what a fold or an expansion writes out one at a time.

    A pack the call wrote no ``<...>`` argument for is bound empty before the arguments are
    matched - nothing was written, so nothing is fixed - and the arguments then fill it:
    ``f(model, 0, std::make_integer_sequence<int, 4>{})`` of ``template <int... N> f(T&,
    int, std::integer_sequence<int, N...>)`` is ``N`` being ``0, 1, 2, 3``, not none of them.
    """
    item = pattern.item
    name = item.name if isinstance(item, CType) and not item.args else None
    if isinstance(item, Name) and len(item.parts) == 1:
        name = item.last
    if name is not None and name in params:
        if found.get(name) == []:
            found[name] = list(values)
            return True
        return _settle(name, list(values), found)
    return False


#: The standard's sequences of integers: ``make_integer_sequence<int, 3>`` *is*
#: ``integer_sequence<int, 0, 1, 2>``, and both of the ``size_t`` ones - ``index_sequence``
#: and ``make_index_sequence`` - are ``integer_sequence<size_t, ...>``, which is the alias
#: the standard spells them as.
SEQUENCE_OF = {
    "std::make_integer_sequence": None,
    "std::make_index_sequence": CType("unsigned long"),
}
#: The ``size_t`` sequences, written: each is an ``integer_sequence`` of one more arguments.
INDEX_SEQUENCE = "std::index_sequence"
#: What a ``size_t`` sequence's element is, as the makers' own element is spelled here.
SIZE_SEQUENCE_ELEMENT = CType("unsigned long")


def _canonical_sequence(pattern: CType) -> CType:
    """``pattern`` with a ``size_t`` sequence spelled as the ``integer_sequence`` it is."""
    name, args = _sequence_args(pattern.name, list(pattern.args))
    if name == pattern.name:
        return pattern
    return dataclasses.replace(pattern, name=name, args=args)


def _sequence_args(name: str, args: list[Any]) -> tuple[str, list[Any]]:
    """An argument's head and slots, a ``make_integer_sequence`` written out as the
    ``integer_sequence`` it is - which is how a parameter spelled ``integer_sequence<int,
    N...>`` reads the tail it must fill."""
    if name == INDEX_SEQUENCE:
        return "std::integer_sequence", [SIZE_SEQUENCE_ELEMENT, *args]
    if name not in SEQUENCE_OF or len(args) != (1 if SEQUENCE_OF[name] is not None else 2):
        return name, args
    element = SEQUENCE_OF[name] or args[0]
    count = args[0] if SEQUENCE_OF[name] is not None else args[1]
    length = constant(count, None) if not isinstance(count, int) else count
    if not isinstance(length, int) or length < 0:
        return name, args
    return "std::integer_sequence", [element, *range(length)]


def sequence_ints(ctype: CType) -> list[int] | None:
    """The integers a value of a standard sequence type stands for, or ``None``.

    ``std::make_integer_sequence<int, 3>{}`` is ``std::integer_sequence<int, 0, 1, 2>{}``,
    and what such a value is *for* is the pack its type carries: a template that takes one
    fills ``int... N`` from the type and never reads the object. So the value is the
    integers themselves - a tuple here - rather than a class the runtime would need to keep
    a shape it can only ever be asked for by its type.
    """
    name, args = _sequence_args(ctype.name, list(ctype.args))
    if name != "std::integer_sequence" or not args:
        return None
    values = [constant(arg, None) if not isinstance(arg, int) else arg for arg in args[1:]]
    whole = [one for one in values if isinstance(one, int) and not isinstance(one, bool)]
    return whole if len(whole) == len(values) else None


# -- folds -----------------------------------------------------------------------


def folded_out(node: Any, bindings: Bindings) -> Any:
    """``node`` with each fold over a parameter pack ``bindings`` gives the arguments of
    written out as the operator applied across them, which is what C++ makes of the fold.

    A Python expression cannot be the fold itself: the pack is one name there, and the
    operator is written once. So the fold is written out where the arguments are known, and
    one a call has not given is left for the run, which is where a template written once for
    every set of arguments reads its pack.

    A part of the tree that holds no fold is the node it already was, so a copy is made only
    of what a fold changed.
    """
    if isinstance(node, Fold):
        return _fold_written(node, bindings)
    if isinstance(node, (list, tuple)):
        items = [folded_out(item, bindings) for item in node]
        unchanged = all(new is old for new, old in zip(items, node, strict=True))
        return node if unchanged else type(node)(items)
    if isinstance(node, Node):
        changes = {
            item.name: folded_out(getattr(node, item.name), bindings)
            for item in dataclasses.fields(node)
            if item.name != "where"
        }
        if all(getattr(node, name) is value for name, value in changes.items()):
            return node
        return dataclasses.replace(node, **changes)
    return node


def _fold_written(fold: Fold, bindings: Bindings) -> Expr:
    """The expression ``fold`` is with the arguments of its pack put in, or the fold itself
    where the pack has none yet."""
    ends = ((fold.pattern, fold.init, fold.right), (fold.init, fold.pattern, False))
    for pattern, init, right in ends:
        named = _pack_named(pattern, bindings)
        if named is None:
            continue
        alone = {key: value for key, value in bindings.items() if key != named}
        items = [
            folded_out(copied(pattern, {**alone, named: value}), alone)
            for value in bindings[named]
        ]
        return _operated(fold, items, init, right)
    return fold


def _pack_named(node: Any, bindings: Bindings) -> str | None:
    """The one parameter pack ``node`` names that a call has given arguments, if it names
    exactly one: a fold over two packs at once is left for the run."""
    if node is None:
        return None
    from .program import walk  # here and not above: program imports this module

    named = {
        name
        for part in walk(node)
        if isinstance(part, Name)
        for name in part.parts
        if _is_pack(bindings.get(name))
    }
    return named.pop() if len(named) == 1 else None


def _operated(fold: Fold, items: list[Expr], init: Expr | None, right: bool) -> Expr:
    """The operator applied across ``items``, grouping from the end ``right`` names, with
    ``init`` at that end where the fold gives one - and the operator's identity where the
    pack is empty and there is none."""
    if fold.op == ",":
        # The comma operator's value is its last operand, and its order is written order.
        ordered = list(items) if init is None else ([init, *items] if right else [*items, init])
        return Comma(fold.where, ordered) if ordered else _nothing(fold)
    if not items:
        return init if init is not None else _nothing(fold)
    total = _grouped(fold, items, right)
    if init is None:
        return total
    if right:
        return Binary(fold.where, fold.op, init, total)
    return Binary(fold.where, fold.op, total, init)


def _grouped(fold: Fold, items: list[Expr], right: bool) -> Expr:
    """``a op (b op c)`` or ``(a op b) op c``: which operand an operator that does not
    associate is grouped with."""
    total = items[-1] if right else items[0]
    rest = items[:-1] if right else items[1:]
    for item in reversed(rest) if right else rest:
        one, other = (item, total) if right else (total, item)
        total = Binary(fold.where, fold.op, one, other)
    return total


def _nothing(fold: Fold) -> Expr:
    """What an empty fold of the comma operator is: no value at all."""
    return Literal(fold.where, "null", None, "void")


def _vacuous_tail(
    pattern: CType, args: list[Any], params: set[str], vacuous: frozenset[str]
) -> list[tuple[str, CType]] | None:
    """The spare trailing template parameters of ``pattern``, with what each stands for -
    or ``None`` when the pattern asks none the argument cannot carry.  A real
    ``std::vector<T>`` is a ``std::vector<T, std::allocator<T>>``, so a pattern of
    ``vector<T, ALLOCATOR>`` against this kit's one-argument ``vector<pair<int, TH1F>>``
    meets an argument one slot short: real C++ deduces ``ALLOCATOR`` from the slot, and the
    value it deduces is the standard allocator of the container's own first argument.  Only
    a bare parameter can be spare, and only one the function's body never names - a
    parameter the body reads stays refused, as no value this kit can work out is one the
    body could rightly use."""
    if not vacuous or len(pattern.args) <= len(args):
        return None
    named = [_spare_name(one, params, vacuous) for one in pattern.args[len(args) :]]
    if not all(name is not None for name in named):
        return None
    held = CType("std::allocator", args=list(args[:1]))
    return [(one, held) for one in named if one is not None]


def _spare_name(one: Any, params: set[str], vacuous: frozenset[str]) -> str | None:
    """The name of the bare template parameter ``one`` is, when it is one a spare slot
    would have deduced and the function's body never reads - or ``None``."""
    if isinstance(one, Name) and len(one.parts) == 1:
        name: str | None = one.last
    elif isinstance(one, CType) and not (one.args or one.pointer or one.dims):
        name = one.name
    else:
        name = None
    return name if name in params and name in vacuous else None


def _match_parameter(pattern: CType, arg: CType, found: Bindings) -> bool:
    """``T*`` against ``int**``: ``T`` is what is left of the argument, ``int*``."""
    if arg.pointer < pattern.pointer:
        return False
    # ``const`` is the constness of what is pointed at, so ``const T`` takes no pointer.
    if pattern.const and not (arg.const and arg.pointer == pattern.pointer):
        return False
    rest = dataclasses.replace(
        arg,
        pointer=arg.pointer - pattern.pointer,
        const=arg.const and not pattern.const,
        reference=arg.reference and not pattern.reference,
        dims=arg.dims[len(pattern.dims) :],
    )
    return _settle(pattern.name, rest, found)


def _match_dims(pattern: CType, arg: CType, params: set[str], found: Bindings) -> bool:
    """``T a[N]`` against ``double[3]``: each size the pattern has, matched to the argument's."""
    if not pattern.dims:
        return True
    if len(arg.dims) < len(pattern.dims):
        return False
    for want, have in zip(pattern.dims, arg.dims, strict=False):
        if isinstance(want, Name) and len(want.parts) == 1 and want.last in params:
            if not isinstance(have, int) or not _settle(want.last, have, found):
                return False
        elif want != have:
            return False
    return True


def _settle(name: str, value: Any, found: Bindings) -> bool:
    """``name`` takes ``value``, or already has one the same."""
    if name not in found:
        found[name] = value
        return True
    return _same_value(found[name], value)


def _same_value(one: Any, other: Any) -> bool:
    """Is ``other`` the value ``one`` is - the same type by its spelling, or the same number?

    A pack's own arguments are compared one by one: a call's written ``<7, 8>`` and the
    sequence its argument is, ``std::integer_sequence<int, 7, 8>``, are the same pack even
    though each was parsed into its own literal nodes.
    """
    if isinstance(one, list) or isinstance(other, list):
        if not (isinstance(one, list) and isinstance(other, list)) or len(one) != len(other):
            return False
        return all(_same_value(mine, theirs) for mine, theirs in zip(one, other, strict=True))
    if isinstance(one, CType) or isinstance(other, CType):
        kinds = isinstance(one, CType) and isinstance(other, CType)
        return kinds and type_spelling(one, {}, None) == type_spelling(other, {}, None)
    return bool(_number(one) == _number(other))


def _number(value: Any) -> Any:
    """A value argument's number: a literal's, or one already worked out."""
    return value.value if isinstance(value, Literal) else value


def _specificity(patterns: list[Any]) -> int:
    """How much of its arguments a partial specialisation fixes: its pointers, ``const``s and
    named types, counted."""
    total = 0
    for pattern in patterns:
        if isinstance(pattern, CType):
            total += pattern.pointer + pattern.const + 1 + _specificity(pattern.args)
        total += isinstance(pattern, Literal)
    return total


def ordering_pattern(func: Function, count: int) -> tuple[set[str], list[Any]]:
    """Only parameters which have arguments at the call take part in ordering."""
    return set(func.template or []), [param.ctype for param in func.params[:count]]


def most_specialised(candidates: list[tuple[set[str], list[Any]]]) -> int | None:
    """Order patterns by deduction both ways, as C++ orders partial specialisations.

    A candidate wins only if every other pattern can be deduced from its pattern
    and the reverse fails. For example, (A*, B) accepts (T*, T) but (T*, T)
    cannot take (A*, B). Counting pointers would miss the repeated parameter.
    """

    def accepts(general: int, specific: int) -> bool:
        names, patterns = candidates[general]
        args = candidates[specific][1]
        if len(patterns) != len(args):
            return False
        bindings: Bindings = {}
        return all(match(p, a, names, bindings, {}) for p, a in zip(patterns, args, strict=True))

    for i in range(len(candidates)):
        others = (j for j in range(len(candidates)) if j != i)
        if all(accepts(j, i) and not accepts(i, j) for j in others):
            return i
    return None


def _partial(node: Node) -> bool:
    """A partial specialisation is a template of its own, instantiated only through its primary."""
    return isinstance(node, ClassDecl) and bool(node.template) and node.specialises is not None


def deduce_call(
    func: Function,
    explicit: list[Any],
    given: list[CType | None],
    known: Known,
    run_typed: bool = False,
) -> Bindings | None:
    """The arguments of the function template ``func`` for a call that writes ``explicit`` in
    its ``<...>`` and passes arguments of the types ``given``: those written, those deduced
    from the arguments as C++ deduces them, then the defaults - or ``None`` if one is left
    unknown, or the arguments contradict each other.

    A parameter that names an argument the call wrote is matched still: C++ fixes the
    value and requires the parameter to take the argument as it then is, so a written
    ``f<double>`` whose parameter is ``const T&`` takes a double and refuses a set.

    ``run_typed`` binds a parameter whose argument has no type here to ``auto`` - the type
    the run carries - which is what a closure's type is: C++ deduces one no program can
    name, so ``F &&test`` of a call with a lambda is a parameter only the run can type.
    """
    names = list(func.template or [])
    params = set(names)
    if len(explicit) > len(names) and not _packs_arguments(func):
        return None
    vacuous = _vacuous_parameters(func, set(names[len(explicit) :]))
    fixed = _written_arguments(func, names, explicit)
    found: Bindings = fixed.copy()
    for param, kind in zip(func.params, given, strict=False):
        pattern = _parameter_pattern(param.ctype)
        if kind is None:
            if run_typed and _its_own_name(pattern, params):
                found.setdefault(pattern.name, CType("auto"))
            continue
        if not _mentions(pattern, params):
            continue
        if _fixed_number(fixed.get(pattern.name), param.ctype, kind):
            # Explicitly fixed arithmetic types use the usual conversions at the call.
            continue
        arg = _argument_type(kind, param.ctype)
        if not match(pattern, arg, params, found, known, vacuous):
            return None
    return _defaulted(names, func.defaults, found)


def _its_own_name(pattern: CType, params: set[str]) -> bool:
    """Is a parameter's type the parameter itself - ``F`` of ``F &&test``, which an argument
    of a type no program can name fills - and not ``F *`` or ``std::vector<F>``, which the
    body works from the type and so needs it named?"""
    return (
        pattern.name in params
        and not pattern.pointer
        and not pattern.dims
        and not pattern.args
    )


def _packs_arguments(func: Function) -> bool:
    """May a call give ``func`` more arguments than it has template parameters, one of them
    being a pack: ``f<1, 2, 3>()`` of ``template <int... N>``."""
    return any(one.pack for one in func.values) or any(param.pack for param in func.params)


def _written_arguments(func: Function, names: list[str], explicit: list[Any]) -> Bindings:
    """Each of a template's parameters given the argument the call wrote for it, a pack's
    own given every argument from its place to the last."""
    packs = {one.name for one in func.values if one.pack}
    fixed: Bindings = {}
    for index, name in enumerate(names):
        if name in packs:
            fixed[name] = list(explicit[index:])
            break
        if index < len(explicit):
            fixed[name] = explicit[index]
    return fixed


def _fixed_number(fixed: Any, param: CType, arg: CType) -> bool:
    """A conversion may bind a const reference, but never a mutable one."""
    if param.pointer or param.dims or (param.reference and not param.const):
        return False
    return isinstance(fixed, CType) and fixed.scalar and arg.scalar


def _defaulted(names: list[str], defaults: list[Any], found: Bindings) -> Bindings | None:
    """``found`` with the defaults of the parameters it lacks - ``None`` if one has none."""
    for index, name in enumerate(names):
        if name not in found:
            default = defaults[index] if index < len(defaults) else None
            if default is None:
                return None
            found[name] = copied(default, found)
    return found


def _parameter_pattern(ctype: CType) -> CType:
    """What an argument is matched against: the parameter without its reference and ``const``
    - ``const T &`` takes an ``int`` as ``T`` - except a reference to an array, which keeps
    the array's size, ``T (&)[N]``."""
    return dataclasses.replace(ctype, reference=False, const=ctype.const and bool(ctype.pointer))


def _argument_type(kind: CType, param: CType) -> CType:
    """An argument's type as deduction sees it: an array is a pointer to its first element,
    unless the parameter is a reference to an array; ``const`` of a value goes."""
    if kind.dims and not (param.reference and param.dims):
        kind = dataclasses.replace(kind, dims=kind.dims[1:], pointer=kind.pointer + 1)
    if not kind.pointer:
        kind = dataclasses.replace(kind, const=False)
    elif param.const and param.pointer == kind.pointer:
        kind = dataclasses.replace(kind, const=True)
    return dataclasses.replace(kind, reference=False)


def _mentions(ctype: Any, params: set[str]) -> bool:
    """Does a parameter's type name one of the template parameters still to be deduced?"""
    if isinstance(ctype, Pack):
        return _mentions(ctype.item, params)
    if isinstance(ctype, CType):
        if ctype.name in params or any(_mentions(arg, params) for arg in ctype.args):
            return True
        return any(_mentions(dim, params) for dim in ctype.dims)
    return isinstance(ctype, Name) and ctype.parts[0] in params


def _pattern_text(ctype: CType) -> str:
    """The parameter pattern is part of the instance key. Both f(T*) and f(T)
    can be instantiated for T=int and need separate bodies."""
    spelled = [_pattern_text(one) if isinstance(one, CType) else str(one) for one in ctype.args]
    joined = ", ".join(spelled)
    head = f"{ctype.name}<{joined}>" if joined else ctype.name
    return "const " * ctype.const + head + "*" * ctype.pointer + "&" * ctype.reference


def _vacuous_parameters(func: Function, params: set[str]) -> frozenset[str]:
    """The template parameters a call cannot deduce but the function can answer without:
    each named in a parameter's type - ``ALLOCATOR`` of ``IsSame(vector<T, ALLOCATOR>&, ...)``
    - and named nowhere else, so the body never reads what the missing slot would have
    given it.  Real C++ deduces these from the extra slots a real container carries; this
    kit's containers are built with one argument, so the slot does not exist to deduce from.
    A function with no body, or one that names the parameter anywhere but in its
    parameters, answers none: a body that reads the parameter has a use no worked-out
    value here could stand for, and the refusal is the honest answer."""
    if func.body is None or not params:
        return frozenset()
    from .program import walk  # here and not above: program imports this module

    asked = {
        name
        for name in params
        if any(_mentions(param.ctype, {name}) for param in func.params)
    }
    return frozenset(
        name
        for name in asked
        if not _mentions(func.returns, {name}) and not _names_it(func.body, walk, name)
    )


def _names_it(body: Node, walk: Any, name: str) -> bool:
    """Does ``body`` name ``name`` anywhere - as a value, or in a type one of its
    declarations or calls writes?  Every node the walk reaches is read through its own
    fields, which is where a name in it is: a node's children are yielded after it, so
    the field read finds each one first."""
    for one in walk(body):
        for item in dataclasses.fields(one):
            if _named_there(getattr(one, item.name), name):
                return True
    return False


def _named_there(value: Any, name: str) -> bool:
    """Does one field of a node name ``name`` - a type, a name, or either inside a list?"""
    if isinstance(value, (CType, Name, Pack)):
        return _mentions(value, {name})
    if isinstance(value, (list, tuple)):
        return any(_named_there(one, name) for one in value)
    return False
