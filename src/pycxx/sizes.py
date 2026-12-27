"""``sizeof``: the bytes a type takes on the platform the engine answers for, as clang and
libc++ lay it out there.

The reference platform is LP64 macOS on ARM64 - :mod:`pycxx.platform` is the authority
for its widths and every other model's - and the layout rules below are the same on each:
a fundamental type's size is its width; a pointer's, a reference's to
anything, the platform's word; an array is its elements end to end. A class of the
program's is laid out as the Itanium C++ ABI does: a pointer to its virtual
table first when it is polymorphic and inherits none, then its bases, then
its data members in order, each at the next offset its alignment allows,
and the whole rounded up to the largest alignment; an empty class is one
byte, and an empty base none. The standard library's classes take what
libc++'s do - the pointer-shaped ones scale with the platform's word, as
:func:`_standard_shapes` has them - and a library's classes what its dialect says
they take (:attr:`~.dialect.Dialect.layouts`) - as a base too. Anything else - a class
nothing gives the layout of, a member whose size is not known - has no size
here, and ``sizeof`` of it is refused.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from typing import Any as Any

from .ctype import SIZES as SIZES
from .ctype import CType as CType
from .dialect import active as active
from .nodes import Binary as Binary
from .nodes import EnumDecl as EnumDecl
from .nodes import Literal as Literal
from .nodes import Name as Name
from .nodes import Unary as Unary
from .nodes import VarDecl as VarDecl
from .platform import Model as Model
from .platform import active as on_platform

__all__ = ["layout", "member_offsets", "rebuild", "size_of"]

#: A size and an alignment, in bytes.
Layout = tuple[int, int]


def _pointer(model: Model) -> Layout:
    """The pointer's size and alignment: the platform's word, both."""
    word = model.pointer_bits // 8
    return word, word


def _tag(model: Model) -> Layout:
    """A ``std::variant``'s tag: an ``int`` as wide as the platform's is."""
    width = model.int_bits // 8
    return width, width


def _standard_shapes(model: Model) -> dict[str, Layout]:
    """libc++'s fixed-shape classes, scaled from the platform's pointer: the 64-bit
    reference platform gives each the bytes it has there, and a 32-bit platform the
    same pointers a 32-bit word holds - the numbers a 32-bit libc++'s headers give."""
    word = model.pointer_bits // 8
    pointer = (word, word)
    triple, pair = (3 * word, word), (2 * word, word)
    return {
        **dict.fromkeys(
            """std::string std::vector std::map std::set std::multimap std::multiset std::list
            std::basic_string""".split(),
            triple,
        ),
        **dict.fromkeys(["std::string_view", "std::shared_ptr", "std::weak_ptr"], pair),
        # ``std::chrono``'s ``rep``: the 64-bit integer a duration counts its ticks in, on
        # every platform the library counts ticks in a 64-bit one.
        **dict.fromkeys(["std::chrono::milliseconds::rep", "std::chrono::nanoseconds::rep",
                         "std::chrono::seconds::rep", "std::chrono::minutes::rep",
                         "std::chrono::hours::rep", "std::chrono::microseconds::rep",
                         "std::chrono::steady_clock::duration::rep"], (8, 8)),
        # ``std::type_info``: a pointer to its virtual table and one to the type's name, as
        # libc++ lays it out on the platform.
        **dict.fromkeys(["std::type_info", "std::type_index",
                         "type_info", "type_index"], pair),
        **dict.fromkeys(["std::unique_ptr", "std::nullptr_t", "nullptr_t"], pointer),
        **dict.fromkeys(
            """std::unordered_map std::unordered_set std::unordered_multimap
            std::unordered_multiset""".split(),
            (5 * word, word),
        ),
        "std::deque": (6 * word, word),
        "std::function": (4 * word, word),
        "std::byte": (1, 1),
    }


#: The pointer's size, and its alignment: the platform's word, as :func:`rebuild` sets it
#: for the model in force.
POINTER: Layout = _pointer(on_platform())

#: libc++'s classes of a fixed shape, whatever their template arguments: how many pointers
#: each holds - a ``std::string`` three, an ``unordered_map`` five - so the size scales with
#: the platform's word; the alignment of the pointers it holds.
STANDARD: dict[str, Layout] = _standard_shapes(on_platform())

#: The standard's class templates that hold one of their arguments and what says which - an
#: ``int`` for libc++'s ``std::variant``, a ``bool`` for ``std::optional`` - the ``int`` as
#: wide as the platform's is.
TAGGED: dict[str, Layout] = {"std::variant": _tag(on_platform()), "std::optional": (1, 1)}

#: The standard's class templates that hold their argument a number of times, and how many.
REPEATS = {"std::complex": 2, "std::atomic": 1}

#: The standard's class templates whose size is their arguments laid out as a struct's members.
AGGREGATES = frozenset({"std::pair", "std::tuple"})


def rebuild() -> None:
    """Answer for the platform in force: the pointer's size and every class of the
    standard's that is pointer-shaped become that platform's, together - as
    :func:`pycxx.platform.activate` calls this when the platform is switched, so the
    tables every module imported follow it without being reloaded."""
    global POINTER
    model = on_platform()
    POINTER = _pointer(model)
    STANDARD.clear()
    STANDARD.update(_standard_shapes(model))
    TAGGED["std::variant"] = _tag(model)


def size_of(ctype: CType, program: Any) -> int | None:
    """``sizeof`` of ``ctype``, or ``None`` when this translator does not know it."""
    found = layout(ctype, program)
    return found[0] if found is not None else None


def layout(ctype: CType, program: Any) -> Layout | None:
    """The size and alignment of ``ctype``: a reference's are those of what it refers to."""
    if ctype.pointer and not ctype.dims:
        return POINTER
    element = _element(ctype, program)
    if element is None or not ctype.dims:
        return element
    count = 1
    for dim in ctype.dims:
        value = constant(dim, program)
        if value is None:
            return None
        count *= value
    return element[0] * count, element[1]


def _element(ctype: CType, program: Any) -> Layout | None:
    """The layout of one element of ``ctype`` - of the pointer, if its elements are pointers."""
    if ctype.pointer:
        return POINTER
    if ctype.enum is not None:
        return _enum(program.enums.get(ctype.enum), program)
    size = SIZES.get(ctype.name)
    if size is not None:
        return size, size
    info = _declared(ctype.name, program)
    if info is not None:
        return _class(info, program)
    library = _library(ctype)
    return library[:2] if library is not None else _standard(ctype, program)


def _declared(name: str, program: Any) -> Any:
    """The class of the program's that ``name`` names, or ``None``.

    A member's type is spelled with the class it is nested in - ``ClassAIns::Transient
    m_cache`` - which C++ resolves through the owner's scope, while a nested class is
    registered under its own name, as the translation writes it (``class Transient``). So a
    qualified name is resolved one owner at a time, and a name that class does not declare is
    no class of the program's: another class of that name in another scope is not this one.
    """
    found = program.classes.get(name)
    if found is not None or "::" not in name:
        return found
    owner, _, last = name.rpartition("::")
    outer = _declared(owner, program)
    if outer is None or not any(decl.name == last for decl in outer.types):
        return None
    return program.classes.get(last)


def _library(ctype: CType) -> tuple[int, int, int | None, bool] | None:
    """A library's class, as its dialect lays it out: by its name, or its name with its
    template arguments as the library spells them."""
    layouts = active().layouts
    found = layouts.get(ctype.name)
    if found is None and ctype.args:
        spelled = ",".join(str(getattr(arg, "name", arg)) for arg in ctype.args)
        found = layouts.get(f"{ctype.name}<{spelled}>")
    return found


def _enum(decl: EnumDecl | None, program: Any) -> Layout | None:
    """An enum is the integer type under it: ``int`` unless it is written."""
    if decl is None or decl.underlying is None:
        return 4, 4
    return layout(decl.underlying, program)


def _standard(ctype: CType, program: Any) -> Layout | None:
    """A class of the standard library's, as libc++ on ARM64 lays it out."""
    fixed = STANDARD.get(ctype.name)
    if fixed is not None:
        return fixed
    if ctype.name.endswith("::rep") and "chrono" in ctype.name:
        # A duration's ``rep``: the integer it counts ticks in, a 64-bit one.
        return 8, 8
    kinds = [arg for arg in ctype.args if isinstance(arg, CType)]
    if kinds and len(kinds) == len(ctype.args):
        return _composed(ctype.name, kinds, program)
    return _sized_template(ctype, program)


def _composed(name: str, kinds: list[CType], program: Any) -> Layout | None:
    """A standard class template of types, laid out from theirs."""
    if name in AGGREGATES:
        return _struct(kinds, program)
    tag = TAGGED.get(name)
    if tag is not None:
        return _tagged(kinds, tag, program)
    count = REPEATS.get(name)
    part = layout(kinds[0], program) if count is not None else None
    return (count * part[0], part[1]) if count is not None and part is not None else None


def _sized_template(ctype: CType, program: Any) -> Layout | None:
    """``std::array<T, N>``: ``N`` of ``T``; ``std::bitset<N>``: ``N`` bits in the words
    the platform's ``long`` holds, as the library packs them - 64-bit words on the
    reference platform, whose ``long`` is that wide."""
    if ctype.name == "std::array" and len(ctype.args) == 2 and isinstance(ctype.args[0], CType):
        count = constant(ctype.args[1], program)
        part = layout(ctype.args[0], program)
        return (part[0] * count, part[1]) if part is not None and count is not None else None
    if ctype.name == "std::bitset" and len(ctype.args) == 1:
        bits = constant(ctype.args[0], program)
        if bits is None:
            return None
        word = on_platform().long_bits
        return word // 8 * max(1, -(-bits // word)), word // 8
    return None


#: The classes whose placement is being worked out right now: a class that reaches itself - deriving
#: from itself, or holding one of itself, neither of which a C++ compiler accepts but a macro may
#: still declare - would otherwise ask for its own layout for ever.
_LAID_OUT: set[str] = set()


def _class(info: Any, program: Any) -> Layout | None:
    """A class of the program's, as the Itanium ABI lays it out: one byte when empty."""
    found = _extent(info, program)
    if found is None:
        return None
    end, align = found
    if info.decl.aligned is not None:
        wanted = _alignment(info.decl.aligned, program)
        if wanted is None:
            return None
        align = max(align, wanted)
    return (_aligned(max(end, 1), align), align)


def _alignment(given: Any, program: Any) -> int | None:
    """What ``alignas(...)`` asks for: a type's alignment, or a number of bytes."""
    if isinstance(given, CType):
        found = layout(given, program)
        return found[1] if found is not None else None
    return constant(given, program)


def _extent(info: Any, program: Any) -> Layout | None:
    """Where a class's last member ends - its size before the padding that rounds it to its
    alignment, which a derived class may reuse - and its alignment.

    This is where a class's layout is entered, so this is where a class that reaches itself stops:
    ``class A : public A`` and ``struct Self { Self inner; }`` are declarations no C++ compiler
    accepts, but a macro may still write one, and following it would never end.
    """
    if info.name in _LAID_OUT:
        return None
    _LAID_OUT.add(info.name)
    try:
        return _measured(info, program)
    finally:
        _LAID_OUT.discard(info.name)


def _measured(info: Any, program: Any) -> Layout | None:
    """A class's extent, one level in - :func:`_extent` keeps the walk from reaching itself."""
    if info.decl.kind == "union":
        return _union([_member_type(var.ctype) for var in info.fields.values()], program)
    start = _start(info, program)
    if start is None:
        return None
    placed = _field_offsets(info.fields, program, start[0], start[1])
    return None if placed is None else placed[:2]


def _start(info: Any, program: Any) -> Layout | None:
    """Where a class's own members begin - after its virtual table's pointer, when it has one of its
    own, and after its bases - and the alignment they give it."""
    found = _placement(info, program)
    return None if found is None else found[:2]


#: Where a class's own members begin, their alignment, and where each of its bases sits.
Placement = tuple[int, int, tuple[tuple[CType, int], ...]]


def _placement(info: Any, program: Any) -> Placement | None:
    """The one walk over a class's virtual table's pointer and its bases, which both ``sizeof``
    (:func:`_extent`) and the members' offsets (:func:`member_offsets`) read."""
    decl = info.decl
    offset, align, bases = 0, 1, []
    if _polymorphic(info, program) and not any(
        _polymorphic_base(base.ctype, program) for base in decl.bases
    ):
        offset, align = POINTER
    for base in decl.bases:
        found = _base(base.ctype, program)
        if found is None:
            return None
        at = _aligned(offset, found[1])
        bases.append((base.ctype, at))
        offset = at + found[0]
        align = max(align, found[1])
    return offset, align, tuple(bases)


def member_offsets(info: Any, program: Any) -> dict[str, int] | None:
    """Each data member's byte offset by name - the numbers a dictionary hands out through
    ``TDataMember::GetOffset`` - or ``None`` when this kit does not work the class's layout out.

    This is the one authority for those numbers: the translation writes them on the class it emits
    (``_cxx_offsets_``), so the reflection layer and ``cppstd.cells.byte_offset`` read the same map
    and a macro can neither be told one offset and write at another.

    A base's members are in it at the offsets they sit at in a class of this one's, because a macro
    that walks a class walks its bases too - roottest's ``datamodelevolution`` recurses with
    ``((char *)obj) + cl->GetBaseClassOffset(baseCl)`` and the base's own ``TClass``, so the object
    is this one while the member asked for is the base's. A union's members all start where it does;
    a static member has no offset and is not in ``info.fields``.
    """
    found: dict[str, int] = {}
    if info.decl.kind == "union":
        return dict.fromkeys(info.fields, 0)
    placed = _placement(info, program)
    if placed is None:
        return None
    for ctype, at in placed[2]:
        inherited = _base_members(ctype, program, at)
        if inherited is None:
            return None
        found.update(inherited)
    fields = _field_offsets(info.fields, program, placed[0], placed[1])
    if fields is None:
        return None
    found.update(fields[2])
    return found


def _field_offsets(
    members: dict[str, VarDecl], program: Any, offset: int, align: int
) -> tuple[int, int, dict[str, int]] | None:
    """The fields' end, strictest alignment and offsets; an anonymous union's take one place."""
    found: dict[str, int] = {}
    active: int | None = None
    at = 0
    for name, var in members.items():
        group = var.union_group
        if group is not None and group == active:
            found[name] = at
            continue
        if group is not None:
            laid = _union(
                [_member_type(one.ctype) for one in members.values() if one.union_group == group],
                program,
            )
            active = group
        else:
            laid = layout(_member_type(var.ctype), program)
            active = None
        if laid is None:
            return None
        size, own = laid
        offset = _aligned(offset, own)
        at = offset
        found[name] = offset
        offset += size
        align = max(align, own)
    return offset, align, found


def _base_members(ctype: CType, program: Any, at: int) -> dict[str, int] | None:
    """A base's members, moved to where the base sits in the class derived from it: none for a base
    this kit has no layout of, whose members then answer no offset at all."""
    info = _declared(ctype.name, program)
    if info is None:
        return None
    own = member_offsets(info, program)
    return None if own is None else {name: at + offset for name, offset in own.items()}


def _member_type(ctype: CType) -> CType:
    """A reference member takes a pointer's room."""
    return CType("void", pointer=1) if ctype.reference else ctype.value()


def _base(ctype: CType, program: Any) -> Layout | None:
    """The room a base takes in a class derived from it: none when it is empty, all of it when
    it is plain old data, and up to its last member otherwise - the Itanium ABI lets a
    derived class's members use the padding after it."""
    info = _declared(ctype.name, program)
    if info is None:
        library = _library(ctype)
        if library is None or library[2] is None:
            return None
        return library[2], library[1]
    extent = _extent(info, program)
    if extent is None or not extent[0] or not _plain(info, program):
        return extent
    return _class(info, program)


def _plain(info: Any, program: Any) -> bool:
    """Is a class plain old data, as clang has it for layout - trivial, with no virtual table
    and no constructor, destructor or assignment of its own, and of standard layout: its
    members all public or all not, in one class of its bases and it, and plain themselves?"""
    own = (info.name, "~" + info.name, "operator=")
    if _polymorphic(info, program) or any(name in own for name in info.methods):
        return False
    if len({var.hidden for var in info.fields.values()}) > 1:
        return False
    return _plain_bases(info, program) and all(
        _plain_member(var, program) for var in info.fields.values()
    )


def _plain_bases(info: Any, program: Any) -> bool:
    """Bases of plain old data, none of which has members when the class has its own."""
    bases = [_declared(base.ctype.name, program) for base in info.decl.bases]
    if not all(base is not None and _plain(base, program) for base in bases):
        return False
    return not (info.fields and any(base.fields for base in bases))


def _plain_member(var: VarDecl, program: Any) -> bool:
    """A member that is a number, a pointer, or of a class that is plain old data."""
    inner = _declared(var.ctype.name, program)
    plain = var.ctype.pointer > 0 or inner is None or _plain(inner, program)
    return plain and not var.ctype.reference


def _laid(fields: list[CType], program: Any, offset: int, align: int) -> Layout | None:
    """Members laid out one after the other from ``offset``, each at its alignment: where the
    last ends, and the strictest alignment."""
    for ctype in fields:
        found = layout(ctype, program)
        if found is None:
            return None
        size, own = found
        offset = _aligned(offset, own) + size
        align = max(align, own)
    return offset, align


def _struct(fields: list[CType], program: Any) -> Layout | None:
    """A struct of ``fields``, its size rounded up to its alignment."""
    found = _laid(fields, program, 0, 1)
    if found is None:
        return None
    return _aligned(max(found[0], 1), found[1]), found[1]


def _tagged(kinds: list[CType], tag: Layout, program: Any) -> Layout | None:
    """``std::variant<A, B>`` and ``std::optional<T>`` as libc++ lays them out: room for the
    largest alternative, then the ``tag`` that tells which is held."""
    found = _union(kinds, program)
    if found is None:
        return None
    align = max(found[1], tag[1])
    return _aligned(_aligned(found[0], tag[1]) + tag[0], align), align


def _union(fields: list[CType], program: Any) -> Layout | None:
    """A union reaches as far as its largest member, at the strictest member's alignment."""
    found = [layout(ctype, program) for ctype in fields]
    sizes = [item for item in found if item is not None]
    if len(sizes) != len(found):
        return None
    return max((item[0] for item in sizes), default=0), max((i[1] for i in sizes), default=1)


def _polymorphic(info: Any, program: Any, seen: frozenset[str] = frozenset()) -> bool:
    """Has the class, or a class of the program's it derives from, a virtual function?

    ``seen`` is the lineage being asked, so a class that reaches itself - ``class A : public A`` -
    stops there instead of asking for ever."""
    if info.name in seen:
        return False
    if any(func.virtual for funcs in info.methods.values() for func in funcs):
        return True
    return any(
        _polymorphic_base(base.ctype, program, seen | {info.name}) for base in info.decl.bases
    )


def _polymorphic_base(ctype: CType, program: Any, seen: frozenset[str] = frozenset()) -> bool:
    info = _declared(ctype.name, program)
    if info is None:
        library = _library(ctype)
        return library is not None and library[3]
    return _polymorphic(info, program, seen)


def _aligned(offset: int, align: int) -> int:
    return -(-offset // align) * align


def constant(value: Any, program: Any) -> int | None:
    """An array's size or a template's value argument, when it is an integer constant: a
    number, an enumerator or ``const`` global given a number, or arithmetic on them."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    rule = CONSTANTS.get(type(value))
    return rule(value, program) if rule is not None else None


def _literal_constant(value: Literal, program: Any) -> int | None:
    return int(value.value) if value.kind in ("int", "char") else None


def _negated(value: Unary, program: Any) -> int | None:
    inner = constant(value.operand, program) if value.op == "-" else None
    return -inner if inner is not None else None


def _named_constant(value: Name, program: Any) -> int | None:
    """A ``const`` integral global given a constant, an enumerator, or a constant of the
    library's headers that the program never declares.

    A macro writes an enumerator where C++ needs a number - ``int a[kSize]``, or a template's
    value argument ``Proxy<T, ROOT::kSTLvector>`` - and the enumeration's items in order give
    it: the first is zero where nothing was written, and each after one more than the last.
    An enumeration a header defines and the program only includes by angle bracket is no
    enumeration of the program's, so the dialect - which knows the library's headers - is
    asked its number.
    """
    alone = program is not None and len(value.parts) == 1
    found = program.globals.get(value.last) if alone else None
    if found is not None and found.ctype.const and found.ctype.integral:
        return constant(found.init, program)
    # A macro names an enumerator bare or through the namespace it is declared in -
    # ``kSTLvector`` inside ``ROOT``, ``ROOT::kSTLvector`` outside it - and both are it.
    enumeration = _enumeration_of(value, program) if program is not None else None
    if enumeration is not None:
        running: int | None = None
        for item, written in enumeration.items:
            running = constant(written, program) if written is not None else (
                0 if running is None else running + 1)
            if item == value.last:
                return running
        return None
    asked = active().library_constant
    return asked("::".join(value.parts)) if asked is not None else None


def _enumeration_of(value: Name, program: Any) -> Any:
    """The enumeration whose item ``value`` names: the one the qualifier names for a scoped
    ``Kind::kUnknown``, whose names belong to no scope around it, or, for a bare name, the
    enumeration declared with that item.

    A scoped enumerator is what a class template's value parameter is often given -
    ``RColumnElement<bool, ENTupleColumnType::kUnknown>`` - and without it the specialisation
    is one for arguments the translator cannot work out.
    """
    if len(value.parts) > 1:
        found = program.enums.get(value.parts[-2])
        if found is not None:
            return found
    return program.enumerator_enum.get(value.last)


def _operated(value: Binary, program: Any) -> int | None:
    operation = OPERATIONS.get(value.op)
    left, right = constant(value.left, program), constant(value.right, program)
    if operation is None or left is None or right is None or (value.op == "/" and right == 0):
        return None
    return int(operation(left, right))


#: The arithmetic a constant array size may be written with.
OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1),
}


#: How each kind of expression gives the integer constant it is, if it is one.
CONSTANTS: dict[type, Callable[[Any, Any], int | None]] = {
    Literal: _literal_constant,
    Name: _named_constant,
    Binary: _operated,
    Unary: _negated,
}
