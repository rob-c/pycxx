"""C++ statements as Python statements, one C++ line's worth at a time.

Blocks become indentation, ``if``/``while`` stay themselves, a counted
``for`` whose bound cannot change becomes ``for i in range(...)`` and any
other ``for`` a ``while`` with its step written at the end and before each
``continue``. A ``do``-``while`` is a ``while True`` that tests at the
bottom, a ``switch`` an ``if``/``elif`` chain - or, when a case falls into
the next, a one-pass loop that keeps falling. Each line written remembers
the C++ line it came from.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Callable as Callable
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from typing import Any as Any
from typing import ClassVar as ClassVar

from .base import P as P
from .ctype import STRINGS as STRINGS
from .ctype import CType as CType
from .dialect import active as active
from .emit_calls import CallEmitter as CallEmitter
from .errors import Refusal as Refusal
from .errors import Where as Where
from .loops import (
    assigned_names as assigned_names,
)
from .loops import (
    bound_of as bound_of,
)
from .loops import (
    cases as cases,
)
from .loops import (
    does_nothing as does_nothing,
)
from .loops import (
    ends_in_jump as ends_in_jump,
)
from .loops import (
    is_literal_step as is_literal_step,
)
from .loops import (
    jumps as jumps,
)
from .loops import (
    read_names as read_names,
)
from .loops import (
    stable as stable,
)
from .loops import (
    without_break as without_break,
)
from .movement import POINTED, names_in
from .nodes import (
    Assign as Assign,
)
from .nodes import (
    Binary as Binary,
)
from .nodes import (
    Block as Block,
)
from .nodes import (
    Break as Break,
)
from .nodes import (
    Call as Call,
)
from .nodes import (
    Case as Case,
)
from .nodes import (
    ClassDecl as ClassDecl,
)
from .nodes import (
    Comma as Comma,
)
from .nodes import (
    Continue as Continue,
)
from .nodes import (
    DeclStmt as DeclStmt,
)
from .nodes import (
    Delete as Delete,
)
from .nodes import (
    DoWhile as DoWhile,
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
    For as For,
)
from .nodes import (
    Goto as Goto,
)
from .nodes import (
    If as If,
)
from .nodes import (
    Index as Index,
)
from .nodes import (
    InitList as InitList,
)
from .nodes import (
    Label as Label,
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
    RangeFor as RangeFor,
)
from .nodes import (
    Return as Return,
)
from .nodes import (
    Stmt as Stmt,
)
from .nodes import (
    Switch as Switch,
)
from .nodes import (
    Throw as Throw,
)
from .nodes import (
    Try as Try,
)
from .nodes import (
    Typedef as Typedef,
)
from .nodes import (
    Unary as Unary,
)
from .nodes import (
    VarDecl as VarDecl,
)
from .nodes import (
    While as While,
)
from .pairs import paired_sines as paired_sines
from .pointwise import Moved, moved
from .program import walk as walk

__all__ = ["StmtEmitter", "Loop", "STOPS"]

#: The types a compound assignment must convert back into: rounded, wrapped or narrowed.
NARROW = frozenset(
    {
        "float",
        "short",
        "char",
        "signed char",
        "unsigned char",
        "unsigned short",
        "unsigned int",
        "unsigned long",
        "unsigned long long",
        "bool",
    }
)

#: The compound assignments a character written through a ``char*`` may be changed with.
CHAR_OPERATORS = frozenset({"+=", "-=", "&=", "|=", "^="})

#: For ``i op bound`` stepping up (``True``) or down: what ``range``'s stop adds to the bound.
STOPS = {
    ("<", True): "",
    (">", False): "",
    ("!=", True): "",
    ("!=", False): "",
    ("<=", True): " + 1",
    (">=", False): " - 1",
}


@dataclass
class Loop:
    """A loop or switch being written: what ``continue`` must do first, and what ``break`` means."""

    kind: str
    step: list[Expr] = field(default_factory=list)


def _moved_pointer(target: CType | None) -> bool:
    """Is ``p += n`` of this type a pointer moved along an array - which Python's ``+=`` on
    the array would instead add to each element of?"""
    return target is not None and target.is_pointer and not target.is_object_pointer


class StmtEmitter(CallEmitter):
    """The emitter's layer for statements."""

    loops: list[Loop]

    def local_variable(self, decl: VarDecl) -> None:
        raise NotImplementedError

    def local_class(self, decl: ClassDecl) -> None:
        raise NotImplementedError

    def local_enum(self, decl: EnumDecl) -> None:
        raise NotImplementedError

    def returns(self) -> Any:
        """The C++ type the function being written returns, or ``None``."""
        raise NotImplementedError

    def return_local(self, node: Return) -> bool:
        raise NotImplementedError

    def statement(self, node: Stmt) -> None:
        self._STATEMENTS[type(node)](self, node)

    def body(self, node: Stmt) -> None:
        """A statement as the indented body of the line just written."""
        with self.out.indented(), self.scoped():
            self._lone(node)

    def _lone(self, node: Stmt) -> None:
        """What a loop or a branch is of: a block, or one statement with no braces round it."""
        self._pair([node])
        self.statement(node)

    def _pair(self, body: list[Stmt]) -> None:
        """Note which sines of ``body`` are compiled together with a cosine (:mod:`.pairs`)."""
        self.paired |= paired_sines(body)

    def _block_statement(self, node: Block) -> None:
        with self.scoped():
            self.statements(node.body)

    def statements(self, body: list[Stmt]) -> None:
        """Statements in a row; after a local whose destructor does something, the rest in a
        ``try`` whose ``finally`` runs it - where C++ runs it, as the scope ends, whatever way.

        A run of declarations shares one ``try``: C++ runs all their destructors at the same
        scope end, in reverse construction order, so one guard carries the whole run's meaning.
        Nesting one guard per declaration is not only deeper than that - a run of twenty-six
        ``ofstream`` locals nests past the number of blocks Python's own compiler accepts in
        a function, and ROOT's own tests write runs that long.
        """
        self._pair(body)
        index = 0
        total = len(body)
        while index < total:
            stmt = body[index]
            if not self._declares(stmt):
                outer, self.destructed = self.destructed, None
                try:
                    self.statement(stmt)
                finally:
                    self.destructed = outer
                index += 1
                continue
            ending: list[str] = []
            while index < total and self._declares(body[index]):
                outer, self.destructed = self.destructed, ending
                try:
                    self.statement(body[index])
                finally:
                    self.destructed = outer
                index += 1
            if ending:
                self._destroyed_after(body[index:], ending, stmt)
                return

    def _declares(self, stmt: Stmt) -> bool:
        """Does this statement declare something a destructor could belong to?"""
        return isinstance(stmt, DeclStmt) or (isinstance(stmt, ClassDecl) and bool(
            stmt.declarators))  # ``struct Raii {...} guard("x");``

    def _destroyed_after(
        self, rest: list[Stmt], ending: list[str], stmt: Stmt
    ) -> None:
        self.out.line("try:", stmt.where)
        with self.out.indented():
            self.statements(rest)
        self.out.line("finally:", stmt.where)
        with self.out.indented():
            for destruction in reversed(ending):
                self.out.line(destruction, stmt.where)

    #: The statements that destroy the locals just declared whose destructors must run as their
    #: scope ends, or ``None`` where no scope is being written for them to end with.
    destructed: list[str] | None = None

    def _declarations(self, node: DeclStmt) -> None:
        for decl in node.decls:
            self.local_variable(decl)

    def _nothing(self, node: Stmt) -> None:
        pass

    def _class_statement(self, node: ClassDecl) -> None:
        self.local_class(node)

    def _enum_statement(self, node: EnumDecl) -> None:
        self.local_enum(node)

    # -- expression statements -------------------------------------------------

    def _expression(self, node: ExprStmt) -> None:
        self.expression_statement(node.expr)

    def expression_statement(self, expr: Expr) -> None:
        """``expr;``, with assignments, ``++`` and ``delete`` written as the statements they are.

        A call handed a holder with ``std::move`` leaves that holder null, as C++ does: the
        name the object was given away through is emptied after the call, so that what a
        later statement or the scope's end asks of it finds an empty holder rather than the
        object the callee now owns.
        """
        special = self._EXPRESSIONS.get(type(expr))
        if special is not None and special(self, expr):
            return
        self.out.line(self._finished(self.value(expr), expr), expr.where)
        self._given_away(expr)

    def _finished(self, text: str, expr: Expr) -> str:
        """The Python for ``expr;``'s value, with the method that finishes a temporary of a class
        whose end does something - C++ destroys it there, and a result wrapper nobody looked at
        throws over the error it carries."""
        ctype = self.typeof(expr) if isinstance(expr, Call) else None
        if ctype is None or ctype.pointer or ctype.reference or ctype.is_array:
            return text
        method = active().discarded(ctype.name)
        return text if method is None else f"{text}.{method}()"

    def _given_away(self, expr: Expr) -> None:
        """The locals a call gave away with ``std::move``, emptied after it returned."""
        for name in moved_from(expr):
            symbol = self.symbol(name)
            ctype = self.typeof(name)
            if symbol is None or ctype is None or symbol.kind not in ("local", "param"):
                continue
            if ctype.is_smart and not self._given_by_reference(expr, name):
                self.out.line(f"{symbol.py} = None", expr.where)
                # The emptied holder is written as an assignment, so a lambda that gave one
                # away says ``nonlocal`` for it, as it does for any name its body assigns.
                self.assigned(symbol)

    def _given_by_reference(self, expr: Expr, name: Name) -> bool:
        """Is the moved holder given to a reference parameter, which binds to the holder itself?

        ``f(const std::unique_ptr<T> &p)`` moves nothing: the parameter is the caller's holder
        under another name, and it holds its object still when the call returns.
        """
        for node in walk(expr):
            if isinstance(node, Call):
                params = self._parameters_of(node)
                for at, arg in enumerate(node.args or []):
                    if at < len(params) and params[at].reference:
                        if _given_away_name(arg) is name:
                            return True
        return False

    def _parameters_of(self, call: Call) -> list[CType]:
        """What each of ``call``'s arguments is given to, where the callee is the program's."""
        func = call.func
        if isinstance(func, Name):
            return self.program.parameter_types(call)
        if isinstance(func, Member):
            owner = self.typeof(func.obj)
            if owner is not None:
                return self.program.method_types(owner.name, func.name, len(call.args))
        return []

    def _assign_statement(self, expr: Assign) -> bool:
        called = self._free_compound_call(expr)
        if called is not None:
            self.out.line(called[0], expr.where)
            return True
        target = expr.target
        stored = self.stored_through(expr, result=False)
        if stored is not None:
            self.out.line(stored, expr.where)
            return True
        if self._character(target):
            self._character_store(expr)
            return True
        if self._through_char_pointer(target):
            self._put_char(expr)
            return True
        return self._plain_assignment(expr)

    def _plain_assignment(self, expr: Assign) -> bool:
        target = self._cast_target(expr.target)
        refusal = self._unassignable(target)
        if refusal is not None:
            raise self.refuse(refusal, expr)
        lhs = self._stored_into(target)
        if isinstance(target, Name):
            self.assigned(self.symbol(target))
        if lhs.startswith("getattr(") and lhs.endswith(")"):
            # ``pass = 0`` of a name that is a Python keyword, which only ``setattr`` can write.
            self.out.line(f"setattr({lhs[8:-1]}, {self.assigned_value(expr)})", expr.where)
            return True
        self.out.line(self._assignment(expr, lhs), expr.where)
        return True

    def _stored_into(self, target: Expr) -> str:
        """What an assignment stores into: ``*p`` of a ``char *`` as its first element, which
        reading it as a character of a string would not let be stored into."""
        if isinstance(target, Unary) and target.op == "*" and self._walks(target.operand):
            return f"{self.at(target.operand, P.POSTFIX)}[0]"
        value = self.value(target)
        inherited = _INHERITED_READ.fullmatch(value) if isinstance(target, Name) else None
        if inherited is None:
            return value
        # ``gDirectory = f`` inside a method of a class derived from a library's class: the
        # object has no member of that name - an ``fXxx`` would have been read from it - so
        # C++ finds the library's own global, which the host keeps. ``inherited(...)`` reads
        # it, but a call has no attribute to store in: the host is what is written.
        return self.attribute(inherited.group(2), inherited.group(1))

    def _assignment(self, expr: Assign, lhs: str) -> str:
        """The Python of ``lhs op= v``: a C string moved along by ``s += n``, Python's own
        ``op=`` where no C conversion is to be made, else the value stored anew."""
        if expr.op == "+=" and self._walks(expr.target):
            return f"{lhs} = {lhs}[{self.value(expr.value)}:]"
        if expr.op != "=" and self._in_place(expr) and not self._fused(expr):
            return f"{lhs} {expr.op} {self._operand(expr)}"
        return f"{lhs} = {self.assigned_value(expr)}"

    def _operand(self, expr: Assign) -> str:
        """What ``x op= v`` applies: ``v``, or - appended to a string - the character a
        ``char`` is, which Python's ``str`` would not add as a number."""
        value = self.value(expr.value)
        if expr.op != "+=":
            return value
        target, added = self.typeof(expr.target), self.typeof(expr.value)
        if target is None or added is None or not _texts(target):
            return value
        chars = added.name in ("char", "signed char", "unsigned char")
        return f"cstr({value})" if chars and added.scalar else value

    def _character(self, target: Expr) -> bool:
        """Is ``target`` a character of a string that is a variable of its own - a char array
        or a ``std::string`` - which a new string can be stored in?"""
        if not isinstance(target, Index) or not isinstance(target.obj, (Name, Member, Index)):
            return False
        owner = self.typeof(target.obj)
        if owner is None or not owner.is_string or (owner.pointer and not owner.dims):
            return False
        symbol = self.symbol(target.obj) if isinstance(target.obj, Name) else None
        return symbol is None or symbol.kind != "param" or symbol.cell

    def _character_store(self, expr: Assign) -> None:
        """``s[i] = c``: ``s`` given the string with that character changed."""
        assert isinstance(expr.target, Index)
        obj = expr.target.obj
        owner = self.typeof(obj)
        terminated = owner is not None and bool(owner.dims)
        if isinstance(obj, Name):
            self.assigned(self.symbol(obj))
        text, index = self.value(obj), self.value(expr.target.index)
        char = self.assigned_value(expr)
        self.out.line(f"{text} = with_char({text}, {index}, {char}, {terminated})", expr.where)

    def _through_char_pointer(self, target: Expr) -> bool:
        """Is ``target`` a character written through a ``char*`` - into memory from
        ``new char[n]``, which every pointer into it shares?"""
        if not isinstance(target, Index):
            return False
        owner = self.typeof(target.obj)
        return owner is not None and owner.is_string and bool(owner.pointer) and not owner.dims

    def _put_char(self, expr: Assign) -> None:
        """``p[i] = c``: written into the buffer ``p`` points into, in place."""
        assert isinstance(expr.target, Index)
        buffer, index = self.value(expr.target.obj), self.value(expr.target.index)
        value = self.assigned_value(expr)
        if expr.op in CHAR_OPERATORS:  # ``p[i] += 1``: the byte there, changed
            value = f"char_at({buffer}, {index}) {expr.op[0]} ({self.value(expr.value)})"
        elif expr.op != "=":
            raise self.refuse(f"changing a character through a char* with {expr.op}", expr)
        self.out.line(f"put_char({buffer}, {index}, {value})", expr.where)

    def _unassignable(self, target: Expr) -> str | None:
        """Why assigning to ``target`` has no Python that does the same, if it has none."""
        if isinstance(target, Unary):
            return self._through_pointer(target)
        if isinstance(target, Index):
            owner = self.typeof(target.obj)
            if owner is not None and owner.is_string and not owner.dims:
                return "changing one character of a string in place"
        if not isinstance(target, (Name, Index, Member)):
            return "assigning to something that is not a variable"
        return None

    def _through_pointer(self, target: Unary) -> str | None:
        if target.op != "*":
            return "assigning to something that is not a variable"
        found = self.typeof(target.operand)
        if found is not None and found.is_class and not found.is_pointer:
            return "assigning through an object that is a value, not a place"
        return None

    def _fused(self, expr: Assign) -> bool:
        """Is ``x += a * b`` one fused multiply-add, which clang makes of it as of ``x + a * b``?"""
        if expr.op not in ("+=", "-="):
            return False
        operation = Binary(expr.where, expr.op[:-1], expr.target, expr.value)
        if self.contraction(operation) is not None:
            return True
        # A product the translation cannot type is fused into a variable known to be a number.
        # One that may be an object keeps its own ``+=``: stored anew it would be another object.
        target = self.typeof(expr.target)
        return (
            target is not None and target.scalar and self.loose_contraction(operation) is not None
        )

    def _in_place(self, expr: Assign) -> bool:
        """Can ``x op= v`` be written as Python's own ``op=`` - no C conversion to make?"""
        target = self.typeof(expr.target)
        if _moved_pointer(target):
            return False
        if target is not None and not target.scalar:
            return True
        if expr.op in ("/=", "%=", ">>=", "<<="):
            return False
        if target is None:
            return True
        if target.name in NARROW:
            return False
        value = self.typeof(expr.value)
        return not target.integral or (value is not None and value.integral)

    def _increment_statement(self, expr: Unary) -> bool:
        if expr.op not in ("++", "--"):
            return False
        called = self._free_call(expr)
        if called is not None:
            self.out.line(called[0], expr.where)
            return True
        own = self.own_operator(expr.operand, "operator" + expr.op, int(expr.postfix))
        if own is not None:
            self.out.line(own, expr.where)
            return True
        if isinstance(expr.operand, Unary) and expr.operand.op in ("++", "--"):
            return self._stepped_statement(expr)
        op = "+=" if expr.op == "++" else "-="
        one = Literal(expr.where, "int", 1, "int")
        return self._assign_statement(Assign(expr.where, op, expr.operand, one))

    def _stepped_statement(self, expr: Unary) -> bool:
        """``(++c)--;``: both steps are taken on ``c``, and the value is thrown away - the one
        step ``++i++`` leaves, the copy it was taken on being a copy (:meth:`._stepped`)."""
        assert isinstance(expr.operand, Unary)
        inner = expr.operand
        if inner.postfix:
            if inner.op != expr.op:
                raise self.refuse(f"{expr.op} of what {inner.op} left, which steps each way", expr)
            return self._increment_statement(inner)
        for step in (inner, Unary(expr.where, expr.op, inner.operand)):
            self._increment_statement(step)
        return True

    def _delete_statement(self, expr: Delete) -> bool:
        found = self.typeof(expr.operand)
        if expr.array or (found is not None and found.element().scalar):
            # The memory is Python's to free; a pointer that is not a variable is let go of.
            held = isinstance(expr.operand, (Name, Member, Index))
            line = f"{self.value(expr.operand)} = None" if held else self.value(expr.operand)
            self.out.line(line, expr.where)
            return True
        self.out.line(f"delete({self.value(expr.operand)})", expr.where)
        return True

    def _comma_statement(self, expr: Comma) -> bool:
        for item in expr.items:
            self.expression_statement(item)
        return True

    def _throw_statement(self, expr: Throw) -> bool:
        if expr.operand is None:
            self.out.line("raise", expr.where)
            return True
        value = self.value(expr.operand)
        if value.split("(")[0] not in ("RuntimeError", "ValueError", "IndexError", "Exception"):
            value = f"CppException.from_value({value})"
        self.out.line(f"raise {value}", expr.where)
        return True

    def _read_statement(self, expr: Binary) -> bool:
        if expr.op != ">>" or not self._streams(expr):
            return False
        targets: list[Expr] = []
        root: Expr = expr
        while isinstance(root, Binary) and root.op == ">>":
            targets.insert(0, root.right)
            root = root.left
        stream = self.value(root)
        for target in targets:
            if self._quoted(target):
                # ``in >> std::quoted(s)``: the quoted form read into ``s``, whose
                # delimiters and escapes an extraction of ``s``'s own type knows nothing
                # of - the runtime's reader takes them, and the store is ``s``'s own.
                held = target.args[0]
                if isinstance(held, Name) and self.symbol(held) is not None:
                    self.assigned(self.symbol(held))
                read = f"quoted_extract({stream}, {self.value(held)})"
                self.out.line(self.store_expression(held, read)[0], expr.where)
                continue
            read = self.read_expression(stream, target)
            if self._held_through(target):
                self.out.line(self.store_expression(target, read)[0], expr.where)
            else:
                symbol = self.symbol(target) if isinstance(target, Name) else None
                if symbol is not None:
                    self.assigned(symbol)
                self.out.line(f"{self.value(target)} = {read}", expr.where)
        return True

    def _quoted(self, target: Expr) -> bool:
        """``std::quoted(s)``: a target of ``>>`` that is a call, not a variable - the
        one extraction whose read is not of its argument's own type."""
        return (
            isinstance(target, Call)
            and isinstance(target.func, Name)
            and target.func.last == "quoted"
            and (len(target.func.parts) == 1 or target.func.parts[0] == "std")
            and len(target.args) == 1
        )

    def _call_statement(self, expr: Call) -> bool:
        return self.call_statement(expr)

    _EXPRESSIONS: ClassVar[dict[type, Callable[[StmtEmitter, Any], bool]]] = {
        Assign: _assign_statement,
        Unary: _increment_statement,
        Delete: _delete_statement,
        Comma: _comma_statement,
        Throw: _throw_statement,
        Binary: _read_statement,
        Call: _call_statement,
    }

    # -- branches ----------------------------------------------------------------

    def _if(self, node: If) -> None:
        chosen = self.constant_value(node.cond) if node.constexpr else None
        if chosen is not None:
            # ``if constexpr``: the other branch is not compiled, and need not make sense here.
            branch = node.then if chosen else node.orelse
            with self.scoped():
                if node.init is not None:
                    self.statement(node.init)
                if branch is not None:
                    self.statement(branch)
            return
        with self.scoped():
            if node.init is not None:
                self.statement(node.init)
            test = self.test(node.cond)
            self.out.line(f"if {test}:", node.where)
            self.body(node.then)
            self._orelse(node.orelse)

    def _orelse(self, orelse: Stmt | None) -> None:
        while (
            isinstance(orelse, If) and orelse.init is None and not isinstance(orelse.cond, VarDecl)
        ):
            mark = self.out.mark()
            test = self.condition(orelse.cond)
            if self.out.mark() != mark:
                self.out.truncate(mark)
                break
            self.out.line(f"elif {test}:", orelse.where)
            self.body(orelse.then)
            orelse = orelse.orelse
        if orelse is not None:
            self.out.line("else:", orelse.where)
            self.body(orelse)

    def test(self, cond: Expr | VarDecl) -> str:
        """What ``if (...)`` tests; a declaration in the condition is declared first."""
        if isinstance(cond, VarDecl):
            self.local_variable(cond)
            return self.condition(Name(cond.where, [cond.name]))
        return self.condition(cond)

    # -- loops ---------------------------------------------------------------------

    def loop_body(self, body: Stmt, loop: Loop) -> None:
        """A loop's body, indented, with ``break`` and ``continue`` meaning this loop."""
        with self.out.indented():
            self.loop_statements(body, loop)

    def loop_statements(self, body: Stmt, loop: Loop) -> None:
        """A loop's body at the indentation already open."""
        self.loops.append(loop)
        try:
            with self.scoped():
                self._lone(body)
        finally:
            self.loops.pop()

    def _while(self, node: While) -> None:
        written = active().while_loop
        if written is not None and written(self, node):
            return
        self.while_loop(node)

    def while_loop(self, node: While) -> None:
        """``while (c) s`` as ``while c:`` - or, declaring in its condition, a ``while True``
        that tests the declaration each turn."""
        if isinstance(node.cond, VarDecl):
            self.out.line("while True:", node.where)
            with self.out.indented(), self.scoped():
                test = self.test(node.cond)
                self.out.line(f"if not ({test}):", node.where)
                with self.out.indented():
                    self.out.line("break", node.where)
                self.loop_statements(node.body, Loop("loop"))
            return
        self.out.line(f"while {self.condition(node.cond)}:", node.where)
        self.loop_body(node.body, Loop("loop"))

    def _do(self, node: DoWhile) -> None:
        written = active().do_loop
        if written is not None and written(self, node):
            return
        if jumps(node.body, Continue):
            first = self.fresh("first")
            self.out.line(f"{first} = True", node.where)
            test = self._truth_at(node.cond, P.OR + 1)
            self.out.line(f"while {first} or {test}:", node.where)
            with self.out.indented():
                self.out.line(f"{first} = False", node.where)
                self.loop_statements(node.body, Loop("loop"))
            return
        self.out.line("while True:", node.where)
        with self.out.indented():
            self.loop_statements(node.body, Loop("loop"))
            self.out.line(f"if not ({self.condition(node.cond)}):", node.cond.where)
            with self.out.indented():
                self.out.line("break", node.cond.where)

    def _for(self, node: For) -> None:
        with self.scoped():
            if self.counted(node):
                return
            if node.init is not None:
                self.statement(node.init)
            test = "True" if node.cond is None else self.condition(node.cond)
            self.out.line(f"while {test}:", node.where)
            steps = _items(node.step)
            with self.out.indented():
                self.loop_statements(node.body, Loop("loop", steps))
                for step in steps:
                    self.expression_statement(step)

    def counted(self, node: For) -> bool:
        """``for (int i = a; i < b; ++i)`` as ``for i in range(a, b)``, when that is the same."""
        found = _counter(node) or self._outer_counter(node)
        if found is None:
            return False
        decl, op, bound, step = found
        if not self._countable(decl, bound, node):
            return False
        start = self.store(decl.ctype, decl.init) if decl.init is not None else "0"
        stop = self._stop(op, bound, step)
        if stop is None:
            return False
        stride = "" if step == 1 else f", {step}"
        turns = f"range({start}, {stop}{stride})"
        if isinstance(node.init, DeclStmt):
            self._counted_body(node, decl, turns, step)
        else:
            self._counted_past(node, decl, turns, step)
        return True

    def _outer_counter(self, node: For) -> tuple[VarDecl, str, Expr, int] | None:
        """``for (i = 0; i < n; ++i)`` of an ``int i`` declared before it: a counted loop too,
        as one that declares its counter is, where ``i`` is a plain variable of the function's
        and nothing leaves the loop before its end."""
        start = node.init.expr if isinstance(node.init, ExprStmt) else None
        if not isinstance(start, Assign) or start.op != "=" or not isinstance(start.target, Name):
            return None
        symbol = self.symbol(start.target)
        if symbol is None or symbol.kind not in ("local", "param") or symbol.alias is not None:
            return None
        if symbol.ctype is None or jumps(node.body, Break):
            return None
        decl = VarDecl(node.where, start.target.last, symbol.ctype, start.value, "=")
        found = _counted_by(node, decl)
        return None if found is None or decl.name in names_in(found[2]) else found

    def _counted_past(self, node: For, decl: VarDecl, turns: str, step: int) -> None:
        """The loop of a counter that outlives it, which is then one step past the last turn."""
        taken = self.fresh("turns")
        self.out.line(f"{taken} = {turns}", node.where)
        self._counted_body(node, decl, taken, step)
        symbol = self.lookup(decl.name)
        stride = "" if step == 1 else f" * {step}"
        self.out.line(f"{self.use(symbol)[0]} = {taken}.start + len({taken}){stride}", node.where)

    def _counted_body(self, node: For, decl: VarDecl, turns: str, step: int) -> None:
        """The loop over ``turns``, or where its body is empty the bounds alone: the counter is
        the loop's own, so nothing is left of a loop that does nothing but count. C++ programs
        count so to pass the time, a million turns at once, which Python cannot afford."""
        written = active().counted_loop
        if written is not None and written(self, node, decl, turns):
            return
        if does_nothing(node.body):
            self.out.line(turns, node.where)
            return
        self._turned(node, decl, turns, step)

    def _turned(self, node: For, decl: VarDecl, turns: str, step: int) -> None:
        """The loop as it is written, behind a test that has done it all at once if it can be."""
        found = moved(node.body, decl.name, self.typeof) if step == 1 else None
        if found is None:
            self.turn_by_turn(node, decl, turns)
            return
        self.out.line(f"if not moved_at_once({turns}, {self._moved(found)}):", node.where)
        with self.out.indented():
            self.turn_by_turn(node, decl, turns)

    def turn_by_turn(self, node: For, decl: VarDecl, turns: str) -> None:
        """A counted loop as it is written: a turn of Python's for each of C++'s."""
        own = isinstance(node.init, DeclStmt)
        symbol = self.declare(decl.name, "local", decl.ctype) if own else self.lookup(decl.name)
        self.out.line(f"for {symbol.py} in {turns}:", node.where)
        self.loop_body(node.body, Loop("loop"))

    def _moved(self, found: Moved) -> str:
        """The arguments that say what a loop moves: to where, from where, and which of it."""
        places = (found.target, found.at), (found.source, found.begin)
        given = [
            f"{self.value(held)}, {'0' if begin is None else self.value(begin)}"
            for held, begin in places
        ]
        if found.chosen is not None:
            op, limit, other = found.chosen
            given.append(f"{op!r}, {self.value(limit)}, {self.value(other)}")
        return ", ".join(given)

    def _countable(self, decl: VarDecl, bound: Expr, node: For) -> bool:
        if not decl.ctype.integral or decl.name in self.cell_names():
            return False
        moved = self.program.movement.of(node.body)
        if decl.name in moved or self._moves(bound, moved):
            return False
        found = self.typeof(bound)
        if found is not None and not found.integral:
            return False
        return stable(bound, node.body)

    def _moves(self, bound: Expr, moved: set[str]) -> bool:
        """Is a loop's bound changed by what its body ``moved``, or by being asked for?"""
        moved = moved | self.program.movement.of(bound)
        names = names_in(bound)
        if names & self.cell_names():  # what has its address taken may be what is pointed at
            names.add(POINTED)
        return bool(names & moved)

    def _stop(self, op: str, bound: Expr, step: int) -> str | None:
        """Where ``range`` stops for ``i op bound`` stepping by ``step``, if it can say."""
        if op == "!=" and abs(step) != 1:
            return None
        offset = STOPS.get((op, step > 0))
        if offset is None:
            return None
        return f"{self.at(bound, P.ADD)}{offset}" if offset else self.value(bound)

    def cell_names(self) -> set[str]:
        raise NotImplementedError

    def _break(self, node: Break) -> None:
        self.out.line("break", node.where)

    def _continue(self, node: Continue) -> None:
        loop = next(loop for loop in reversed(self.loops) if loop.kind != "switch")
        if loop.kind == "falling":
            raise self.refuse("a continue inside a switch whose cases fall through", node)
        for step in loop.step:
            self.expression_statement(step)
        self.out.line("continue", node.where)

    def _label(self, node: Label) -> None:
        """``again:`` - the loop it heads is written already, so only what it labels is."""
        self._lone(node.body)

    def _goto(self, node: Goto) -> None:
        """``goto again;``, which the label it names made a ``continue`` of its loop."""
        if not node.lowered:
            raise self.refuse("a goto forward to a label, or across a loop's edge", node)
        self.out.line("continue", node.where)

    def _return(self, node: Return) -> None:
        self._answered(node)
        if self.return_local(node):
            return
        if node.value is None:
            self.out.line("return", node.where)
            return
        returns = self.returns()
        if returns is None or returns.is_void:
            self.out.line(f"return {self.value(node.value)}", node.where)
            return
        kind = returns if returns.reference else returns.value()
        expr = self.store(kind, node.value)
        if (
            not kind.reference
            and kind.name == "int"
            and not kind.pointer
            and isinstance(node.value, Binary)
            and node.value.op in ("+", "-")
        ):
            expr = f"i32({expr})"
        self.out.line(f"return {expr}", node.where)

    def _answered(self, node: Return) -> None:
        """Keep the type a ``return`` answers with, which a caller may have to ask for.

        C++ deduces the type of a function written without ``-> T`` from its returns, and a
        library is told it: ROOT's frames write a column of the type ROOT's own compilation
        deduced, and the translation - which keeps only the Python - must say it. A return
        of no value, or one whose type the translation cannot name, is no type to tell.
        """
        if not self.contexts:
            return
        found = self.typeof(node.value) if node.value is not None else None
        self.contexts[-1].carried_type(found)

    # -- switch ----------------------------------------------------------------------

    def _switch(self, node: Switch) -> None:
        groups = cases(node.body.body)
        if node.body.body and not isinstance(node.body.body[0], Case):
            raise self.refuse("a statement in a switch before its first case", node)
        subject = self._subject(node)
        falls = any(not ends_in_jump(stmts) for _, stmts in groups[:-1])
        breaks = any(jumps(Block(node.where, without_break(s)), Break) for _, s in groups)
        if falls or breaks:
            self._falling_switch(node, subject, groups)
        else:
            self._chained_switch(subject, groups)

    def _subject(self, node: Switch) -> str:
        value = self.value(node.cond)
        if isinstance(node.cond, Name) and self.symbol(node.cond) is not None:
            return value
        subject = self.fresh("switch")
        self.out.line(f"{subject} = {value}", node.where)
        return subject

    def _labels(self, subject: str, labels: list[Case], others: list[Expr]) -> str:
        values = [self.value(case.value) for case in labels if case.value is not None]
        if any(case.value is None for case in labels):
            rest = [self.value(value) for value in others]
            return f"{subject} not in ({', '.join(rest)},)" if rest else "True"
        if len(values) == 1:
            return f"{subject} == {values[0]}"
        return f"{subject} in ({', '.join(values)})"

    def _chained_switch(self, subject: str, groups: list[tuple[list[Case], list[Stmt]]]) -> None:
        ordered = sorted(groups, key=lambda group: _is_default(group[0]))
        self.loops.append(Loop("switch"))
        try:
            for index, (labels, stmts) in enumerate(ordered):
                self.out.line(self._branch(index, subject, labels), labels[0].where)
                self._statements(without_break(stmts))
        finally:
            self.loops.pop()

    def _branch(self, index: int, subject: str, labels: list[Case]) -> str:
        """The ``if``/``elif``/``else`` line of one group of a switch's cases."""
        if _is_default(labels):
            return "else:" if index else "if True:"
        word = "elif" if index else "if"
        return f"{word} {self._labels(subject, labels, [])}:"

    def _statements(self, body: list[Stmt], fall: tuple[str, Where] | None = None) -> None:
        """Statements indented in a scope of their own; with ``fall``, first set that flag."""
        with self.out.indented(), self.scoped():
            if fall is not None:
                self.out.line(f"{fall[0]} = True", fall[1])
            self.statements(body)

    def _falling_switch(
        self, node: Switch, subject: str, groups: list[tuple[list[Case], list[Stmt]]]
    ) -> None:
        fall = self.fresh("fall")
        every = [case.value for labels, _ in groups for case in labels if case.value is not None]
        self.out.line(f"{fall} = False", node.where)
        self.out.line("while True:", node.where)
        self.loops.append(Loop("falling"))
        try:
            with self.out.indented():
                for labels, stmts in groups:
                    test = self._labels(subject, labels, every)
                    self.out.line(f"if {fall} or {test}:", labels[0].where)
                    self._statements(stmts, (fall, labels[0].where))
                self.out.line("break", node.where)
        finally:
            self.loops.pop()

    def _case(self, node: Case) -> None:
        raise self.refuse("a case label outside the top of a switch body", node)

    # -- the rest ---------------------------------------------------------------------

    def _try(self, node: Try) -> None:
        handlers = node.handlers
        if len(handlers) > 1 and handlers[-1].decl is not None:
            raise self.refuse("a try with several catch clauses for different types", node)
        self.out.line("try:", node.where)
        self.body(node.body)
        handler = handlers[0]
        with self.scoped():
            decl = handler.decl
            if decl is not None and decl.name:
                symbol = self.declare(decl.name, "local", decl.ctype)
                self.out.line(f"except Exception as {symbol.py}:", handler.where)
            else:
                self.out.line("except Exception:", handler.where)
            self.body(handler.body)

    def _range_for(self, node: RangeFor) -> None:
        written = active().range_loop
        if written is not None and written(self, node):
            return
        self.range_loop(node)

    def range_loop(self, node: RangeFor, sequence: str | None = None) -> None:
        """``for (x : c)`` as ``for x in c`` - or over ``sequence``, the Python of a sequence
        a dialect's loop already evaluated."""
        with self.scoped():
            iterable, element = (self._iterable(node.iterable) if sequence is None
                                 else (f"iterate({sequence})", None))
            decl = node.decl
            if decl.binding is not None:
                names = [self.declare(name, "local").py for name in decl.binding]
                self.out.line(f"for {', '.join(names)} in {iterable}:", node.where)
            elif self._writes_elements(decl, node):
                self._indexed_for(node, iterable, element)
                return
            else:
                ctype = element if decl.ctype.is_auto else decl.ctype
                symbol = self.declare(decl.name, "local", ctype)
                self.out.line(f"for {symbol.py} in {iterable}:", node.where)
            self.loop_body(node.body, Loop("loop"))

    def element_type(self, node: RangeFor) -> CType | None:
        """The type a range ``for`` gives its element: as declared, or, for ``auto``, the
        container's element type where the translation knows it - what :meth:`range_loop`
        declares it with, for a dialect writing the loop's body its own way."""
        if not node.decl.ctype.is_auto:
            return node.decl.ctype
        element: CType | None = self._iterable(node.iterable)[1]
        return element

    def _iterable(self, node: Expr) -> tuple[str, Any]:
        found = self.typeof(node)
        text = self.value(node)
        if isinstance(node, InitList):
            return text, self._one_element(node)
        if found is not None and (found.is_array or found.is_pointer):
            return text, found.element()
        if found is not None and self._library_container(found):
            first = found.args[0]
            return text, first if isinstance(first, CType) else None
        return f"iterate({text})", None

    def _one_element(self, node: InitList) -> CType | None:
        """The one type every item of a braced list is, which C++ deduces as its elements':
        ``for (auto &&r : {a, b, c})`` of three of one class is three of that class. ``None``
        where they differ, or where one of them is of a type the translation does not know."""
        found = [self.typeof(item) for item in node.items]
        if not found or any(each is None for each in found):
            return None
        one = found[0]
        assert one is not None
        return one if all(each is not None and each.name == one.name for each in found) else None

    def _library_container(self, found: CType) -> bool:
        """A ``std::vector<T>`` and its like, which Python iterates - not a map, whose entries
        are pairs, nor a class template of the macro's own, walked by its ``begin()``."""
        own = found.name in self.program.classes
        return bool(found.args) and "map" not in found.name and not own

    def _writes_elements(self, decl: VarDecl, node: RangeFor) -> bool:
        if not decl.ctype.reference or decl.ctype.const:
            return False
        return decl.name in assigned_names(node.body) | read_names(node.body)

    def _indexed_for(self, node: RangeFor, iterable: str, element: Any) -> None:
        index = self.fresh("i")
        container = self.fresh("items")
        self.out.line(f"{container} = {iterable}", node.where)
        self.out.line(f"for {index} in range(len({container})):", node.where)
        alias = Index(node.where, Name(node.where, [container]), Name(node.where, [index]))
        self.declare(
            container,
            "local",
            CType("auto", dims=[None]) if element is None else CType(element.name, dims=[None]),
        )
        self.declare(index, "local", CType("int"))
        self.declare(node.decl.name, "local", element, alias=alias)
        self.loop_body(node.body, Loop("loop"))

    # -- calls that are assignments ------------------------------------------------

    def call_statement(self, expr: Call) -> bool:
        """``sprintf(buf, ...)``, ``std::swap(a, b)``, ``s.append(t)``: calls that assign."""
        func = expr.func
        if isinstance(func, Name):
            writer = self._WRITERS.get(func.last)
            if writer is not None and (len(func.parts) == 1 or func.parts[0] == "std"):
                writer(self, expr)
                return True
            return False
        if isinstance(func, Member):
            return self._member_statement(func, expr)
        return False

    def _buffer(self, expr: Call, count: int) -> tuple[str, bool]:
        """The buffer a C string function writes into, and whether the caller passed it -
        when no variable here can be given the text in place of a buffer."""
        if len(expr.args) < count:
            raise self.refuse("a C string function with too few arguments", expr)
        target = expr.args[0]
        passed = False
        if isinstance(target, Name):
            symbol = self.symbol(target)
            passed = symbol is not None and symbol.kind == "param" and not symbol.cell
            if symbol is not None and not passed:
                self.assigned(symbol)
        if isinstance(target, Index) and not isinstance(target.index, (Name, Literal)):
            # ``strcpy(arr[num++], ...)``: the element worked out once, read and written
            at = self.fresh("at")
            self.out.line(f"{at} = {self.value(target.index)}", expr.where)
            return f"{self.at(target.obj, P.POSTFIX)}[{at}]", passed
        return self.value(target), passed

    def _written(self, expr: Call, count: int, text: str | Callable[[str], str]) -> None:
        """``buffer`` given ``text`` - or what ``text`` makes of the buffer: into memory from
        ``new char[n]`` in place, else as the new string of its variable
        (:func:`~xrdroot.cppstd.buffers.text_into`)."""
        buffer, passed = self._buffer(expr, count)
        text = text(buffer) if callable(text) else text
        if passed:
            self.out.line(f"text_into({buffer}, {text}, True)", expr.where)
        else:
            self.out.line(f"{buffer} = text_into({buffer}, {text})", expr.where)

    def _sprintf(self, expr: Call) -> None:
        args = ", ".join(self.value(arg) for arg in expr.args[1:])
        self._written(expr, 2, f"cformat({args})")

    def _snprintf(self, expr: Call) -> None:
        size = self.at(expr.args[1], P.ADD) if len(expr.args) > 1 else ""
        args = ", ".join(self.value(arg) for arg in expr.args[2:])
        self._written(expr, 3, f"cformat({args})[: {size} - 1]")

    def _strftime(self, expr: Call) -> None:
        """``strftime(buf, size, fmt, tt)``: the time formatted into ``buf``, which is a
        ``char[]`` the call returns its text for rather than writing through."""
        size = self.at(expr.args[1], P.ADD) if len(expr.args) > 1 else ""
        args = ", ".join(self.value(arg) for arg in expr.args[2:4])
        self._written(expr, 4, f"formatted_time({args})[: {size} - 1]")

    def _advanced(self, expr: Call) -> None:
        """``std::advance(it, n)``: the iterator the variable keeps, moved ``n`` along -
        the rebind C++ does to its own, which a bare call statement would drop."""
        if len(expr.args) != 2:
            raise self.refuse(f"std::advance with {len(expr.args)} arguments", expr)
        moved = self.value(expr.args[1])
        self.out.line(f"{self.value(expr.args[0])} = advance({self.value(expr.args[0])}, {moved})",
                      expr.where)

    def _memset(self, expr: Call) -> None:
        """``memset(buf, c, n)``: the first ``n`` characters ``c``, the rest of the
        buffer kept - at the offset a moved destination gives, which C++'s pointer
        arithmetic spelled."""
        fill = self.value(expr.args[1]) if len(expr.args) > 1 else "0"
        count = self.value(expr.args[2]) if len(expr.args) > 2 else "0"
        buffer, offset = self._mem_destination(expr)
        self._mem_written(expr, f"filled({buffer}, {fill}, {count}, {offset})", buffer)

    def _memcpy(self, expr: Call) -> None:
        """``memcpy(buf, src, n)`` - and ``memmove``, whose overlap a copy of the text
        handles, as Python's own strings give: the first ``n`` of ``src``, the rest of
        the destination kept, at the offset a moved destination spells."""
        source = self.value(expr.args[1]) if len(expr.args) > 1 else "''"
        count = self.value(expr.args[2]) if len(expr.args) > 2 else "0"
        buffer, offset = self._mem_destination(expr)
        self._mem_written(expr, f"copied({buffer}, {source}, {count}, {offset})", buffer)

    def _mem_written(self, expr: Call, call: str, buffer: str) -> None:
        """The write a mem function makes, as the statement it is.

        A buffer a variable holds is given the new text, since a Python string cannot be
        written into; an array - the ``zipBuffer.get() + 1`` of a pointer into one - is
        written where it lies by ``filled`` and ``copied`` themselves, so the call is the
        whole statement and nothing tries to assign to an expression.
        """
        self.out.line(f"{buffer} = {call}" if _storable(buffer) else call, expr.where)

    def _mem_destination(self, expr: Call) -> tuple[str, str]:
        """A mem function's destination: the buffer, and its offset - ``buf + k`` is the
        buffer at ``k``, which C++'s pointer arithmetic spells and the write splices
        around."""
        target = expr.args[0] if expr.args else None
        if (isinstance(target, Binary) and target.op == "+"
                and isinstance(target.left, Name) and self.symbol(target.left) is not None):
            return self.value(target.left), self.value(target.right)
        return (self.value(target) if target is not None else "''"), "0"

    def _strcpy(self, expr: Call) -> None:
        text = f"cstr({self.value(expr.args[1])})" if len(expr.args) > 1 else ""
        if len(expr.args) > 2:
            text += f"[: {self.value(expr.args[2])}]"
        self._written(expr, 2, text)

    def _strcat(self, expr: Call) -> None:
        text = f"cstr({self.value(expr.args[1])})" if len(expr.args) > 1 else ""
        if len(expr.args) > 2:
            text += f"[: {self.value(expr.args[2])}]"
        self._written(expr, 2, lambda buffer: f"cstr({buffer}) + {text}")

    def _swap(self, expr: Call) -> None:
        if len(expr.args) != 2:
            raise self.refuse("std::swap of other than two things", expr)
        for arg in expr.args:
            if isinstance(arg, Name) and self.symbol(arg) is not None:
                self.assigned(self.symbol(arg))
        a, b = (self.value(arg) for arg in expr.args)
        if self._swaps_in_place(expr.args[0], expr.args[1]):
            self.out.line(f"{a}.{active().vector_swap}({b})", expr.where)
            return
        self.out.line(f"{a}, {b} = {b}, {a}", expr.where)

    def _swaps_in_place(self, left: Expr, right: Expr) -> bool:
        """Whether ``std::swap`` of these names is their class's own in-place swap."""
        if not (isinstance(left, Name) and isinstance(right, Name)):
            return False
        one, other = self.symbol(left), self.symbol(right)
        if one is None or other is None or one.ctype is None or other.ctype is None:
            return False
        if one.ctype.name != other.ctype.name:
            return False
        return one.ctype.name.rsplit("::", 1)[-1] in active().containers

    def _getline(self, expr: Call) -> None:
        if len(expr.args) < 2:
            raise self.refuse("std::getline without a string to read into", expr)
        target = expr.args[1]
        if isinstance(target, Name) and self.symbol(target) is not None:
            self.assigned(self.symbol(target))
        delimiter = "".join(self.value(arg) for arg in expr.args[2:3])
        line = f"{self.value(target)} = {self.value(expr.args[0])}.getline({delimiter})"
        self.out.line(line, expr.where)

    def _transform(self, expr: Call) -> None:
        if len(expr.args) == 5:  # of two ranges, the second as long as the first
            other, begin = self._iterator(expr.args[2], expr, "begin")
            op = f"{self.value(expr.args[4])}, {other}, {begin}"
            self._copied_range(expr, op, expr.args[3])
            return
        if len(expr.args) != 4:
            raise self.refuse(f"std::transform with {len(expr.args)} arguments", expr)
        self._copied_range(expr, self.value(expr.args[3]), expr.args[2])

    def _copy(self, expr: Call) -> None:
        if len(expr.args) != 3:
            raise self.refuse("std::copy without a range and a place to copy it to", expr)
        self._copied_range(expr, "None", expr.args[2])

    def _copied_range(self, expr: Call, op: str, out: Expr) -> None:
        """``std::transform`` or ``std::copy`` of ``[first, last)`` into ``out``, stored anew."""
        source, start, stop = self.iterator_range(expr.args[0], expr.args[1], expr)
        target, at = self._destination(out, expr)
        call = f"transformed({source}, {start}, {stop}, {target}, {at}, {op})"
        root = out
        while isinstance(root, Binary):
            root = root.left
        if isinstance(root, Call) and self._container_end(root) is not None:
            # ``out.begin()``, or the free function ``std::begin(out)``, names the container
            # the write reaches - the variable it is a position in.
            func = root.func
            root = func.obj if isinstance(func, Member) else root.args[0]
        if not isinstance(root, (Name, Member, Index)):
            # Written in place: a string made anew has nowhere to be stored.
            self.out.line(call, expr.where)
            return
        if isinstance(root, Name):
            self.assigned(self.symbol(root))
        self.out.line(f"{target} = {call}", expr.where)

    def _destination(self, out: Expr, expr: Call) -> tuple[str, str]:
        """Where ``std::copy`` writes: a container or array, and the index it starts at."""
        if isinstance(out, Binary) and out.op == "+":
            target, at = self._destination(out.left, expr)
            offset = self.value(out.right)
            return target, offset if at == "0" else f"{at} + {offset}"
        if self._container_end(out) is None and self.typeof(out) is None:
            # A library's ``data()`` and the like: an array, written from its start.
            return self.value(out), "0"
        return self._iterator(out, expr, "begin")

    _WRITERS: ClassVar[dict[str, Callable[[StmtEmitter, Call], None]]] = {
        "transform": _transform,
        "copy": _copy,
        "getline": _getline,
        "sprintf": _sprintf,
        "strftime": _strftime,
        "snprintf": _snprintf,
        "strcpy": _strcpy,
        "strncpy": _strcpy,
        "advance": _advanced,
        "memset": _memset,
        "memcpy": _memcpy,
        "memmove": _memcpy,
        "strcat": _strcat,
        "strncat": _strcat,
        "swap": _swap,
    }

    def _member_statement(self, func: Member, expr: Call) -> bool:
        owner = self.typeof(func.obj)
        if owner is None:
            return False
        if owner.is_smart and func.name == "swap" and len(expr.args) == 1:
            self._smart_swap(func.obj, expr.args[0], expr)
            return True
        target = self.value(func.obj)
        erased = self._string_erase_removal(owner, target, func, expr)
        if erased is not None:
            if isinstance(func.obj, Name):
                self.assigned(self.symbol(func.obj))
            self.out.line(erased, expr.where)
            return True
        args = [self.value(arg) for arg in expr.args]
        dialect = active().member_statement
        line = dialect(self, owner, target, func.name, args) if dialect is not None else None
        if line is None:
            def refuse(why: str) -> Refusal:
                return self.refuse(why, expr)

            line = _changing_statement(owner, target, func.name, args, refuse,
                                       expr.args, self.typeof)
        if line is None:
            return False
        if isinstance(func.obj, Name):
            self.assigned(self.symbol(func.obj))
        self.out.line(line, expr.where)
        return True

    def _string_erase_removal(
        self, owner: CType, target: str, func: Member, expr: Call
    ) -> str | None:
        """``s.erase(remove_if(s.begin(), s.end(), test), s.end())``: the idiom as the text it
        leaves.

        A ``std::string`` here holds Python's ``str``, which no compaction reaches in place:
        the erase can only be written where the compaction is, as the characters the test
        holds of taken out. C++'s own std::string idiom is this and nothing else - the
        erasure runs from the range's new end to the old, which leaves the kept text.
        """
        if not owner.is_string or owner.dims or func.name != "erase" or len(expr.args) != 2:
            return None
        removal = expr.args[0]
        if not (isinstance(removal, Call) and isinstance(removal.func, Name)):
            return None
        if removal.func.last not in ("remove_if", "remove") or len(removal.args) != 3:
            return None
        if not all(_same_string(each, target, self) for each in (*removal.args[:2], expr.args[1])):
            return None
        if not isinstance(removal.args[0], Call) or not isinstance(expr.args[1], Call):
            return None
        if removal.args[0].func.name != "begin" or expr.args[1].func.name != "end":
            return None  # the whole of the string is what the text form can leave
        tested = self.value(removal.args[2])
        if removal.func.last == "remove":
            tested = f"lambda character: character == ({tested})"
        return f"{target} = removed_text({target}, {tested})"

    def _smart_swap(self, left: Expr, right: Expr, expr: Call) -> None:
        """``p.swap(q)``: the object each holder holds goes to the other.

        Two places Python can assign to swap as its own tuple swap does - ``p, q = q, p``,
        a member's too - and anything else, a call's result or an element, is read into a
        temporary and written back one place at a time. Either way the holders are the
        program's, since the runtime keeps a smart pointer as what it holds.
        """
        here, there = self.value(left), self.value(right)
        if _storable(here) and _storable(there):
            self.out.line(f"{here}, {there} = {there}, {here}", expr.where)
        else:
            held = self.fresh("swap")
            self.out.line(f"{held} = {here}", expr.where)
            self.out.line(self.store_expression(left, there), expr.where)
            self.out.line(self.store_expression(right, held), expr.where)
        for one in (left, right):
            if isinstance(one, Name):
                self.assigned(self.symbol(one))

    _STATEMENTS: ClassVar[dict[type, Callable[[StmtEmitter, Any], None]]] = {
        Block: _block_statement,
        ExprStmt: _expression,
        DeclStmt: _declarations,
        Empty: _nothing,
        Typedef: _nothing,
        ClassDecl: _class_statement,
        EnumDecl: _enum_statement,
        If: _if,
        While: _while,
        DoWhile: _do,
        For: _for,
        RangeFor: _range_for,
        Switch: _switch,
        Case: _case,
        Break: _break,
        Continue: _continue,
        Return: _return,
        Try: _try,
        Label: _label,
        Goto: _goto,
    }


#: How a library's global reads inside a method of a class derived from one of the library's
#: classes - ``inherited(self, 'gDirectory', ROOT)``: the object's member of that name, else
#: the host's, the second answer being the one an assignment to a global has to store in.
_INHERITED_READ = re.compile(r"inherited\(self, '([^']+)', (.+)\)$")


def _texts(ctype: CType) -> bool:
    """Is ``ctype`` a string a character is appended to: a ``std::string``, a character array,
    or one of the dialect's string classes?"""
    held = not ctype.pointer or bool(ctype.dims)  # a pointer's ``+=`` moves it instead
    return held and (ctype.is_string or ctype.name in active().string_classes)


def _is_default(labels: list[Case]) -> bool:
    return any(case.value is None for case in labels)


def _storable(text: str) -> bool:
    """Is ``text`` a place Python stores in: a name, or one reached by dots - not a call,
    whose result cannot be assigned to."""
    return bool(text) and all(
        part.isidentifier() and not keyword.iskeyword(part) for part in text.split(".")
    )


#: How a changed member refuses the shapes the kit does not write: the reason, and the refusal.
Refuser = Callable[[str], Refusal]


def _same_string(expr: Expr, target: str, emitter: Any) -> bool:
    """Is ``expr`` a position of the string ``target`` names - ``s.begin()``, ``s.end()``?"""
    return (
        isinstance(expr, Call)
        and isinstance(expr.func, Member)
        and emitter.value(expr.func.obj) == target
    )


def _given_away_name(expr: Expr) -> Name | None:
    """The local ``expr`` names, where ``expr`` is a ``std::move`` of one - else nothing."""
    if not (isinstance(expr, Call) and isinstance(expr.func, Name) and len(expr.args) == 1):
        return None
    parts = expr.func.parts
    if parts[-1:] != ["move"] or (len(parts) > 1 and parts[0] != "std"):
        return None
    held = expr.args[0]
    return held if isinstance(held, Name) else None


def moved_from(expr: Expr) -> list[Name]:
    """The locals ``expr`` hands away with ``std::move``, in the order they are written."""
    return [held for node in walk(expr) if (held := _given_away_name(node)) is not None]



def _changing_statement(
    owner: CType, target: str, name: str, args: list[str], refuse: Refuser,
    exprs: list[Expr] | None = None, typed: Any = None,
) -> str | None:
    """A member call that changes a smart pointer or a string, as an assignment.  The
    raw ``exprs`` ride along for the overloads the emitted strings cannot tell apart."""
    if owner.is_smart and name == "reset":
        # ``p.reset()`` ends what ``p`` held there and then, not as its scope ends: what the
        # memory is reused for, or the file the object wrote reopened for, depends on it.
        new = f", {args[0]}" if args else ""
        return f"{target} = reset_pointer({target}{new})"
    if owner.is_smart and name == "release":
        return f"{target} = None"
    if owner.is_string and not owner.dims:
        return _string_statement(target, name, args, refuse, exprs, typed)
    if owner.pointer == 1 and owner.name in STRINGS and not owner.dims:
        # ``p->clear()`` of a ``std::string *``: the kit keeps the string in the cell ``p``
        # is, so changing it is writing the cell - ``p.value = ''`` - as ``p->size()`` reads it.
        return _string_statement(f"{target}.value", name, args, refuse, exprs, typed)
    return None


def _string_statement(
    target: str, name: str, args: list[str], refuse: Refuser,
    exprs: list[Expr] | None = None, typed: Any = None,
) -> str | None:
    """A ``std::string`` member that changes the string, as the assignment it is in Python."""
    writer = _STRING_STATEMENTS.get(name)
    return None if writer is None else writer(target, args, exprs, refuse, typed)


def _appended(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.append(t)``, ``s.push_back(c)`` and ``s += t``: the text kept and ``t`` after
    it - and ``s.append(n, c)`` the character ``c`` ``n`` times, as C++'s other overload."""
    if len(args) == 2:
        return f"{target} += chr({args[1]}) * {args[0]}"
    return f"{target} += cstr({args[0]})"


def _cleared(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.clear()``: no characters left."""
    return f"{target} = ''"


def _removed_prefix(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``sv.remove_prefix(n)``: the view moved on by ``n``, which the string it views
    is untouched by - the view alone, as C++'s is."""
    return f"{target} = {target}[{args[0]}:]"


def _removed_suffix(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``sv.remove_suffix(n)``: the view shortened by ``n``, its string untouched."""
    return f"{target} = {target}[:len({target}) - {args[0]}]"


def _popped(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.pop_back()``: the last character dropped."""
    return f"{target} = {target}[:-1]"


def _assigned(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.assign(t)``, or ``s.assign(n, c)``: the whole string made that text."""
    if len(args) == 2:
        return f"{target} = cstr({args[1]}) * {args[0]}"
    if len(args) != 1:
        raise refuse(f"std::string::assign() with {len(args)} arguments")
    return f"{target} = cstr({args[0]})"


def _resized(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.resize(n[, c])``: the text cut short or filled out to ``n`` characters."""
    return f"{target} = resize({', '.join([target, *args])})"


def _erased(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.erase()``, ``s.erase(at)``, ``s.erase(at, count)`` - and ``s.erase(it)``, the
    one character at the iterator - as the text left."""
    if not args:
        return _cleared(target, args, exprs, refuse, typed)
    at, rest = _twice(args[0])
    if len(args) == 1:
        if _is_iterator(exprs[0] if exprs else None, typed):
            return f"{target} = {target}[:{at}] + {target}[{at}+1:]"
        return f"{target} = {target}[:{at}]"
    if len(args) == 2:
        return f"{target} = {target}[:{at}] + {target}[{rest}+{args[1]}:]"
    raise refuse("std::string::erase() over a range of iterators")


def _is_character(expr: Expr | None) -> bool:
    """Is this the expression of a ``char`` - a character literal, or a name declared
    one?  A string literal is not, and neither is a number."""
    if isinstance(expr, Literal):
        return expr.ctype == "char"
    if isinstance(expr, Name):
        return "::".join(expr.parts).split(" ")[0].endswith("char")
    return False


def _is_iterator(expr: Expr | None, typed: Any = None) -> bool:
    """Is this the expression of an iterator - a ``begin()``/``end()`` call, one moved
    along from one, or a name declared of a type C++ spells an iterator?  An index the
    same position reaches is not one: ``s.erase(0)`` erases to the end, ``s.erase(it)``
    erases one character."""
    if isinstance(expr, Binary) and expr.op in ("+", "-"):
        return _is_iterator(expr.left, typed) or _is_iterator(expr.right, typed)
    if isinstance(expr, Call):
        return isinstance(expr.func, Member) and expr.func.name in ("begin", "end")
    if isinstance(expr, Name) and typed is not None:
        found = typed(expr)
        return found is not None and found.name.split("::")[-1] == "iterator"
    return False


def _inserted(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.insert(at, t)``: the text ``t`` spliced in at ``at`` - and
    ``s.insert(at, n, c)`` the character ``c`` ``n`` times, as C++'s other overload."""
    if len(args) == 3 and _is_character(exprs[2] if exprs else None):
        at, rest = _twice(args[0])
        return f"{target} = {target}[:{at}] + chr({args[2]}) * {args[1]} + {target}[{rest}:]"
    if len(args) != 2:
        raise refuse("std::string::insert() over a range of iterators")
    at, rest = _twice(args[0])
    return f"{target} = {target}[:{at}] + cstr({args[1]}) + {target}[{rest}:]"


def _replaced(target: str, args: list[str], exprs: Any, refuse: Refuser,
          typed: Any = None) -> str:
    """``s.replace(at, count, t)``: ``count`` characters from ``at`` given up for ``t``."""
    if len(args) != 3:
        raise refuse("std::string::replace() over a range of iterators")
    at, rest = _twice(args[0])
    return f"{target} = {target}[:{at}] + cstr({args[2]}) + {target}[{rest}+{args[1]}:]"


#: The ``std::string`` members that change the string, each as the assignment it is.
_STRING_STATEMENTS: dict[str, Callable[..., str | None]] = {
    "append": _appended,
    "operator+=": _appended,
    "push_back": _appended,
    "clear": _cleared,
    "remove_prefix": _removed_prefix,
    "remove_suffix": _removed_suffix,
    "pop_back": _popped,
    "assign": _assigned,
    "resize": _resized,
    "erase": _erased,
    "insert": _inserted,
    "replace": _replaced,
}


def _twice(text: str) -> tuple[str, str]:
    """An expression written into two places: worked out once, through a name of its own."""
    if text.isidentifier() or text.isdigit():
        return text, text
    return f"(_at := {text})", "_at"


def _items(step: Expr | None) -> list[Expr]:
    if step is None:
        return []
    if isinstance(step, Comma):
        return list(step.items)
    return [step]


def _counter(node: For) -> tuple[VarDecl, str, Expr, int] | None:
    """The loop variable, comparison, bound and step of a counted ``for``, if it is one."""
    init = node.init
    if not isinstance(init, DeclStmt) or len(init.decls) != 1:
        return None
    return _counted_by(node, init.decls[0])


def _counted_by(node: For, decl: VarDecl) -> tuple[VarDecl, str, Expr, int] | None:
    """What :func:`_counter` says of a ``for`` whose counter ``decl`` declares."""
    if node.cond is None:
        return None
    bound = bound_of(node.cond, decl.name)
    step = is_literal_step(node.step, decl.name) if node.step is not None else None
    if bound is None or step is None or decl.style not in ("=", None):
        return None
    return decl, bound[0], bound[1], step

