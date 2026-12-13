"""Which sines of a block are taken together with the cosine of the same angle.

LLVM joins ``sin(x)`` and ``cos(x)`` into one call where both are worked out in one basic
block - the statements between one branch and the next, whatever else is called between them -
of one value. On Apple's systems that call's sine is not always ``sin``'s
(:mod:`pycxx.std.sincos`), so which sines are joined shows in the last digit, and this finds
them in a block's statements as they are written.

It answers for what can be told from the source: an angle written in variables, numbers and
arithmetic, the same way both times, with nothing between them that could have changed one of
the variables. An array's element or an object's member is left alone, as a store between the
two usually stops the compiler from knowing it is the same.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from typing import Any

from .nodes import (
    Assign,
    Binary,
    Block,
    Call,
    DeclStmt,
    Expr,
    ExprStmt,
    For,
    If,
    Lambda,
    Literal,
    Name,
    Node,
    Return,
    Switch,
    Ternary,
    Unary,
    VarDecl,
)
from .program import children

__all__ = ["paired_sines"]

#: C's functions by the names a program calls them. A library's own inline functions that only
#: call these are not among them: cling compiles such a call as one, and joins nothing.
SINES, COSINES = frozenset({"sin", "std::sin"}), frozenset({"cos", "std::cos"})

#: The operators whose right operand is evaluated only for some values of the left one's.
_BRANCHING = frozenset({"&&", "||"})


def paired_sines(body: list[Any]) -> set[Call]:
    """The calls of a sine in the statements ``body`` that share a basic block, and the angle,
    with a call of a cosine."""
    found: set[Call] = set()
    for run in _runs(body):
        found |= _joined([node for part in run for node in _evaluated(part)])
    return found


def _runs(body: list[Any]) -> Iterator[list[Node]]:
    """``body``'s statements divided where the flow of control may divide, each run with what
    is evaluated before the branch that ends it. What is inside a branch is a block's own."""
    run: list[Node] = []
    for statement in body:
        if isinstance(statement, (DeclStmt, VarDecl, ExprStmt, Return)):
            run.append(statement)
            continue
        yield [*run, *_before(statement)]
        run = []
    yield run


def _before(statement: Any) -> list[Node]:
    """What a branching statement evaluates once, in the block before it."""
    if isinstance(statement, If):
        return [part for part in (statement.init, statement.cond) if part is not None]
    if isinstance(statement, Switch):
        return [statement.cond]
    if isinstance(statement, For) and statement.init is not None:
        return [statement.init]
    return []


def _evaluated(node: Node) -> Iterator[Node]:
    """``node`` and what is evaluated with it, operands first - but for what only one of two
    ways through it evaluates, and a lambda's body."""
    if isinstance(node, (Lambda, Block)):
        return
    inside = list(children(node))
    if isinstance(node, Ternary):
        inside = [node.cond]
    elif isinstance(node, Binary) and node.op in _BRANCHING:
        inside = [node.left]
    for child in inside:
        yield from _evaluated(child)
    yield node


def _joined(nodes: list[Node]) -> set[Call]:
    """The sines among ``nodes``, in the order they are evaluated, with a cosine to join."""
    others = [(at, angle) for at, _, angle in _calls(nodes, COSINES)]
    found: set[Call] = set()
    for at, call, angle in _calls(nodes, SINES) if others else ():
        names = {part[1] for part in angle if part[0] == "name"}
        for other, same in others:
            between = nodes[min(at, other) + 1 : max(at, other)]
            if same == angle and not any(names & _changed(node) for node in between):
                found.add(call)
    return found


def _calls(nodes: list[Node], functions: Collection[str]) -> Iterator[tuple[int, Call, Any]]:
    """Where in ``nodes`` one of ``functions`` is called, the call, and its angle's spelling."""
    for at, node in enumerate(nodes):
        if not isinstance(node, Call) or not isinstance(node.func, Name) or len(node.args) != 1:
            continue
        angle = _spelled(node.args[0]) if node.func.text in functions else None
        if angle is not None:
            yield at, node, angle


def _spelled(node: Expr) -> tuple[Any, ...] | None:
    """An angle as its parts in order, the same for two written the same - or ``None`` where
    it has something in it besides variables, numbers and arithmetic."""
    if isinstance(node, Name):
        return (("name", node.text),)
    if isinstance(node, Literal):
        return (("number", node.value, node.ctype),)
    if isinstance(node, Unary) and node.op in ("-", "+"):
        operands = [node.operand]
    elif isinstance(node, Binary) and node.op in ("+", "-", "*", "/"):
        operands = [node.left, node.right]
    else:
        return None
    inside = [_spelled(operand) for operand in operands]
    if None in inside:
        return None
    return (("op", node.op, len(operands)), *(part for found in inside for part in found or ()))


def _changed(node: Node) -> set[str]:
    """The variables ``node`` may give another value: one assigned, stepped or declared, and
    one handed as it is to a function, which may take it by reference."""
    if isinstance(node, VarDecl):
        return {node.name}
    if isinstance(node, Assign):
        touched = [node.target]
    elif isinstance(node, Unary) and node.op in ("++", "--", "&"):
        touched = [node.operand]
    elif isinstance(node, Call) and not _by_value(node):
        touched = node.args
    else:
        return set()
    return {part.text for part in touched if isinstance(part, Name)}


def _by_value(call: Call) -> bool:
    """Is ``call`` one of C's functions of numbers, which change nothing they are given?"""
    return isinstance(call.func, Name) and call.func.last.lower() in _MATHS


#: The functions of numbers met beside a sine and a cosine, by their last name in lower case.
_MATHS = frozenset({
    "sin", "cos", "tan", "sinh", "cosh", "tanh", "atan", "sqrt", "exp", "log", "pow", "abs",
    "fabs", "power",
})  # fmt: skip
