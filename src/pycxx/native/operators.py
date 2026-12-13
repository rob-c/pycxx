"""Let C++ argument-dependent lookup choose member, friend and free operators together."""

from __future__ import annotations

from typing import Any


def _binary(op: str, reverse: bool = False) -> Any:
    def invoke(self: Any, other: Any) -> Any:
        values = (other, self) if reverse else (self, other)
        return self._session._call(self._dictionary, "({0}) " + op + " ({1})", values)

    return invoke


def _unary(op: str) -> Any:
    def invoke(self: Any) -> Any:
        return self._session._call(self._dictionary, op + "({0})", (self,))

    return invoke


def _assign(op: str) -> Any:
    def invoke(self: Any, other: Any) -> Any:
        self._session._call(self._dictionary, "(void)(({0}) " + op + "= ({1}))", (self, other))
        return self

    return invoke


def operators(cls: type) -> type:
    """Install both operand orders because Python only looks up special methods on the type."""
    arithmetic = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "truediv": "/",
        "mod": "%",
        "lshift": "<<",
        "rshift": ">>",
        "and": "&",
        "or": "|",
        "xor": "^",
    }
    for name, op in arithmetic.items():
        setattr(cls, f"__{name}__", _binary(op))
        setattr(cls, f"__r{name}__", _binary(op, True))
        setattr(cls, f"__i{name}__", _assign(op))
    for name, op in (("lt", "<"), ("gt", ">"), ("le", "<="), ("ge", ">=")):
        setattr(cls, f"__{name}__", _binary(op))
    for name, op in (("neg", "-"), ("pos", "+"), ("invert", "~")):
        setattr(cls, f"__{name}__", _unary(op))
    return cls
