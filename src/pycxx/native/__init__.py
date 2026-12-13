"""Opt-in C++20 interoperability for trusted code. Importing this module loads no compiler."""

from .bridge import CompilationError
from .dictionary import Declaration, Dictionary
from .session import Object, Pointer, Session, Symbol, pointer

__all__ = [
    "CompilationError",
    "Declaration",
    "Dictionary",
    "Object",
    "Pointer",
    "Session",
    "Symbol",
    "pointer",
]
