"""Opt-in C++20 interoperability for trusted code. Importing this module loads no compiler."""

from .bridge import CompilationError, NativeError
from .callbacks import StringRef
from .dictionary import Declaration, Dictionary
from .session import Object, Pointer, Session, Symbol, pointer

__all__ = [
    "CompilationError",
    "Declaration",
    "Dictionary",
    "NativeError",
    "Object",
    "Pointer",
    "Session",
    "StringRef",
    "Symbol",
    "pointer",
]
