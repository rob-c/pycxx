"""Compile typed call sites. C++ itself chooses overloads, adjusts bases and instantiates packs."""

from __future__ import annotations

import ctypes as ct
import subprocess
import sys
from pathlib import Path
from typing import Any

from .dictionary import Dictionary

#: A private shared object is loaded locally, so different sessions may reuse this name.
_SOURCE = """
extern "C" __attribute__((visibility("default")))
void pycxx_call(pycxx_bridge::Reply *result, void **args) noexcept {
    try {
        BODY
    } catch (const std::exception &e) {
        std::snprintf(result->error, sizeof(result->error), "%s", e.what());
        result->kind = 'e';
    } catch (...) {
        result->kind = 'e';
        std::snprintf(result->error, sizeof(result->error), "Unknown C++ exception");
    }
}
"""

#: Keep aligned with Reply in bridge.hpp. A null release denotes borrowed storage.
_RELEASE = ct.CFUNCTYPE(None, ct.c_void_p)


class Reply(ct.Structure):
    _fields_ = [
        ("kind", ct.c_char),
        ("integer", ct.c_longlong),
        ("natural", ct.c_ulonglong),
        ("real", ct.c_double),
        ("address", ct.c_void_p),
        ("type", ct.c_char_p),
        ("release", _RELEASE),
        ("error", ct.c_char * 768),
    ]


class CompilationError(TypeError):
    """The compiler's diagnostic includes viable overloads and failed template constraints."""


def wrapper(expression: str, construct: bool) -> str:
    if construct:
        body = f"pycxx_bridge::owned(*result, new {expression});"
    else:
        body = (
            "pycxx_bridge::invoke(*result, [&]() -> decltype(auto) { return ("
            + expression
            + "); });"
        )
    return _SOURCE.replace("BODY", body)


def compile_call(
    compiler: str,
    directory: Path,
    number: int,
    dictionary: Dictionary,
    code: str,
) -> Any:
    """Include the header directly, letting the linker use its C++ ABI and symbol names."""
    dictionary.verify()
    source = directory / f"call{number}.cpp"
    output = source.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
    source.write_text(code, encoding="utf-8")
    command = [
        compiler,
        "-std=c++20",
        "-shared",
        "-fPIC",
        *dictionary.flags,
        "-include",
        str(Path(__file__).with_name("bridge.hpp")),
        "-include",
        str(dictionary.header),
        str(source),
        "-o",
        str(output),
    ]
    if dictionary.library:
        command.extend(
            [
                str(dictionary.library),
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                str(dictionary.library.parent),
            ]
        )
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise CompilationError(result.stderr)
    function = ct.CDLL(str(output)).pycxx_call
    function.restype = None
    function.argtypes = (ct.POINTER(Reply), ct.POINTER(ct.c_void_p))
    return function
