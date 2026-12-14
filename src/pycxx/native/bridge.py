"""Compile typed call sites. C++ itself chooses overloads, adjusts bases and instantiates packs."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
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
        result->type = pycxx_bridge::exception_name();
    } catch (...) {
        result->kind = 'e';
        result->type = pycxx_bridge::exception_name();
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


class NativeError(RuntimeError):
    """An exception caught at a native boundary keeps its dynamic C++ type and message."""

    cpp_type = ""

    def what(self) -> str:
        return str(self)


class CompilationError(TypeError):
    """The compiler's diagnostic includes viable overloads and failed template constraints."""


def wrapper(expression: str, construct: bool, setup: str = "") -> str:
    if construct:
        body = f"pycxx_bridge::owned(*result, new {expression});"
    else:
        body = (
            "pycxx_bridge::invoke(*result, [&]() -> decltype(auto) { return ("
            + expression
            + "); });"
        )
    if setup:
        return "#include <thread>\n" + boundary(setup + body)
    return boundary(body)


def boundary(body: str) -> str:
    return _SOURCE.replace("BODY", body)


def _symbol(code: str) -> str:
    # The optional type occupies an existing Reply slot. Keep v1 call-site names.
    stable = code.replace("\n        result->type = pycxx_bridge::exception_name();", "")
    return "pycxx_call_" + hashlib.sha256(stable.encode()).hexdigest()


def build_library(
    compiler: str, directory: Path, dictionary: Dictionary, codes: list[str], output: Path
) -> None:
    """Publish a single metadata accessor and the exact call sites this session exercised."""
    document = json.dumps(dictionary._document(output))
    entry = 'extern "C" __attribute__((visibility("default"))) '
    entry += "const char *pycxx_dictionary_v1() noexcept { return " + document + "; }"
    wrappers = [
        code.replace("void pycxx_call(", "void " + _symbol(code) + "(", 1) for code in codes
    ]
    _compile(
        compiler, directory / "dictionary.cpp", output, dictionary, "\n".join([entry, *wrappers])
    )


def _bind(function: Any) -> Any:
    function.restype = None
    function.argtypes = (ct.POINTER(Reply), ct.POINTER(ct.c_void_p))
    return function


def compile_call(
    compiler: str,
    directory: Path,
    number: int,
    dictionary: Dictionary,
    code: str,
) -> Any:
    """Include the header directly, letting the linker use its C++ ABI and symbol names."""
    if dictionary.compiled:
        function = getattr(ct.CDLL(str(dictionary.compiled)), _symbol(code), None)
        if function is not None:
            return _bind(function)
    source = directory / f"call{number}.cpp"
    output = source.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
    _compile(compiler, source, output, dictionary, code)
    return _bind(ct.CDLL(str(output)).pycxx_call)


def _compile(compiler: str, source: Path, output: Path, dictionary: Dictionary, code: str) -> None:
    dictionary.verify()
    include = ["-include", str(dictionary.header)]
    if dictionary.module:
        include = [
            "-Xclang",
            "-fmodules",
            "-fno-implicit-modules",
            f"-fmodule-file={dictionary.header}",
        ]
        code = f"#pragma clang module import {dictionary.module}\n" + code
    source.write_text(code, encoding="utf-8")
    command = [
        compiler,
        "-std=c++20",
        "-shared",
        "-fPIC",
        *dictionary.flags,
        "-include",
        str(Path(__file__).with_name("bridge.hpp")),
        *include,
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
