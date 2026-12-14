"""Use Clang's semantic declarations, including access, layout and template parameters."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from .dictionary import Declaration

#: Only declarations with a meaningful public spelling need a dictionary entry.
_KINDS = frozenset(
    """
    NAMESPACE STRUCT_DECL CLASS_DECL UNION_DECL CLASS_TEMPLATE CLASS_TEMPLATE_PARTIAL_SPECIALIZATION
    FUNCTION_DECL FUNCTION_TEMPLATE CONSTRUCTOR DESTRUCTOR CXX_METHOD CXX_BASE_SPECIFIER
    FIELD_DECL VAR_DECL ENUM_DECL ENUM_CONSTANT_DECL TYPEDEF_DECL TYPE_ALIAS_DECL
    TEMPLATE_TYPE_PARAMETER TEMPLATE_NON_TYPE_PARAMETER TEMPLATE_TEMPLATE_PARAMETER
""".split()
)


@lru_cache(maxsize=8)
def _system_paths(compiler: str) -> tuple[str, ...]:
    """The compiler knows which C++ headers and SDK belong to this installation."""
    result = subprocess.run(
        [compiler, "-x", "c++", "-E", "-v", "-"],
        check=True,
        input="",
        text=True,
        capture_output=True,
    )
    paths = result.stderr.partition("#include <...> search starts here:")[2]
    lines = paths.partition("End of search list.")[0].strip().splitlines()
    return tuple(s for p in lines if "(framework" not in p for s in ("-isystem", p.strip()))


def _index(compiler: str) -> Any:
    try:
        from importlib import import_module

        cindex = import_module("clang.cindex")
    except ImportError as exc:
        raise ImportError("To generate C++ dictionaries, install 'pycxx[native]'.") from exc
    if sys.platform == "darwin" and not cindex.Config.loaded and not cindex.Config.library_file:
        # Apple's libc++ headers can use builtins newer than the bundled frontend.
        found = subprocess.check_output([compiler, "-print-file-name=libclang.dylib"], text=True)
        if Path(found.strip()).is_file():
            cindex.Config.set_library_file(found.strip())
    return cindex.Index.create()


def _entry(cursor: Any, name: str, kind: str) -> Declaration:
    method = kind == "CXX_METHOD"
    size = cursor.type.get_size() if kind in ("STRUCT_DECL", "CLASS_DECL", "UNION_DECL") else -1
    alignment = cursor.type.get_align() if size >= 0 else -1
    signature = method or kind in ("FUNCTION_DECL", "CONSTRUCTOR", "FUNCTION_TEMPLATE")
    offset = cursor.get_field_offsetof() if kind == "FIELD_DECL" else -1
    spelling = cursor.type.spelling or cursor.displayname
    if kind == "CXX_BASE_SPECIFIER":
        spelling = cursor.type.get_canonical().spelling
    return Declaration(
        name,
        kind.lower(),
        spelling,
        cursor.access_specifier.name.lower(),
        cursor.location.line,
        size if size >= 0 else None,
        offset if offset >= 0 else None,
        method and cursor.is_virtual_method(),
        method and cursor.is_static_method(),
        cursor.result_type.get_canonical().spelling if signature else "",
        tuple(a.type.get_canonical().spelling for a in cursor.get_arguments()) if signature else (),
        method and cursor.is_const_method(),
        method and cursor.is_pure_virtual_method(),
        alignment if alignment >= 0 else None,
        (method or size >= 0)
        and any(child.kind.name == "CXX_FINAL_ATTR" for child in cursor.get_children()),
    )


def _walk(parent: Any, prefix: str, header: Path | None) -> Iterator[Declaration]:
    for node in parent.get_children():
        if node.location.file is None:
            continue
        if header is None and node.location.is_in_system_header:
            continue
        if header is not None and node.location.file.name != str(header):
            continue
        if node.kind.name in ("LINKAGE_SPEC", "UNEXPOSED_DECL"):
            yield from _walk(node, prefix, header)
        elif node.kind.name in _KINDS and node.spelling:
            name = prefix + node.spelling
            yield _entry(node, name, node.kind.name)
            yield from _walk(node, name + "::", header)


def declarations(header: Path, compiler: str, flags: tuple[str, ...]) -> tuple[Declaration, ...]:
    """Use the same language mode and user includes as the generated call sites."""
    args = ["-x", "c++", "-std=c++20", *flags, *_system_paths(compiler)]
    unit = _index(compiler).parse(str(header), args=args)
    errors = [str(d) for d in unit.diagnostics if d.severity >= d.Error]
    if errors:
        raise SyntaxError("\n".join(errors))
    return tuple(dict.fromkeys(_walk(unit.cursor, "", header)))


def module_declarations(path: Path, compiler: str) -> tuple[str, tuple[Declaration, ...]]:
    """Use the matching compiler to identify a module and libclang to read its saved AST."""
    import re

    from .bridge import CompilationError

    info = subprocess.run(
        [compiler, "-module-file-info", str(path)], text=True, capture_output=True
    )
    if info.returncode:
        raise CompilationError(
            f"Use a Clang build compatible with {path} or regenerate the module. {info.stderr}"
        )
    match = re.search(r"^\s*Module name:\s*([A-Za-z_]\w*(?:\.\w+)*)\s*$", info.stdout, re.M)
    if match is None:
        raise CompilationError(f"{path} is not a named Clang header module.")
    index = _index(compiler)
    from importlib import import_module

    load_error = import_module("clang.cindex").TranslationUnitLoadError

    try:
        unit = index.read(str(path))
    except load_error as error:
        raise CompilationError(
            f"Cannot read {path}. Use libclang from the compiler that produced the module."
        ) from error
    errors = [str(d) for d in unit.diagnostics if d.severity >= d.Error]
    if errors:
        raise CompilationError("\n".join(errors))
    return match[1], tuple(dict.fromkeys(_walk(unit.cursor, "", None)))
