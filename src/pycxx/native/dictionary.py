"""Portable declarations for trusted headers, indexed without loading their libraries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

#: An incompatible change to the on-disk declarations needs a new format.
FORMAT = "pycxx.dictionary/1"


@dataclass(frozen=True)
class Declaration:
    """An overload has its own record, even when several share a qualified name."""

    name: str
    kind: str
    spelling: str
    access: str
    line: int
    size: int | None = None
    offset_bits: int | None = None
    virtual: bool = False
    static: bool = False
    result: str = ""
    parameters: tuple[str, ...] = ()
    constant: bool = False
    pure: bool = False
    alignment: int | None = None
    final: bool = False


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Dictionary:
    """Keep library paths relative to the dictionary so a distribution can move together."""

    header: Path
    library: Path | None
    declarations: tuple[Declaration, ...]
    digest: str
    flags: tuple[str, ...] = ()
    compiled: Path | None = None
    module: str | None = None

    @classmethod
    def generate(
        cls,
        header: str | Path,
        library: str | Path | None = None,
        *,
        flags: tuple[str, ...] = (),
        compiler: str = "clang++",
    ) -> Dictionary:
        """Inspect the header without executing initialisers from a shared library."""
        from .index import declarations

        source = Path(header).resolve(strict=True)
        binary = Path(library).resolve(strict=True) if library is not None else None
        digest = _digest(source)
        entries = declarations(source, compiler, flags)
        return cls(source, binary, entries, digest, tuple(flags))

    @classmethod
    def from_module(
        cls,
        path: str | Path,
        library: str | Path | None = None,
        *,
        flags: tuple[str, ...] = (),
        compiler: str = "clang++",
    ) -> Dictionary:
        """Index a trusted binary Clang header module without reparsing its headers."""
        from .index import module_declarations

        source = Path(path).resolve(strict=True)
        binary = Path(library).resolve(strict=True) if library is not None else None
        digest = _digest(source)
        name, entries = module_declarations(source, compiler)
        return cls(source, binary, entries, digest, tuple(flags), module=name)

    def describe(self, name: str) -> tuple[Declaration, ...]:
        """Look up the complete overload set or the declarations in a class."""
        return tuple(
            d for d in self.declarations if d.name == name or d.name.startswith(name + "::")
        )

    def verify(self) -> None:
        if _digest(self.header) != self.digest:
            raise ValueError(f"The header {self.header} has changed. Regenerate its dictionary.")

    def _document(self, path: str | Path) -> str:
        import os

        target = Path(path).resolve()
        document: dict[str, Any] = {
            "format": FORMAT,
            "header": os.path.relpath(self.header, target.parent),
            "library": os.path.relpath(self.library, target.parent) if self.library else None,
            "digest": self.digest,
            "flags": self.flags,
            "module": self.module,
            "declarations": [asdict(d) for d in self.declarations],
        }
        return json.dumps(document, indent=2) + "\n"

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self._document(path), encoding="utf-8")

    @classmethod
    def from_library(cls, path: str | Path) -> Dictionary:
        """Load a trusted binary exporting the versioned PyCXX metadata entry point."""
        import ctypes as ct

        source = Path(path).resolve(strict=True)
        binary = ct.CDLL(str(source))
        try:
            metadata = binary.pycxx_dictionary_v1
        except AttributeError as exc:
            raise ValueError(f"{source} has no PyCXX dictionary entry point.") from exc
        metadata.argtypes, metadata.restype = (), ct.c_char_p
        return cls._read(source, json.loads(metadata()), source)

    @classmethod
    def read(cls, path: str | Path) -> Dictionary:
        """Reading metadata alone does not run a compiler or any code from the header."""
        source = Path(path).resolve()
        return cls._read(source, json.loads(source.read_text(encoding="utf-8")), None)

    @classmethod
    def _read(cls, source: Path, doc: dict[str, Any], compiled: Path | None) -> Dictionary:
        if doc.get("format") != FORMAT:
            raise ValueError(f"Unknown C++ dictionary format in {source}.")
        library = doc["library"]
        for entry in doc["declarations"]:
            entry["parameters"] = tuple(entry.get("parameters", ()))
        return cls(
            (source.parent / doc["header"]).resolve(),
            (source.parent / library).resolve() if library else None,
            tuple(Declaration(**d) for d in doc["declarations"]),
            doc["digest"],
            tuple(doc["flags"]),
            compiled,
            doc.get("module"),
        )
