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

    def describe(self, name: str) -> tuple[Declaration, ...]:
        """Look up the complete overload set or the declarations in a class."""
        return tuple(
            d for d in self.declarations if d.name == name or d.name.startswith(name + "::")
        )

    def verify(self) -> None:
        if _digest(self.header) != self.digest:
            raise ValueError(f"The header {self.header} has changed. Regenerate its dictionary.")

    def write(self, path: str | Path) -> None:
        import os

        target = Path(path).resolve()
        document: dict[str, Any] = {
            "format": FORMAT,
            "header": os.path.relpath(self.header, target.parent),
            "library": os.path.relpath(self.library, target.parent) if self.library else None,
            "digest": self.digest,
            "flags": self.flags,
            "declarations": [asdict(d) for d in self.declarations],
        }
        target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: str | Path) -> Dictionary:
        """Reading metadata alone does not run a compiler or any code from the header."""
        source = Path(path).resolve()
        doc = json.loads(source.read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT:
            raise ValueError(f"Unknown C++ dictionary format in {source}.")
        library = doc["library"]
        return cls(
            (source.parent / doc["header"]).resolve(),
            (source.parent / library).resolve() if library else None,
            tuple(Declaration(**d) for d in doc["declarations"]),
            doc["digest"],
            tuple(doc["flags"]),
        )
