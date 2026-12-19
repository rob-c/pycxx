"""Translations kept on disk, so a program run again is not translated again.

A translation is filed under the hash of everything it depends on: the
program's text and path, the text of every local header it read, the
translator's own source, the names its runtime has, and the dialect it was
translated in with the source of the code that defines it - so a changed program, a changed header
or a new version of the translator each translate afresh, and nothing stale
is ever run. The directory is ``$XRDROOT_CINT_CACHE``, or
``~/.cache/xrdroot/cint``. A cache that cannot be written is simply not used.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache as lru_cache
from pathlib import Path as Path

from .dialect import Dialect as Dialect
from .dialect import active as active
from .platform import active as on_platform
from .translation import Translation as Translation

__all__ = ["directory", "key", "load", "save"]

#: The environment variable naming the cache directory.
ENVIRONMENT = "XRDROOT_CINT_CACHE"


def directory() -> Path:
    """Where translations are kept."""
    chosen = os.environ.get(ENVIRONMENT)
    if chosen:
        return Path(chosen)
    return Path.home() / ".cache" / "xrdroot" / "cint"


@lru_cache(maxsize=8)
def _translator_digest(sources: tuple[Path, ...] = ()) -> str:
    """A hash of the translator's own code, and of the code defining a dialect: a new
    translator never runs an old translation."""
    digest = hashlib.sha256()
    for here in (Path(__file__).parent, *sources):
        for path in sorted(here.glob("*.py")):
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _hash(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8", "surrogatepass"))
        digest.update(b"\0")
    return digest.hexdigest()


def key(source: str, file: str, dialect: Dialect | None = None) -> str:
    """The name a translation of ``source`` from ``file`` in ``dialect`` is filed under.

    The platform the engine answered for is part of the name: a translation
    holds numbers folded from the platform's widths - ``sizeof``, the numeric
    limits, a container's storage - so one kept under a 64-bit platform is
    never loaded for a 32-bit one, however alike the program.
    """
    chosen = dialect or active()
    names = " ".join(sorted(chosen.runtime_names))  # which names are the runtime's own
    return _hash(_translator_digest(chosen.sources), chosen.name, names,
                  on_platform().name, _placed(file), source)


def _placed(file: str) -> str:
    """``file`` as ``__FILE__`` spells it in the translation: a relative path to a file there
    is names a different file in each directory, and its translation holds that place."""
    return str(Path(file).absolute()) if Path(file).is_file() else file


def _included_hash(paths: list[str]) -> str:
    texts = []
    for path in paths:
        try:
            texts.append(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            texts.append("")
    return _hash(*paths, *texts)


def load(source: str, file: str, dialect: Dialect | None = None) -> Translation | None:
    """The translation kept for ``source``, if there is one and its headers are unchanged."""
    where = directory() / f"{key(source, file, dialect)}.json"
    try:
        kept = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if kept.get("included_hash") != _included_hash(kept.get("included", [])):
        return None
    source_map = {int(line): (place[0], place[1]) for line, place in kept["source_map"].items()}
    return Translation(
        kept["python"],
        file,
        source_map,
        kept["entry"],
        kept["included"],
        kept["unnamed"],
        kept["returns"],
        kept.get("notes"),
        kept["functions"],
    )


def save(
    source: str, file: str, translation: Translation, dialect: Dialect | None = None
) -> None:
    """Keep ``translation`` for the next time ``source`` is run; quietly not, if it cannot be."""
    kept = {
        "python": translation.python,
        "source_map": {str(line): list(place) for line, place in translation.source_map.items()},
        "entry": translation.entry,
        "included": translation.included,
        "unnamed": translation.unnamed,
        "returns": translation.returns,
        "notes": translation.notes,
        "functions": translation.functions,
        "included_hash": _included_hash(translation.included),
    }
    where = directory()
    try:
        where.mkdir(parents=True, exist_ok=True)
        filed = key(source, file, dialect)
        temporary = where / f".{filed}.{os.getpid()}.tmp"
        temporary.write_text(json.dumps(kept), encoding="utf-8")
        temporary.replace(where / f"{filed}.json")
    except OSError:
        return
