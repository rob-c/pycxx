"""Names two namespaces of one program both declare, kept apart.

A translation is one flat Python module, so ``A::Session`` and ``B::Session`` - or two ``f`` s,
two ``kOne`` s - would be one name, and the last of them would answer for both. Where a program
declares a name in several namespaces, all but one of them are read as ``name__kept_in__A``: their
declarations, and every use that C++'s scope rules give to them. It is done to the tokens, before
the program is read for good, so that nothing after it has two of anything to choose between; and
what the translation quotes - a class's name in its layout, a message - is the name as written.

The one that keeps its name is the global one, or the one in a namespace of the host's or the
standard's, or else the last. A use this cannot place - found by its argument's namespace, say -
is left as it is, and so means that one. A name that is also some class's member is left alone
everywhere: ``x.name`` does not say whose it is.
"""

from __future__ import annotations

import re
from collections.abc import Iterator as Iterator
from dataclasses import dataclass, field
from itertools import islice, takewhile

from .dialect import active as active
from .nodes import ClassDecl as ClassDecl
from .nodes import DeclStmt as DeclStmt
from .nodes import EnumDecl as EnumDecl
from .nodes import Function as Function
from .nodes import Namespace as Namespace
from .nodes import Stmt as Stmt
from .nodes import Typedef as Typedef
from .nodes import Unit as Unit
from .nodes import VarDecl as VarDecl
from .tokens import Token as Token

__all__ = ["apart", "as_written", "quoted_as_written"]

#: What stands between a name and the namespace it is kept apart by.
MARK = "__kept_in__"
_MARKED = re.compile(rf"(\w+?){MARK}\w+")
_QUOTED = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\"""")

#: What a qualified name stands after where it is used, and not where it is defined.
_READ_AFTER = ("=", "(", ",", "+", "-", "/", "!", "return")

#: A namespace, from the outermost in: ``("A", "B")``, and ``()`` for the global one.
Path = tuple[str, ...]


def as_written(text: str) -> str:
    """``text`` with the names in it as the program wrote them."""
    return _MARKED.sub(r"\1", text) if MARK in text else text


def quoted_as_written(line: str) -> str:
    """A line of Python with the names inside its strings as the program wrote them."""
    return _QUOTED.sub(lambda found: as_written(found[0]), line) if MARK in line else line


@dataclass
class _Declared:
    """What a program's namespaces declare."""

    #: Each namespace's names. An unscoped enum is a namespace too, of no names of its own.
    names: dict[Path, set[str]] = field(default_factory=lambda: {(): set()})
    #: The namespace an unscoped enum's values are in, by the enum's own path.
    enums: dict[Path, Path] = field(default_factory=dict)
    #: Every name that is some class's member.
    members: set[str] = field(default_factory=set)
    #: The namespaces declaring each name, in the order they first do.
    homes: dict[str, list[Path]] = field(default_factory=dict)

    def walk(self, decls: list[Stmt], where: Path) -> None:
        self.names.setdefault(where, set())
        for decl in decls:
            if isinstance(decl, Namespace):
                inner = tuple(decl.name.split("::")) if decl.name else ()
                self.walk(decl.body, (*where, *inner))
                continue
            home = self._home(decl, where)
            for name in self._of(decl, where) if home is not None else ():
                self.names[home].add(name)  # type: ignore[index]
                found = self.homes.setdefault(name, [])
                if home not in found:
                    found.append(home)  # type: ignore[arg-type]

    def _home(self, decl: Stmt, where: Path) -> Path | None:
        """The namespace a declaration is one of: ``A`` for ``double A::f() {...}`` written
        outside it, and none for what defines a class's member so."""
        scope = tuple(decl.scope) if isinstance(decl, Function) else ()
        homes = ((*where[:stop], *scope) for stop in range(len(where), -1, -1))
        return next((home for home in homes if home in self.names), None) if scope else where

    def _of(self, decl: Stmt, where: Path) -> Iterator[str]:
        """The names a declaration gives its namespace. One only declared gives none: where it
        is defined - in the host, in another file - is not here."""
        if isinstance(decl, Function):
            yield from [decl.name] if decl.body is not None and decl.kind == "function" else []
        elif isinstance(decl, ClassDecl):
            yield from (decl.name, *(var.name for var in decl.declarators))
            self.members.update(_members(decl))
        elif isinstance(decl, EnumDecl):
            yield from self._enum(decl, where)
        else:
            yield from _plain(decl)

    def _enum(self, decl: EnumDecl, where: Path) -> Iterator[str]:
        if decl.name:
            yield decl.name
        if not decl.scoped:
            self.enums[(*where, decl.name or "")] = where
            yield from (name for name, _ in decl.items)

    def renamed(self) -> dict[tuple[Path, str], str]:
        """The name each clashing one is read as, by its namespace and its own name."""
        made = {}
        for name, homes in self.homes.items():
            if len(homes) == 1 or name in self.members:
                continue
            kept = next((home for home in homes if _hosts(home)), homes[-1])
            for home in homes:
                if home != kept and not _hosts(home):
                    made[home, name] = f"{name}{MARK}{'__'.join(home)}"
        return made


def _plain(decl: Stmt) -> list[str]:
    """The names a typedef or a line of variables declares; none of anything else's."""
    if isinstance(decl, DeclStmt):
        return [var.name for var in decl.decls if _defined_here(var)]
    return [decl.name] if isinstance(decl, Typedef) else []


def _defined_here(var: VarDecl) -> bool:
    """Is it a variable of its namespace's, defined: not ``extern``, nor a class's static one?"""
    extern = "extern" in var.storage and var.init is None and not var.args
    return "::" not in var.name and not extern


def _hosts(home: Path) -> bool:
    """Is this the global namespace, or one the host or the standard has names in already?"""
    return not home or home[0] in ("std", active().host_namespace)


def _members(decl: ClassDecl) -> Iterator[str]:
    """The names of a class's members, but for its own name on its constructors."""
    for member in decl.members:
        if isinstance(member, Function) and member.kind == "function":
            yield member.name
        elif isinstance(member, DeclStmt):
            yield from (var.name for var in member.decls)
        elif isinstance(member, EnumDecl):
            yield from (member.name or "", *(name for name, _ in member.items))
        elif isinstance(member, (ClassDecl, Typedef)):
            yield member.name


def apart(unit: Unit, tokens: list[Token]) -> list[Token]:
    """The tokens ``unit`` was read from, with its clashing names told apart - or the same
    list, when none clash."""
    declared = _Declared()
    declared.walk(unit.decls, ())
    renamed = declared.renamed()
    return _Reader(declared, renamed, tokens).read() if renamed else tokens


class _Scope:
    """A ``{`` still open: the namespace whose names its text reads, and what it is ``using``."""

    def __init__(self, path: Path, namespace: bool, outer: _Scope | None = None) -> None:
        self.path = path
        #: Is it a namespace's own brace, rather than a body's somewhere inside one?
        self.namespace = namespace
        self.outer = outer
        #: The namespaces, and the single names, that a ``using`` has brought in.
        self.used: list[Path] = []
        self.taken: dict[str, Path] = {}

    def outwards(self) -> Iterator[_Scope]:
        """This scope and those around it, from the inside out."""
        scope: _Scope | None = self
        while scope is not None:
            yield scope
            scope = scope.outer


class _Reader:
    """One walk over a program's tokens, keeping its namespaces as C++'s scope rules do."""

    def __init__(
        self, declared: _Declared, renamed: dict[tuple[Path, str], str], tokens: list[Token]
    ) -> None:
        self.declared, self.renamed, self.tokens = declared, renamed, tokens
        self.clashing = {name for _, name in renamed}
        self.scope = _Scope((), True)
        #: The namespace of the function being defined from outside it: ``void A::f() {``.
        self.defining: Path | None = None
        #: Has the declaration being read come to its first bracket, where its name ends?
        self.headed = False
        self.made: list[Token] = []

    def read(self) -> list[Token]:
        structure = {
            "{": self._open, "}": self._close, "(": self._bracket, ";": self._ended,
            "using": self._using,
        }  # fmt: skip
        for at, token in enumerate(self.tokens):
            if token.kind == "id" and token.text in self.clashing:
                token = self._named(at, token)
            elif token.kind in ("op", "id") and token.text in structure:
                structure[token.text](at)
            self.made.append(token)
        return self.made

    # -- what a scope is ---------------------------------------------------------

    def _open(self, at: int) -> None:
        head = self._namespace_head(at)
        if head is None:
            self.scope = _Scope(self._here(), False, self.scope)
        else:
            self.scope = _Scope((*self.scope.path, *head), True, self.scope)

    def _close(self, at: int) -> None:
        self.scope = self.scope.outer or self.scope
        initialised = at + 1 < len(self.tokens) and self._is(at + 1, "{", ",")
        if self.scope.namespace and not initialised:  # else ``A::S::S() : a{1} {`` goes on
            self._ended(at)

    def _ended(self, at: int) -> None:
        if self.scope.namespace:
            self.defining, self.headed = None, False

    def _bracket(self, at: int) -> None:
        """The first ``(`` of a declaration in a namespace: ``void A::f(`` defines A's."""
        if self.scope.namespace and not self.headed:
            self.headed, self.defining = True, self._defined(at - 1)

    def _here(self) -> Path:
        return self.scope.path if self.defining is None else self.defining

    def _namespace_head(self, at: int) -> Path | None:
        """``A::B`` of ``namespace A::B {``, the ``{`` being at ``at``; ``None`` for another's.
        What ``extern "C" {`` opens is the namespace it stands in, as an unnamed one is."""
        start = at
        while start and (self.tokens[start - 1].kind == "id" or self._is(start - 1, "::")):
            start -= 1
            if self._is(start, "namespace"):
                return tuple(one.text for one in self.tokens[start + 1 : at] if one.kind == "id")
        return () if start and self.tokens[start - 1].kind == "str" else None

    def _defined(self, at: int) -> Path | None:
        """The namespace the function named just before a ``(`` is in, ``A`` for ``void
        A::X::f(`` - and none for what only calls one: ``int n = A::f(``."""
        while at > 0 and self._is(at - 1, "~", "operator"):
            at -= 1
        chain = self._chain(at)
        first = at - 2 * len(chain) - 1
        if first >= 0 and self._is(first, *_READ_AFTER):
            return None
        found = (self._space(tuple(chain[:stop])) for stop in range(len(chain), 0, -1))
        return next(filter(None, found), None)

    def _using(self, at: int) -> None:
        """``using namespace A;`` or ``using A::f;``, for what is left of this scope."""
        directive = self._is(at + 1, "namespace")
        path = self._words(at + 1 + directive)
        if directive:
            found = self._space(path)
            self.scope.used += [] if found is None else [found]
        elif len(path) > 1:
            found = self._space(path[:-1])
            self.scope.taken.update({} if found is None else {path[-1]: found})

    def _words(self, at: int) -> Path:
        """The names of the qualified one that begins at ``at``."""
        rest = islice(self.tokens, at, None)
        words = takewhile(lambda one: one.kind == "id" or one.is_("::"), rest)
        return tuple(word.text for word in words if word.kind == "id")

    # -- what a name means -------------------------------------------------------

    def _named(self, at: int, token: Token) -> Token:
        before = at - 1 - (at > 1 and self._is(at - 1, "~"))
        if before < 0 or not self._is(before, "::"):
            member = before >= 0 and self._is(before, ".", "->")
            return token if member else self._read_as(token, self._found(token.text))
        if self.tokens[before - 1].text == token.text:  # ``Session::Session``, a constructor
            return self._told(token, self.made[before - 1].text)
        return self._read_as(token, self._qualified(at))

    def _read_as(self, token: Token, home: Path | None) -> Token:
        new = self.renamed.get((home, token.text)) if home is not None else None
        return token if new is None else self._told(token, new)

    @staticmethod
    def _told(token: Token, name: str) -> Token:
        return Token(token.kind, name, token.where, token.bol, token.hide, token.space)

    def _qualified(self, at: int) -> Path | None:
        chain = self._chain(at)
        if chain:
            return self._space(tuple(chain))
        return None if at > 1 and self._is(at - 2, ">") else ()

    def _chain(self, at: int) -> list[str]:
        """The names qualifying the one at ``at``, from the outermost in."""
        chain: list[str] = []
        while at > 1 and self._is(at - 1, "::") and self.tokens[at - 2].kind == "id":
            at -= 2
            chain.insert(0, self.tokens[at].text)
        return chain

    def _space(self, names: Path) -> Path | None:
        """The namespace ``names`` is where it is written - or an unscoped enum's own."""
        here = self._here()
        for stop in range(len(here), -1, -1):
            path = (*here[:stop], *names)
            if path in self.declared.names:
                return path
            if path in self.declared.enums:
                return self.declared.enums[path]
        return None

    def _found(self, name: str) -> Path | None:
        """Where C++ finds an unqualified name: in the namespaces about it, from the inside
        out, then in those it is ``using``, then in the global one."""
        scopes = list(self.scope.outwards())
        if self.defining is not None:
            scopes.insert(0, _Scope(self.defining, False))
        for scope in scopes:
            home = scope.taken.get(name) or self._within(scope.path, name)
            if home:
                return home
        used = (one for scope in scopes for one in scope.used)
        return next((one for one in (*used, ()) if self._declares(one, name)), None)

    def _within(self, path: Path, name: str) -> Path | None:
        """The nearest of a namespace and those around it to declare ``name``, short of the
        global one: what a program is ``using`` is looked in before that."""
        within = (path[:stop] for stop in range(len(path), 0, -1))
        return next((one for one in within if self._declares(one, name)), None)

    def _declares(self, path: Path, name: str) -> bool:
        return name in self.declared.names.get(path, ())

    def _is(self, at: int, *texts: str) -> bool:
        return self.tokens[at].is_(*texts)
