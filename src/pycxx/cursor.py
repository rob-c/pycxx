"""Walking a macro's tokens: looking ahead, backing up, and refusing at the right line.

C++ cannot be parsed without guessing - ``a * b;`` is a declaration or a
product depending on what ``a`` is - so the parser tries one reading, and
backs up to try the other when the first does not fit. :meth:`Cursor.trial`
is that: it runs a parse and, if the parse does not fit, puts the cursor
back where it was and says so with ``None``.
"""

from __future__ import annotations

from collections.abc import Callable as Callable
from typing import TYPE_CHECKING as TYPE_CHECKING
from typing import TypeVar as TypeVar

from .ctype import BUILTIN_WORDS as BUILTIN_WORDS
from .ctype import CType as CType
from .dialect import active as active
from .errors import Refusal as Refusal
from .errors import Where as Where
from .gtest_macros import TEMPLATES as GTEST_TEMPLATES
from .substitute import member_of as member_of
from .tokens import Token as Token

__all__ = ["Cursor", "NoParse", "KEYWORDS", "STD_NAMES", "looks_like_type", "is_template"]

T = TypeVar("T")

#: C++'s reserved words that can never be the name of a variable or a type.
KEYWORDS = frozenset(
    """alignas alignof asm auto bool break case catch char char16_t char32_t class const
    constexpr const_cast continue decltype default delete do double dynamic_cast else enum
    explicit export extern false float for friend goto if inline int long mutable namespace
    new noexcept nullptr operator private protected public register reinterpret_cast return
    short signed sizeof static static_assert static_cast struct switch template this
    thread_local throw true try typedef typeid typename union unsigned using virtual void
    volatile wchar_t while""".split()
)

#: Names the standard library declares that a macro uses unqualified after ``using namespace std``.
STD_NAMES = frozenset(
    """string vector map multimap unordered_map unordered_multimap set multiset unordered_set
    unordered_multiset forward_list list deque array pair bitset
    tuple make_pair make_tuple unique_ptr shared_ptr make_unique make_shared function
    numeric_limits complex cout cerr clog endl flush setw setprecision setfill fixed
    scientific left right boolalpha noboolalpha ostringstream stringstream istringstream
    ifstream ofstream fstream ostream istream sort min max swap abs fabs sqrt pow exp log
    log10 sin cos tan atan atan2 floor ceil round accumulate iota fill copy find
    count reverse to_string stoi stod stof getline ios string_view hex dec showpos
    noshowpos distance begin end transform any_of all_of none_of max_element min_element
    iterator size_t get tie ref cref move forward runtime_error exception
    exp2 log2 cbrt hypot fmod remainder erf erfc tgamma lgamma asin acos sinh cosh tanh trunc isnan
    isinf""".split()
)

#: The words that begin a template argument list after them, whatever else is known.
KNOWN_TEMPLATES = frozenset(
    """vector map multimap unordered_map unordered_multimap set multiset unordered_set
    unordered_multiset forward_list list deque array pair
    tuple make_pair make_tuple unique_ptr shared_ptr make_unique make_shared function
    numeric_limits complex get basic_string static_cast dynamic_cast reinterpret_cast
    const_cast atomic optional variant valarray bitset initializer_list less greater hash
    reference_wrapper weak_ptr remove_reference decay is_same enable_if span duration
    duration_cast
    time_point is_same_v is_integral is_integral_v is_floating_point is_floating_point_v
    is_arithmetic is_arithmetic_v is_signed is_signed_v is_unsigned is_unsigned_v is_pointer
    is_pointer_v is_reference is_reference_v is_array is_array_v is_const is_const_v is_void
    is_void_v is_enum is_enum_v is_class is_class_v is_fundamental is_fundamental_v is_scalar
    is_scalar_v is_base_of is_base_of_v any_cast get_if holds_alternative make_optional
    static_pointer_cast dynamic_pointer_cast const_pointer_cast declval bit_cast
    integral_constant conditional conditional_t enable_if enable_if_t to_integer
    integer_sequence index_sequence make_integer_sequence make_index_sequence
    remove_const_t remove_cv_t remove_reference_t decay_t common_type_t add_const_t
    add_pointer_t make_signed_t make_unsigned_t underlying_type_t result_of_t
    invoke_result_t tuple_element_t aligned_storage_t
    duration_cast time_point_cast""".split()
)

#: The standard names of types, as opposed to the functions std also declares.
STD_TYPES = frozenset(
    """string vector map multimap unordered_map unordered_multimap set multiset unordered_set
    unordered_multiset forward_list list deque array pair
    tuple unique_ptr shared_ptr function numeric_limits complex ostringstream stringstream
    istringstream ifstream ofstream fstream ostream istream string_view size_t iterator
    runtime_error exception optional variant atomic bitset valarray initializer_list
    type_info type_index div_t ldiv_t lldiv_t byte
    int32_t uint32_t int64_t uint64_t uint8_t ptrdiff_t mutex thread chrono mt19937
    random_device default_random_engine uniform_real_distribution uniform_int_distribution
    normal_distribution exponential_distribution poisson_distribution nano micro milli ratio
    duration time_point integer_sequence index_sequence make_integer_sequence
    make_index_sequence""".split()
)

#: C's types that are named, not keywords, and a macro uses without declaring.
C_TYPES = frozenset({"FILE", "time_t", "va_list", "clock_t"})


class NoParse(Exception):
    """A trial reading did not fit; the cursor goes back and another is tried."""


def is_template(name: str) -> bool:
    """Does ``name`` begin a template argument list: the standard's templates, GoogleTest's,
    or the dialect's?"""
    return name in KNOWN_TEMPLATES or name in GTEST_TEMPLATES or name in active().templates


def looks_like_type(parts: list[str], known: set[str]) -> bool:
    """Would ``a::b::c`` be the name of a type, from its spelling and what has been declared?"""
    last = parts[-1]
    dialect = active()
    if last in known or last in BUILTIN_WORDS or "::".join(parts) in dialect.all_typedefs:
        return True
    if len(parts) == 1 and last in C_TYPES:
        return True
    if len(parts) > 1:
        return _qualified_type(parts, known)
    return bool(dialect.class_pattern.match(last) or dialect.typedef_pattern.match(last))


def _qualified_type(parts: list[str], known: set[str]) -> bool:
    last = parts[-1]
    if parts[0] == "std":
        return last in STD_TYPES or last.endswith("_t")
    dialect = active()
    if parts[-2] in dialect.type_namespaces or parts[-2] in known:
        return last[:1].isupper()
    return bool(dialect.class_pattern.match(last))


class Cursor:
    """A position in a macro's tokens, and the names declared so far that guide the guesses."""

    def __init__(self, tokens: list[Token]) -> None:
        end = tokens[-1].where if tokens else Where("<macro>", 1)
        self.tokens = [*tokens, Token("eof", "", end)]
        self.at = 0
        #: The names declared as types: classes, typedefs, enums, template parameters.
        self.types: set[str] = set()
        #: The names declared as templates.
        self.templates: set[str] = set()
        #: The variables in scope, innermost last - a declared variable is never a type.
        self.variables: list[set[str]] = [set()]
        #: The aliases in scope, innermost last: C++ ends a function's ``using`` with its block,
        #: so two functions may give one name two types (``contPair_t`` in ``commonUtils.h``).
        self.alias_scopes: list[dict[str, CType]] = [{}]
        #: Each integral constant the program declares with a number, ``constexpr int N = 5;`` or
        #: ``enum { kN = 3 }``: a template argument naming one *is* that number, as C++ folds it.
        self.integer_constants: dict[str, int] = {}
        #: Nonzero while ``>`` closes a template argument list rather than comparing.
        self.angle = 0
        #: ``namespace fs = std::filesystem;``: each alias, and the namespace it names.
        self.namespace_aliases: dict[str, list[str]] = {}
        #: ``using ns::Name;``: each name a using-declaration brought in, and its full path.
        self.using_names: dict[str, list[str]] = {}

    def unaliased(self, parts: list[str]) -> list[str]:
        """``fs::path`` as ``std::filesystem::path``, when ``fs`` is an alias; ``Name`` as
        ``ns::Name`` after ``using ns::Name;``."""
        if len(parts) > 1 and parts[0] in self.namespace_aliases:
            return [*self.namespace_aliases[parts[0]], *parts[1:]]
        if parts and parts[0] in self.using_names and not self._declared_here(parts[0]):
            return [*self.using_names[parts[0]], *parts[1:]]
        return parts

    def _declared_here(self, name: str) -> bool:
        """Whether the macro declared ``name`` itself - a variable in scope, or a type."""
        return name in self.types or any(name in scope for scope in self.variables)

    # -- looking --------------------------------------------------------------

    def peek(self, ahead: int = 0) -> Token:
        index = min(self.at + ahead, len(self.tokens) - 1)
        return self.tokens[index]

    @property
    def where(self) -> Where:
        return self.peek().where

    def at_(self, *texts: str) -> bool:
        token = self.peek()
        return token.kind in ("op", "id") and token.text in texts

    def take(self) -> Token:
        token = self.peek()
        if token.kind == "eof":
            raise Refusal("the macro ends in the middle of a declaration or statement", token.where)
        self.at += 1
        return token

    def accept(self, *texts: str) -> bool:
        if self.at_(*texts):
            self.at += 1
            return True
        return False

    def expect(self, text: str) -> Token:
        if not self.at_(text):
            self.fail(f"{text!r} was expected")
        return self.take()

    def identifier(self) -> str:
        token = self.peek()
        if token.kind != "id" or token.text in KEYWORDS:
            self.fail("a name was expected")
        self.at += 1
        return token.text

    def fail(self, why: str) -> None:
        """Refuse what is at the cursor: the parse cannot go on from here."""
        token = self.peek()
        found = "the end of the macro" if token.kind == "eof" else repr(token.text)
        raise Refusal(f"{why}, and {found} is there instead", token.where)

    def refuse(self, why: str, where: Where | None = None) -> Refusal:
        """A refusal of a construct, by name, at ``where`` or the cursor."""
        return Refusal(why, where or self.where)

    # -- guessing -------------------------------------------------------------

    def trial(self, parse: Callable[[], T]) -> T | None:
        """What ``parse`` reads from here, or ``None`` with the cursor back where it was."""
        at, tokens, angle = self.at, self.tokens, self.angle
        depth = len(self.variables)
        try:
            return parse()
        except (NoParse, Refusal):
            self.at, self.tokens, self.angle = at, tokens, angle
            del self.variables[depth:]
            return None

    def lookahead(self, parse: Callable[[], object]) -> bool:
        """Does ``parse`` read from here? The cursor stays where it is either way."""
        at, tokens, angle = self.at, self.tokens, self.angle
        found = self.trial(parse) is not None
        self.at, self.tokens, self.angle = at, tokens, angle
        return found

    def listed(self, read: Callable[[], T], *closing: str) -> list[T]:
        """What ``read`` reads, comma after comma, until one of ``closing`` (left unread)."""
        items: list[T] = []
        while not self.at_(*closing):
            items.append(read())
            if not self.accept(","):
                break
        return items

    def split_shift(self) -> None:
        """Make a ``>>`` that closes two template argument lists into two ``>``."""
        token = self.peek()
        if token.is_(">>"):
            half = Token("op", ">", token.where)
            self.tokens = [*self.tokens[: self.at], half, half, *self.tokens[self.at + 1 :]]

    # -- scopes ---------------------------------------------------------------

    def declare(self, name: str) -> None:
        self.variables[-1].add(name)

    def is_variable(self, name: str) -> bool:
        return any(name in scope for scope in self.variables)

    def push(self) -> None:
        self.variables.append(set())
        self.alias_scopes.append({})

    def pop(self) -> None:
        self.variables.pop()
        self.alias_scopes.pop()

    def alias_of(self, name: str) -> CType | None:
        """The type an alias in scope stands for, the innermost block's answer first."""
        for scope in reversed(self.alias_scopes):
            if name in scope:
                return scope[name]
        return None

    def is_type(self, parts: list[str]) -> bool:
        if len(parts) == 1 and self.is_variable(parts[0]):
            return False
        return looks_like_type(parts, self.types) or self.member_alias(parts) is not None

    def member_alias(self, parts: list[str]) -> CType | None:
        """The type ``counter_t::value_type`` is, of an alias ``counter_t`` in scope - or of a
        class template the dialect's library answers for, ``RByteSwap<N>::value_type``, whose
        aliases that library knows as a function of the arguments it was given."""
        if len(parts) != 2:
            return None
        args = list(getattr(self, "scope_args", None) or [])
        bound = self.alias_of(parts[0]) or CType(parts[0], args)
        return member_of(bound, parts[1])
