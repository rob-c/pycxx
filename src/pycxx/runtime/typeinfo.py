"""``typeid`` and ``std::type_info``, over :mod:`pycxx.std.typeinfo`."""

from __future__ import annotations

from pycxx.std.typeinfo import _INTERNED as _INTERNED
from pycxx.std.typeinfo import BUILTIN_WORDS as BUILTIN_WORDS
from pycxx.std.typeinfo import BUILTINS as BUILTINS
from pycxx.std.typeinfo import STRING_MANGLED as STRING_MANGLED
from pycxx.std.typeinfo import STRING_NAMES as STRING_NAMES
from pycxx.std.typeinfo import TOKEN as TOKEN
from pycxx.std.typeinfo import Type as Type
from pycxx.std.typeinfo import _arguments as _arguments
from pycxx.std.typeinfo import _base as _base
from pycxx.std.typeinfo import _base36 as _base36
from pycxx.std.typeinfo import _builtin as _builtin
from pycxx.std.typeinfo import _class_name as _class_name
from pycxx.std.typeinfo import _declarator as _declarator
from pycxx.std.typeinfo import _in_std as _in_std
from pycxx.std.typeinfo import _integer as _integer
from pycxx.std.typeinfo import _key as _key
from pycxx.std.typeinfo import _Mangler as _Mangler
from pycxx.std.typeinfo import _named as _named
from pycxx.std.typeinfo import _plain as _plain
from pycxx.std.typeinfo import _qualified as _qualified
from pycxx.std.typeinfo import _signed as _signed
from pycxx.std.typeinfo import _type as _type
from pycxx.std.typeinfo import _value_type as _value_type
from pycxx.std.typeinfo import bad_typeid as bad_typeid
from pycxx.std.typeinfo import mangle as mangle
from pycxx.std.typeinfo import type_index as type_index
from pycxx.std.typeinfo import type_info as type_info
from pycxx.std.typeinfo import typeid_dynamic as typeid_dynamic
from pycxx.std.typeinfo import typeid_of as typeid_of

__all__ = ["BUILTINS", "BUILTIN_WORDS", "STRING_MANGLED", "STRING_NAMES", "TOKEN", "Type",
           "bad_typeid", "mangle", "type_info", "typeid_dynamic", "typeid_of", "type_index"]
