"""A template's pack spelled in a parameter's type: ``std::integer_sequence<int, N...>``.

A function template taking one value per element of a pack - ``std::index_sequence`` is the
standard's way to say so - names the pack inside a template argument of its parameter's
type. The expansion is what C++ wrote: the type is the standard's sequence, and the argument
the pack expands to is kept by its name until a call says how many values there are.
"""

from __future__ import annotations

from pycxx.dialect import Dialect, using
from pycxx.nodes import Function, Name, Pack
from pycxx.parse_decl import parse
from pycxx.preprocessor import preprocess


def _parameters(source: str) -> list:
    """The parameters of the one function ``source`` defines."""
    tokens, _ = preprocess(source, "<packs>", None)
    with using(Dialect()):
        found = parse(tokens)
    function = next(decl for decl in found.decls if isinstance(decl, Function))
    return function.params


def test_a_parameter_whose_type_names_a_pack_keeps_the_expansion_the_pack_is() -> None:
    params = _parameters(
        "template <int... N>\n"
        "static void Generate(int firstIdx, std::integer_sequence<int, N...>) { }\n"
    )
    assert [param.name for param in params] == ["firstIdx", None]  # unnamed, as C++ names it
    ctype = params[1].ctype
    assert ctype.name == "std::integer_sequence"
    assert ctype.args[0].name == "int"
    #: The ``...`` is kept: a call's tail fills the pack, and the expansion marked here is
    #: what a fold over those arguments writes out - a bare name would be no expansion at
    #: all, indistinguishable from ``integer_sequence<int, N>`` of a single value.
    assert isinstance(ctype.args[1], Pack)
    assert isinstance(ctype.args[1].item, Name)
    assert ctype.args[1].item.parts == ["N"]


def test_a_parameter_named_after_a_pack_its_type_expands_reads_as_it_did_before() -> None:
    params = _parameters(
        "template <class... T>\nstatic void Take(std::size_t n, std::tuple<T...> values) { }\n"
    )
    assert [param.name for param in params] == ["n", "values"]
    assert params[1].ctype.name == "std::tuple"
    assert params[1].ctype.args
