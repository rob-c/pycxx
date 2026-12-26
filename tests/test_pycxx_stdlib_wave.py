"""The stdlib wave: the <complex> functions, the regex surface, and the tagged unions.

Each test here exercises a definition the way the translated program reaches
it - ``std::norm(c)`` arrives as ``ROOT.std.norm(c)``, which is this module's
``norm``, and ``std::optional<int> o = 7`` arrives as a construction of
``optional['int']`` - because the definitions live in :mod:`pycxx.std.stdlib`
while the ``std`` host that names them is wired in :mod:`pycxx.std.containers`,
a file this wave does not own.
"""

from __future__ import annotations

import math

import pytest

from pycxx.std import stdlib
from pycxx.std.containers import std


def test_norm_of_a_complex_gives_its_squared_magnitude():
    #: ``std::norm`` squared-magnitudes a complex; the report's row prints 25 of (3, 4).
    made = stdlib.complex_type("double")(3.0, 4.0)
    assert stdlib.norm(made) == 25.0


def test_norm_of_a_real_number_gives_its_square():
    #: The C++ overload of a real takes it as a complex with no imaginary part.
    assert stdlib.norm(3.0) == 9.0


def test_conj_turns_the_sign_of_the_imaginary_part():
    #: The report's row prints "3 -4" of a conjugated (3, 4).
    made = stdlib.complex_type("double")(3.0, 4.0)
    flipped = stdlib.conj(made)
    assert (flipped.real(), flipped.imag()) == (3.0, -4.0)


def test_conj_of_a_real_number_answers_the_complex_of_it():
    made = stdlib.conj(3.0)
    assert (made.real(), made.imag()) == (3.0, 0.0)


def test_polar_of_no_angle_gives_the_real_magnitude():
    #: ``std::polar(2.0, 0.0)`` is 2 on the real axis, the report's row prints "2 0".
    made = stdlib.polar(2.0, 0.0)
    assert (made.real(), made.imag()) == (2.0, 0.0)


def test_polar_of_a_unit_angle_gives_the_point_on_the_circle():
    #: ``std::polar(1.0, 1.0)`` is (cos 1, sin 1), the row prints "0.540302 0.841471".
    made = stdlib.polar(1.0, 1.0)
    assert made.real() == pytest.approx(math.cos(1.0))
    assert made.imag() == pytest.approx(math.sin(1.0))


def test_polar_of_a_single_argument_takes_the_angle_as_zero():
    made = stdlib.polar(2.0)
    assert (made.real(), made.imag()) == (2.0, 0.0)


def test_polar_keeps_single_precision_when_the_magnitude_is_single():
    #: A ``std::polar(2.0f, 1.0f)`` is a ``complex<float>``, whose parts stay narrow.
    import numpy as np

    made = stdlib.polar(np.float32(2.0), np.float32(1.0))
    assert type(made) is stdlib.complex_type("float")


#: --- <any>: the cast is a cast -------------------------------------------------


def test_any_cast_of_a_type_the_any_does_not_hold_raises_bad_any_cast():
    #: C++ throws ``std::bad_any_cast``; a translated ``catch
    #: (const std::bad_any_cast&)`` is waiting for exactly that shape.
    held = stdlib.make_any["int"](3)
    with pytest.raises(stdlib.bad_any_cast):
        stdlib.any_cast["double"](held)


def test_any_cast_of_an_empty_any_raises_bad_any_cast():
    with pytest.raises(stdlib.bad_any_cast):
        stdlib.any_cast["int"](stdlib.AnyValue())


def test_any_cast_of_the_held_type_answers_the_value():
    #: The cast that fits still answers, and an any from a container reads the same.
    assert stdlib.any_cast["int"](stdlib.make_any["int"](3)) == 3
    assert stdlib.any_cast["double"](stdlib.make_any["double"](2.5)) == 2.5
    assert stdlib.any_cast["string"](stdlib.make_any["std::string"]("hi")) == "hi"


def test_bad_any_cast_says_its_own_name_as_the_cxx_one_does():
    assert stdlib.bad_any_cast("mismatch").what() == "std::bad_any_cast"


#: --- <regex>: the grammar C++ reads, translated to Python's ------------------


def test_a_pattern_that_is_not_ecmascript_raises_the_cxx_shaped_regex_error():
    #: Python raises its own ``re.error``; the translated program is waiting for
    #: ``std::regex_error``, with a ``what()`` as C++'s exception has.
    with pytest.raises(stdlib.regex_error) as raised:
        stdlib.regex("[")
    assert raised.value.what() == "The expression contained mismatched [ and ]."
    assert raised.value.code == stdlib.regex_constants.error_brack


def test_a_bad_escape_raises_the_regex_error_the_grammar_means():
    with pytest.raises(stdlib.regex_error) as raised:
        stdlib.regex(r"\c")
    assert raised.value.code == stdlib.regex_constants.error_escape


def test_the_control_escape_of_cA_matches_the_control_character():
    #: Python's ``re`` rejects ``\cX``; the ECMAScript grammar ``std::regex`` reads
    #: compiles it, so a translated pattern must reach the same match.
    assert stdlib.regex_match("\x01", stdlib.regex(r"\cA")) is True


def test_the_digit_class_is_the_ascii_digits_the_grammar_means():
    #: ECMAScript's ``\d`` is ``[0-9]``; Python's matches every Unicode digit.
    assert stdlib.regex_match("12345", stdlib.regex(r"\d+")) is True
    assert stdlib.regex_match("\u0661\u0662\u0663", stdlib.regex(r"\d+")) is False


def test_the_word_class_is_the_ascii_word_the_grammar_means():
    assert stdlib.regex_match("a_2", stdlib.regex(r"\w+")) is True
    assert stdlib.regex_match("caf\u00e9", stdlib.regex(r"\w+")) is False


def test_dollar_matches_only_the_real_end_not_before_a_trailing_newline():
    #: Python's ``$`` also matches before a trailing newline; ECMAScript's does not.
    assert stdlib.regex_search("abc\n", stdlib.regex("abc$")) is False
    assert stdlib.regex_search("abc", stdlib.regex("abc$")) is True


def test_a_dollar_inside_a_character_class_stays_the_literal_character():
    assert stdlib.regex_match("a$", stdlib.regex("[a$]+$")) is True


def test_an_escaped_dollar_stays_the_literal_character():
    assert stdlib.regex_match("a$", stdlib.regex(r"a\$")) is True


def test_replace_still_rewrites_the_dollar_groups_of_the_cxx_format():
    #: ``regex_replace``'s ``$1`` is the format string's, not the pattern's, so the
    #: pattern translation must not touch it.
    made = stdlib.regex_replace("key=value", stdlib.regex("([a-z]+)=([a-z]+)"), "$2=$1")
    assert made == "value=key"


def test_a_regex_made_with_icase_matches_the_other_case():
    #: ``std::regex("abc", std::regex_constants::icase)`` is the report's icase row.
    made = stdlib.regex("abc", stdlib.regex_constants.icase)
    assert stdlib.regex_match("ABC", made) is True


def test_a_regex_without_icase_still_refuses_the_other_case():
    assert stdlib.regex_match("ABC", stdlib.regex("abc")) is False


def test_the_multiline_flag_takes_the_dollar_to_each_lines_end():
    made = stdlib.regex("b$", stdlib.regex_constants.multiline)
    assert stdlib.regex_search("x\nb\n", made) is True
    assert stdlib.regex_search("x\nb\n", stdlib.regex("b$")) is False


def test_regex_match_fills_the_smatch_the_cxx_call_hands_it():
    #: ``std::regex_match(text, m, re)`` arrives as the three arguments in that order.
    m = stdlib.smatch()
    assert stdlib.regex_match("key=value", m, stdlib.regex("([a-z]+)=([a-z]+)")) is True
    assert m[0] == "key=value"
    assert m.size() == 3
    assert m.str(0) == "key=value"
    assert m.str(1) == "key"
    assert m.str(2) == "value"


def test_regex_search_fills_the_smatch_with_the_first_match_it_found():
    m = stdlib.smatch()
    assert stdlib.regex_search("key=value", m, stdlib.regex("=([a-z]+)")) is True
    assert m[0] == "=value"
    assert m.str(1) == "value"
    assert m.position() == 3


def test_a_regex_match_that_found_nothing_leaves_the_smatch_without_one():
    m = stdlib.smatch()
    assert stdlib.regex_match("no", m, stdlib.regex("yes")) is False
    assert m.size() == 0
    assert m.str(0) == ""


def test_a_group_that_took_no_part_names_the_empty_text():
    m = stdlib.smatch()
    stdlib.regex_search("key=value", m, stdlib.regex("(z)?=([a-z]+)"))
    assert m.str(1) == ""
    assert m.str(2) == "value"


def test_the_iterator_over_matches_steps_as_the_translated_loop_does():
    #: The loop the translator writes is ``while it != end: ... ; it += 1``.
    text = "a1 b2 c3"
    it = stdlib.sregex_iterator(text, 0, len(text), stdlib.regex("[0-9]"))
    end = stdlib.sregex_iterator()
    found = 0
    while it != end:
        found += 1
        it += 1
    assert found == 3


def test_the_iterator_takes_the_text_and_the_pattern_alone():
    it = stdlib.sregex_iterator("a1 b2", stdlib.regex("[0-9]"))
    assert it.str() == "1"


def test_the_iterator_is_the_match_it_stands_on():
    #: ``*it`` reads as the iterator itself, so ``(*it).str()`` is ``it.str()``.
    it = stdlib.sregex_iterator("a1 b2", 0, 5, stdlib.regex("[0-9]"))
    assert it[0] == "1"
    it += 1
    assert it.str() == "2"
    it += 1
    assert it == stdlib.sregex_iterator()


def test_the_templated_regex_iterator_takes_the_string_iterators_name():
    it = stdlib.regex_iterator["std::string::iterator"]("a1 b2", stdlib.regex("[0-9]"))
    assert it.str() == "1"


def test_an_iterator_whose_string_did_not_reach_it_names_the_gap():
    #: The two ends arrive as positions when the translation cannot pass the string;
    #: that is a gap to name, not a step to guess.
    with pytest.raises(TypeError, match="string itself did not reach"):
        stdlib.sregex_iterator(0, 4, stdlib.regex("[0-9]"))


#: --- <optional>, <variant> and <utility>'s forward ---------------------------


def test_an_optional_made_empty_then_assigned_holds_the_value():
    #: The translated declaration is ``optional['int']()`` and the store ``o = 7``
    #: lands in place, as the atomic's store does, once the emitter's rule is wired.
    o = stdlib.optional["int"]()
    assert o.has_value() is False
    o.assigned(7)
    assert o.has_value() is True
    assert o.value() == 7
    assert o.value_or(0) == 7


def test_an_optional_made_of_a_value_holds_it():
    o = stdlib.optional["int"](7)
    assert (o.has_value(), o.value(), o.value_or(0)) == (True, 7, 7)


def test_the_value_of_an_optional_without_one_raises_bad_optional_access():
    with pytest.raises(stdlib.bad_optional_access):
        stdlib.optional["int"]().value()


def test_std_nullopt_is_an_empty_optional_and_equals_another_empty_one():
    assert std.nullopt is stdlib.nullopt
    assert std.nullopt == stdlib.optional()
    assert std.nullopt != stdlib.optional("value")


def test_the_empty_optionals_value_or_answers_the_other_one():
    assert stdlib.optional["int"]().value_or(5) == 5


def test_an_optional_reads_as_its_value_where_the_program_took_it():
    #: ``*o`` reads as the optional itself, so it converts as the value does and
    #: reaches the value's members, which is what ``o->size()`` asks of it.
    o = stdlib.optional["std::string"]("hi")
    assert str(o) == "hi"
    assert o.size() == 2


def test_a_variant_holds_the_alternative_its_value_is():
    v = stdlib.variant["int", "double"](3)
    assert v.index() == 0
    assert v.holds("int") is True
    v.assigned(2.5)
    assert v.index() == 1
    assert v.holds("double") is True


def test_a_variant_of_a_string_alternative_takes_the_string():
    v = stdlib.variant["int", "std::string"]("hi")
    assert v.index() == 1
    assert stdlib.holds_alternative["std::string"](v) is True


def test_a_variant_made_of_nothing_holds_the_first_alternatives_zero():
    v = stdlib.variant["int", "double"]()
    assert (v.index(), v.held) == (0, 0)


def test_holds_alternative_names_the_alternative_the_variant_holds():
    v = stdlib.variant["int", "double"](2.5)
    assert stdlib.holds_alternative["int"](v) is False
    assert stdlib.holds_alternative["double"](v) is True


def test_get_if_answers_the_pointer_or_nothing():
    #: The translated read is ``q[0] if q is not None else -1``: the pointer is the
    #: value wrapped for ``*q``, and no pointer is ``None``, as null is.
    w = stdlib.variant["int", "double"](7)
    q = stdlib.get_if["int"](w)
    assert q[0] == 7
    assert stdlib.get_if["double"](w) is None


def test_the_variant_questions_still_read_a_value_the_store_rebound():
    #: ``v = 2.5`` of a variant rebinds the name where no in-place store is wired;
    #: the questions answer anyway, because a Python value knows its own kind.
    assert stdlib.holds_alternative["double"](2.5) is True
    assert stdlib.get_if["double"](2.5)[0] == 2.5
    assert stdlib.get_if["int"](2.5) is None


def test_a_value_no_alternative_names_is_refused():
    with pytest.raises(TypeError, match="variant<int,double>"):
        stdlib.variant["int", "double"]("hi")


class ThrowOnCopy:
    """``struct ThrowForVariant``: a class whose copy constructor throws."""

    def __init__(self, other: object = None) -> None:
        if other is not None:
            raise RuntimeError("copy ctor")

    def __deepcopy__(self, memo: dict[int, object]) -> ThrowOnCopy:
        return type(self)(self)


def test_a_variant_holds_the_alternative_the_tag_names_whatever_its_pythons_type():
    #: The tag a variant's column keeps decides, so two alternatives of one Python type
    #: stay apart: ``variant.emplace<1>(1)`` is not the ``int`` alternative's ``1``.
    v = stdlib.variant["std::optional<int>", "float"]()
    v.assigned_at(1, 1)
    assert (v.index(), v.held) == (1, 1)
    assert v.holds("float") is True


def test_a_variant_made_at_no_alternative_is_valueless():
    #: ``variant_npos`` is the index of a variant that holds no alternative at all.
    v = stdlib.variant["int", "double"]()
    v.assigned_at(stdlib.variant.valueless_index)
    assert v.valueless_by_exception() is True
    assert v.index() == stdlib.variant.valueless_index


def test_an_assignment_copies_the_value_as_cpp_does():
    #: ``v = w`` copy-constructs the alternative into the variant, so the value assigned
    #: is a copy of it and not the object the macro holds.
    class Counted:
        made = 0

        def __init__(self) -> None:
            Counted.made += 1

        def __deepcopy__(self, memo: dict[int, object]) -> Counted:
            return type(self)()

    v = stdlib.variant["int", "Counted"]()
    v.assigned(Counted())
    assert Counted.made == 2
    assert v.holds("Counted") is True


def test_a_copy_that_throws_leaves_the_variant_valueless():
    #: libc++ destroys the alternative it held before it copy-constructs the new one, so a
    #: copy that throws leaves the variant valueless, as ROOT's VariantException test finds.
    v = stdlib.variant["std::string", "ThrowOnCopy"]("str")
    with pytest.raises(RuntimeError, match="copy ctor"):
        v.assigned(ThrowOnCopy())
    assert v.valueless_by_exception() is True
    with pytest.raises(stdlib.bad_variant_access):
        std.get[0](v)


def test_get_if_reads_the_variant_a_cell_points_at():
    #: ``std::get_if<T>(p)`` of a ``variant<Ts...>*``: the pointer is a cell here, whose
    #: value is the variant the question is about.
    class Cell:
        _cint_cell = True

        def __init__(self, value: object) -> None:
            self.value = value

    v = stdlib.variant["int", "double"](2.5)
    assert stdlib.get_if["double"](Cell(v))[0] == 2.5
    assert stdlib.get_if["int"](Cell(v)) is None


def test_forward_hands_the_value_on_whichever_type_was_named():
    #: The translated call is ``forward['int'](x)``; the plain spelling stays
    #: callable, as the host's own forward was.
    assert stdlib.forward["int"](42) == 42
    assert stdlib.forward(42) == 42
