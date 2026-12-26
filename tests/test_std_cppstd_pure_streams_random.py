"""Local streams and local engines exercise generic state without ROOT fixtures."""

from __future__ import annotations

import copy

from pycxx.std import random, streams


def test_stream_manipulators_keep_boolean_formatting_and_reset_width_after_one_field() -> None:
    output = streams.ostringstream()
    output << streams.boolalpha << True << " " << streams.noboolalpha << False
    output << " " << streams.setfill("0") << streams.setw(4) << 7 << " " << 8
    assert output.str() == "true 0 0007 8"


def test_formatter_registration_uses_the_nearest_registered_base() -> None:
    class Base:
        pass

    class Derived(Base):
        pass

    streams.stream_formatter(Base, lambda output, value: output << "base")
    output = streams.ostringstream()
    output << Derived()
    assert output.str() == "base"


def test_a_class_that_writes_itself_is_formatted_by_the_streams_own_state() -> None:
    class Pair:
        def cxx_write(self, stream: streams.ostream) -> None:
            stream << "(" << 1 / 3 << "," << 2.0 << ")"

    output = streams.ostringstream()
    output << Pair() << streams.setprecision(3) << Pair()
    assert output.str() == "(0.333333,2)(0.333,2)"


def test_the_twister_keeps_the_standards_ten_thousandth_word_and_seed_sequence() -> None:
    engine = random.mt19937()
    engine.discard(9999)
    assert engine() == 4123659995
    seeded = random.mt19937(1)
    reseeded = random.mt19937(7)
    reseeded.seed(1)
    assert seeded() == reseeded()
    assert seeded() == 4282876139
    assert random.mt19937.min() == 0 and random.mt19937.max() == 4294967295


def test_normal_distribution_reuses_its_pair_then_reset_uses_the_current_engine_state() -> None:
    engine = random.mt19937(9)
    distribution = random.normal_distribution(5, 2)
    distribution(engine)
    before = engine._state.tobytes(), tuple(engine._words)
    distribution(engine)
    assert (engine._state.tobytes(), tuple(engine._words)) == before
    distribution(engine)
    clone = copy.deepcopy(engine)
    distribution.reset()
    fresh = random.normal_distribution(5, 2)
    assert distribution(engine) == fresh(clone)


def test_the_default_engine_is_libcxxs_minstd_rand_and_spans_its_modulus() -> None:
    engine = random.default_random_engine()
    assert engine() == 48271
    assert random.default_random_engine(0)() == 0
    reseeded = random.default_random_engine(7)
    reseeded.discard(2)
    stepped = random.default_random_engine(7)
    stepped()
    stepped()
    assert reseeded() == stepped()
    assert random.default_random_engine.min() == 1
    assert random.default_random_engine.max() == 2147483646


def test_canonical_draws_over_the_engines_own_span_as_libcxx_does() -> None:
    """``std::uniform_real_distribution(0., 1.)`` on libc++'s default engine draws two words
    over its 31-bit span; with ``minstd_rand0``'s 16807 multiplier it was only ever [0, 0.5)."""
    engine = random.default_random_engine(12345)
    assert engine() == 595905495
    engine = random.default_random_engine(12345)
    assert random.uniform_real_distribution(0.0, 1.0)(engine) == 0.7255846763628813


def test_width_is_the_member_cpp_declares_and_the_one_field_it_applies_to() -> None:
    output = streams.ostringstream()
    assert output.width() == 0
    assert output.width(6) == 0
    assert output.width() == 6
    output << "ab"
    assert output.str() == "    ab" and output.width() == 0


def test_the_random_device_is_a_source_a_macro_seeds_an_engine_from() -> None:
    """``std::random_device``: the standard's non-deterministic source, which a macro calls
    once for a seed - ``std::default_random_engine eng(seed())``. Its numbers are the
    system's and answer to nothing, so what is promised is the range the standard states and
    that two devices are not one stream: ROOT's ``treeprocessors`` seeds each of its workers
    from one, and stops at "std::random_device is not a name of the C++ standard library
    this runtime keeps"."""
    device = random.random_device()
    drawn = [device() for _ in range(8)]
    assert all(isinstance(value, int) for value in drawn)
    assert all(device.min() <= value <= device.max() for value in drawn)
    assert device.min() == 0 and device.max() == 2**32 - 1
    assert device.entropy() > 0
    assert len(set(drawn)) > 1
