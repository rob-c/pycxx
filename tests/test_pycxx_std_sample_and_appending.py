"""``std::sample``, ``std::adjacent_difference`` and writing at a container's end.

ROOT's own gtests draw a sample of a chain's event numbers with ``std::sample``
before they build the files they then join (``dataframe_incomplete_entries``),
and ``dataframe_snapshot`` differences a ``RVec`` with
``std::adjacent_difference`` and appends one file-name list to another with
``std::back_inserter``. The numbers the standard's draws are libc++'s, so the
expected values below were printed by Apple clang's ``std::sample`` over
``std::mt19937{7}`` and its ``std::adjacent_difference`` - the same library the
ROOT oracle is built against.
"""

from __future__ import annotations

import pytest

from pycxx import run_source

HEADERS = (
    "#include <algorithm>\n#include <cstdio>\n#include <numeric>\n"
    "#include <random>\n#include <string>\n#include <vector>\n\n"
)


def test_sample_draws_the_four_values_libcxx_draws_from_ten(capsys) -> None:
    """``std::sample(v.begin(), v.end(), out, 4, g)``: the standard's selection, number for
    number - libc++ walks the population and keeps an element with probability
    ``left / unsampled``, drawing the denominator's ``uniform_int_distribution``."""
    run_source(
        HEADERS
        + """
        void sample() {
            std::mt19937 g{7};
            std::vector<unsigned int> population(10);
            std::iota(population.begin(), population.end(), 0u);
            std::vector<unsigned int> drawn(4);
            std::sample(population.begin(), population.end(), drawn.begin(), drawn.size(), g);
            printf("%u %u %u %u\\n", drawn[0], drawn[1], drawn[2], drawn[3]);
        }
        """,
        "sample.C",
    )
    assert capsys.readouterr().out.split() == ["2", "5", "7", "9"]


def test_sample_of_more_than_the_population_is_the_population(capsys) -> None:
    """``n`` larger than the range draws every element once, as libc++'s ``min(n, size)``."""
    run_source(
        HEADERS
        + """
        void oversample() {
            std::mt19937 g{7};
            std::vector<int> population{4, 5, 6};
            std::vector<int> drawn(5, -1);
            std::sample(population.begin(), population.end(), drawn.begin(), 5, g);
            printf("%d %d %d %d\\n", drawn[0], drawn[1], drawn[2], (int)drawn.size());
        }
        """,
        "oversample.C",
    )
    assert capsys.readouterr().out.split() == ["4", "5", "6", "5"]


def test_adjacent_difference_leaves_the_first_value_and_the_steps_between(capsys) -> None:
    """``std::adjacent_difference``: the first element as it is, then each difference - the
    shape a test reads back as ``{entry, 1, 1, 1, 1, 1}``."""
    run_source(
        HEADERS
        + """
        void differences() {
            std::vector<float> v{1, 2, 4, 7};
            std::vector<float> diffs(4);
            std::adjacent_difference(v.begin(), v.end(), diffs.begin());
            printf("%g %g %g %g\\n", diffs[0], diffs[1], diffs[2], diffs[3]);
        }
        """,
        "differences.C",
    )
    assert capsys.readouterr().out.split() == ["1", "1", "2", "3"]


def test_adjacent_difference_onto_its_own_range_reads_every_element_before_writing(
    capsys,
) -> None:
    """``adjacent_difference(v.begin(), v.end(), v.begin())`` is the idiom that differences a
    vector in place, so each element is read before the one before it is overwritten."""
    run_source(
        HEADERS
        + """
        void in_place() {
            std::vector<int> v{1, 2, 4, 7, 11};
            std::adjacent_difference(v.begin(), v.end(), v.begin());
            printf("%d %d %d %d %d\\n", v[0], v[1], v[2], v[3], v[4]);
        }
        """,
        "in_place.C",
    )
    assert capsys.readouterr().out.split() == ["1", "1", "2", "3", "4"]


def test_copy_into_a_back_inserter_appends_rather_than_overwrites(capsys) -> None:
    """``std::back_inserter`` is the end of the container it names: ROOT's snapshot test
    appends its file names to a vector that already holds some, so the copy grows it."""
    run_source(
        HEADERS
        + """
        void appended() {
            std::vector<std::string> names{"a", "b"};
            std::vector<std::string> all{"first"};
            std::copy(names.begin(), names.end(), std::back_inserter(all));
            printf("%d %s %s %s\\n", (int)all.size(), all[0].c_str(), all[1].c_str(),
                   all[2].c_str());
        }
        """,
        "appended.C",
    )
    assert capsys.readouterr().out.split() == ["3", "first", "a", "b"]


def test_transform_into_a_back_inserter_appends_what_the_function_returns(capsys) -> None:
    """``std::transform`` writes through a back inserter too - each answer put at the end."""
    run_source(
        HEADERS
        + """
        void doubled() {
            std::vector<int> v{1, 2, 3};
            std::vector<int> out{10};
            std::transform(v.begin(), v.end(), std::back_inserter(out),
                           [](int x) { return 2 * x; });
            printf("%d %d %d %d\\n", (int)out.size(), out[0], out[1], out[2]);
        }
        """,
        "doubled.C",
    )
    assert capsys.readouterr().out.split() == ["4", "10", "2", "4"]


def test_a_bernoulli_distribution_is_the_canonical_draw_below_its_probability(capsys) -> None:
    """``std::bernoulli_distribution``: libc++ draws one ``uniform_real_distribution<double>``
    and answers whether it is below ``p``, so the coins of a seed are C++'s coins - which
    ``ntuple_extended`` swaps two views by, and a stream that drew otherwise would leave
    another engine in another state."""
    run_source(
        HEADERS
        + """
        void coins() {
            std::mt19937 g{9};
            std::bernoulli_distribution half(0.5);
            for (int i = 0; i < 20; ++i) printf("%d ", (int)half(g));
            printf("\\n");
            std::mt19937 h{11};
            std::bernoulli_distribution quarter(0.25);
            for (int i = 0; i < 20; ++i) printf("%d ", (int)quarter(h));
            printf("\\n");
        }
        """,
        "coins.C",
    )
    drawn = capsys.readouterr().out.split()
    assert drawn[:20] == "1 1 1 1 1 0 1 1 1 1 1 1 0 0 0 1 1 0 0 0".split()
    assert drawn[20:] == "1 0 1 0 1 1 0 0 1 0 0 0 0 0 0 0 0 0 0 1".split()


def test_a_uniform_int_distribution_masks_and_rejects_as_libcxx_does() -> None:
    """``std::uniform_int_distribution``: libc++ masks as many of a word's low bits as the
    interval needs and draws again when the value is one the interval cannot hold, so a
    sample drawn through it is ROOT's own. These are Apple clang's draws of
    ``std::mt19937{7}``, whose words this runtime already keeps number for number."""
    from pycxx.std import random

    draws = {}
    for low, high, count in ((0, 9, 12), (1, 9, 12), (1, 100, 8)):
        engine = random.mt19937(7)
        spread = random.uniform_int_distribution(low, high)
        draws[low, high] = [spread(engine) for _ in range(count)]
    assert draws[0, 9] == [4, 9, 6, 3, 3, 7, 7, 9, 7, 8, 9, 8]
    assert draws[1, 9] == [5, 7, 4, 4, 8, 8, 8, 9, 9, 8, 7, 5]
    assert draws[1, 100] == [48, 69, 26, 68, 84, 24, 93, 58]


def test_a_distribution_draws_from_whichever_engine_it_is_handed() -> None:
    """The words a draw takes are worked out once, from the interval and the engine's own
    span, and kept beside the engine they were worked out for. A distribution handed a
    second engine therefore draws the second's words - each stream unchanged, and unchanged
    by being interleaved with the other."""
    from pycxx.std import random

    alone = {}
    for seed in (7, 9):
        alone[seed] = [random.uniform_int_distribution(0, 9)(random.mt19937(seed))]
    engine_a, engine_b = random.mt19937(7), random.mt19937(9)
    spread = random.uniform_int_distribution(0, 9)
    interleaved = [spread(engine_a) if turn % 2 == 0 else spread(engine_b) for turn in range(2)]
    assert interleaved[0] == alone[7][0] == 4, "the first engine's word, drawn first"
    assert interleaved[1] == alone[9][0] == 5, "the second engine's word, not the first's again"


def test_a_one_value_interval_draws_nothing_and_a_wider_one_is_refused() -> None:
    """An interval of one value is that value, without a word spent of the engine's stream -
    libc++ hands it back - and one wider than the engine is refused rather than looping."""
    from pycxx.std import random

    class Counter:
        drawn = 0

        def __call__(self) -> int:
            self.drawn += 1
            return 1234

        @staticmethod
        def min() -> int:
            return 0

        @staticmethod
        def max() -> int:
            return 0xFFFFFFFF

    engine = Counter()
    assert random.uniform_int_distribution(7, 7)(engine) == 7 and engine.drawn == 0
    with pytest.raises(ValueError, match="wider than the engine"):
        random.uniform_int_distribution(0, 2**70)(random.default_random_engine())


def test_the_first_and_last_element_of_a_vector_are_written_through_their_name(
    capsys,
) -> None:
    """``v.front() = x`` and ``v.back() = x``: ``front`` and ``back`` answer the element
    itself, which C++ writes through - ROOT's snapshot test sets the first entry of the
    differences it compares that way."""
    run_source(
        HEADERS
        + """
        void ends() {
            std::vector<float> target(3, 1.f);
            target.front() = 5.f;
            target.back() = 7.f;
            printf("%g %g %g\\n", target[0], target[1], target[2]);
            std::vector<int> counted{1, 2, 3};
            counted.front() += 10;
            printf("%d %d\\n", counted[0], counted[1]);
        }
        """,
        "ends.C",
    )
    assert capsys.readouterr().out.split() == ["5", "1", "7", "11", "2"]


def test_an_unranged_int_distribution_draws_over_the_whole_of_its_type() -> None:
    """``std::uniform_int_distribution<T> distrib;`` - the declaration ROOT's
    ``ntuple_extended`` fills a hundred million entries with - draws over ``T``'s whole
    width, not over the one value a missing range would be: C++'s ``b`` defaults to
    ``numeric_limits<T>::max()``. Apple clang's words of ``std::mt19937{5}`` follow."""
    from pycxx.std import random

    whole = random.uniform_int_distribution["unsigned int"]()
    assert (whole.a(), whole.b()) == (0, 4294967295)
    engine = random.mt19937(5)
    assert [whole(engine) for _ in range(4)] == [953453411, 236996814, 3739766767, 3570525885]
    signed = random.uniform_int_distribution()
    assert (signed.a(), signed.b()) == (0, 2147483647)
    engine = random.mt19937(5)
    assert [signed(engine) for _ in range(3)] == [953453411, 236996814, 1592283119]


def test_a_distribution_over_a_type_with_no_width_is_refused() -> None:
    """A subscript of a non-integer type is a template argument C++ would refuse."""
    from pycxx.std import random

    with pytest.raises(TypeError, match="needs an integer type"):
        random.uniform_int_distribution["std::string"]()


def test_shuffle_swaps_the_place_libcxx_draws_for_each_element(capsys) -> None:
    """``std::shuffle(begin, end, g)``: libc++ walks the range from its start and swaps each
    element with one of the places from there on, drawing the distance from a
    ``uniform_int_distribution`` - the standard's shuffle after LWG 2701. Apple clang's
    ``std::mt19937{7}`` over ten elements is below; scaling a float into the range, which is
    what this did, drew a different permutation of the same engine."""
    run_source(
        HEADERS
        + """
        void shuffled() {
            std::mt19937 g{7};
            std::vector<int> v(10);
            std::iota(v.begin(), v.end(), 0);
            std::shuffle(v.begin(), v.end(), g);
            for (int i = 0; i < 10; ++i) printf("%d ", v[i]);
            printf("\\n");
        }
        """,
        "shuffled.C",
    )
    assert capsys.readouterr().out.split() == [str(n) for n in (4, 7, 5, 6, 8, 3, 0, 1, 9, 2)]


def test_an_unranged_int_distribution_draws_the_engines_word_where_nothing_is_refused() -> None:
    """A whole ``uint32_t`` interval over a 32-bit engine is the draw libc++ makes of the
    engine's own word: ``w`` bits of a 32-bit span, every value the interval holds. So it
    spends one word, and that word, rather than stepping through an engine of its own - the
    shape ROOT's ``ntuple_extended`` makes fifty million of. A masked interval whose bits
    hold it exactly is the same one word, masked."""
    from pycxx.std import random

    class Counter:
        """An engine of three known words, counting the ones it spends."""

        def __init__(self) -> None:
            self.words = [0xFFFFFFFF, 0x0000002A, 0x80000000]
            self.drawn = 0

        def __call__(self) -> int:
            self.drawn += 1
            return self.words.pop(0)

        @staticmethod
        def min() -> int:
            return 0

        @staticmethod
        def max() -> int:
            return 0xFFFFFFFF

    engine = Counter()
    whole = random.uniform_int_distribution["unsigned int"]()
    assert [whole(engine) for _ in range(3)] == [0xFFFFFFFF, 0x2A, 0x80000000]
    assert engine.drawn == 3, "one word a draw, and no word drawn again"

    engine = Counter()
    eight = random.uniform_int_distribution(0, 7)
    assert [eight(engine) for _ in range(3)] == [7, 2, 0], "the word's low three bits"
    assert engine.drawn == 3


def test_a_sequence_of_integers_hands_its_pack_to_the_template_that_takes_one(capsys) -> None:
    """``f(model, 0, std::make_integer_sequence<int, 4>{})`` of ``template <int... N> f(T&,
    int, std::integer_sequence<int, N...>)``: the pack is the *type* of the third argument,
    so ``N`` is ``0, 1, 2, 3`` and the object itself is never read. ``std::index_sequence``
    and ``std::make_index_sequence`` are the same ``integer_sequence`` over ``size_t``. The
    numbers are Apple clang's run of this program."""
    run_source(
        HEADERS
        + """
        template <int... N>
        static void generated(int first, std::integer_sequence<int, N...>)
        {
            printf("%d ", (0 + ... + (N + first)));
        }

        template <std::size_t... N>
        static void indexed(int first, std::index_sequence<N...>)
        {
            printf("%d ", (0 + ... + (int(N) + first)));
        }

        void sequences()
        {
            generated(0, std::make_integer_sequence<int, 4>{});
            printf("\\n");
            generated(10, std::integer_sequence<int, 2, 5, 9>{});
            printf("\\n");
            indexed(1, std::make_index_sequence<3>{});
            printf("\\n");
            auto kept = std::make_integer_sequence<int, 3>{};
            generated(100, kept);
            printf("\\n");
        }
        """,
        "sequences.C",
    )
    # The four calls' sums: 0+1+2+3, then 12+15+19, then 1+2+3, then 100+101+102.
    assert capsys.readouterr().out.split() == ["6", "46", "6", "303"]


def test_a_pack_the_call_wrote_no_arguments_for_is_filled_by_the_arguments(capsys) -> None:
    """A call that writes no ``<...>`` leaves its pack to the arguments: it is not bound to
    none of them. ``f(3, std::integer_sequence<int, 7, 8>{})`` is ``N`` being ``7, 8``, and
    a call that writes a pack which the argument then contradicts is still no call."""
    run_source(
        HEADERS
        + """
        template <int... N>
        static void counted(std::integer_sequence<int, N...>)
        {
            printf("%d ", (0 + ... + N));
        }

        void packs()
        {
            counted<7, 8>(std::integer_sequence<int, 7, 8>{});
            printf("\\n");
            counted(std::integer_sequence<int, 1, 2, 3>{});
            printf("\\n");
        }
        """,
        "packs.C",
    )
    assert capsys.readouterr().out.split() == ["15", "6"]


def test_fill_n_into_a_back_inserter_appends_the_elements(capsys) -> None:
    """``std::fill_n(std::back_inserter(v), n, value)`` appends ``n`` copies of ``value``."""
    run_source(
        HEADERS
        + r"""
        void fill() {
            std::vector<int> out;
            std::fill_n(std::back_inserter(out), 3, 7);
            printf("%d %d %d %d\n", (int)out.size(), out[0], out[1], out[2]);
        }
        """,
        "fill.C",
    )
    assert capsys.readouterr().out == "3 7 7 7\n"
