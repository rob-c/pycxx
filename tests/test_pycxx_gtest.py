"""GoogleTest programs run with the translator alone: GoogleTest is C++, not any library's."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pycxx import Unsupported, run_program
from pycxx.runtime.gtest import checks, provide, runner, state, testing
from pycxx.runtime.gtest.exceptions import CAUGHT, REFUSAL, adopt, caught, internal

#: A unit test of a class of its own, with a fixture, a parameterised test and a failure.
TESTS = r"""
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

class Counter {
public:
   void add(int n) { if (n < 0) throw std::invalid_argument("negative"); fTotal += n; }
   int total() const { return fTotal; }
private:
   int fTotal = 0;
};

class CounterTest : public ::testing::Test {
protected:
   void SetUp() override { counter.add(2); }
   Counter counter;
};

TEST(Counter, StartsAtZero) { Counter c; EXPECT_EQ(c.total(), 0); }
TEST_F(CounterTest, AddsWhatItIsGiven) { counter.add(3); ASSERT_EQ(counter.total(), 5); }
TEST(Counter, RefusesANegative) { Counter c; EXPECT_THROW(c.add(-1), std::invalid_argument); }

class Halves : public ::testing::TestWithParam<int> {};
TEST_P(Halves, AreSmaller) { EXPECT_LT(GetParam() / 2, GetParam()); }
INSTANTIATE_TEST_SUITE_P(Some, Halves, ::testing::Values(2, 4, 8));
"""


def _written(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_googletest_program_runs_its_tests_and_passes(tmp_path, capsys) -> None:
    path = _written(tmp_path, "counter_test.cxx", TESTS)
    assert run_program([path], use_cache=False) == 0
    out = capsys.readouterr().out
    assert "[==========] 6 tests from 3 test suites ran." in out
    assert "[  PASSED  ] 6 tests." in out


def test_a_failing_expectation_fails_the_program(tmp_path, capsys) -> None:
    source = "#include <gtest/gtest.h>\nTEST(Sums, AreWrong) { EXPECT_EQ(1 + 1, 3); }\n"
    assert run_program([_written(tmp_path, "wrong.cxx", source)], use_cache=False) == 1
    assert "[  FAILED  ] Sums.AreWrong" in capsys.readouterr().out


def test_a_part_of_googletest_the_runtime_lacks_is_refused_by_name() -> None:
    REFUSAL.clear()  # as no host has adopted a refusal of its own; the fixture puts it back
    with pytest.raises(Unsupported, match=r"^testing::Mock is a part of GoogleTest"):
        testing.Mock  # noqa: B018
    assert internal(Unsupported("gap")) and not internal(ValueError("v"))


def test_a_failure_prints_when_the_check_that_follows_it_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GoogleTest prints a failure when the statement that made it ends, so the next check
    prints it - even a check that holds, which is what a check answering at once must not
    skip. A loop's assertion takes that path at every entry of it."""
    saved = state.STATE.result, state.STATE.pending
    try:
        state.STATE.result = state.Result("Sums", "AreWrong")
        assert checks.IsTrue(False, "c", "/x.cxx", 7, False) is False
        assert capsys.readouterr().out == ""
        assert checks.IsTrue(True, "c", "/x.cxx", 8, False) is True
        printed = capsys.readouterr().out
        assert "/x.cxx:7: Failure" in printed
        assert "Value of: c" in printed
    finally:
        state.STATE.result, state.STATE.pending = saved


def test_a_check_of_a_numpy_bool_prints_the_note_before_it_too(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A check's value need not be Python's ``True``: a decoded comparison is a NumPy
    ``bool_``, and the note before it is printed by the check either way."""
    saved = state.STATE.result, state.STATE.pending
    try:
        state.STATE.result = state.Result("Sums", "AreWrong")
        assert checks.IsTrue(False, "c", "/x.cxx", 7, False) is False
        assert checks.IsTrue(np.bool_(True), "c", "/x.cxx", 8, False) is True
        assert "/x.cxx:7: Failure" in capsys.readouterr().out
    finally:
        state.STATE.result, state.STATE.pending = saved


def test_a_host_adopts_its_own_exceptions_once_each() -> None:
    class Gap(Exception):
        pass

    class Failure(Exception):
        pass

    REFUSAL.clear()  # the fixture puts back what a host adopted before
    for _ in range(2):
        adopt(gaps=(Gap,), errors=(Failure,), caught={"lib::Error": "library"}, refused=Gap)
    assert REFUSAL == [Gap] and CAUGHT["lib::Error"] == "library"
    assert internal(Gap()) and caught(Failure(), "const lib::Error &")
    assert caught(RuntimeError(), "std::runtime_error") and not caught(Gap(), "std::runtime_error")
    with pytest.raises(Gap):
        testing.Mock  # noqa: B018
    adopt()


def test_a_host_adds_its_own_checks_and_what_ends_with_each_test(tmp_path, capsys) -> None:
    ended = []
    provide({"Remember": ended.append})
    runner.AFTER_TEST.append(lambda: ended.append("ended"))
    source = ("#include <gtest/gtest.h>\n"
              "TEST(Host, Checks) { ::testing::internal::Remember(1); }\n")  # fmt: skip
    assert run_program([_written(tmp_path, "host.cxx", source)], use_cache=False) == 0
    assert ended == [1, "ended"]


#: A typed test: one body, run for each type of its suite's list, its fixture a template.
TYPED = r"""
#include <gtest/gtest.h>
#include <cstddef>

#ifndef TYPED_TEST_SUITE
#define TYPED_TEST_SUITE TYPED_TEST_CASE
#endif

template <typename T>
class Sized : public testing::Test {
protected:
   T fZero = T();
   static constexpr std::size_t kBytes = sizeof(T);
};

using SizedTypes = testing::Types<char, short, double>;
TYPED_TEST_SUITE(Sized, SizedTypes);

TYPED_TEST(Sized, HalvesLikeItsType)
{
   TypeParam a = 7;
   EXPECT_EQ(a / 2, TypeParam(7) / TypeParam(2));
   EXPECT_EQ(this->fZero, 0);
}

TYPED_TEST(Sized, KnowsItsSize)
{
   static constexpr std::size_t kSeen = sizeof(TypeParam);
   EXPECT_EQ(kSeen, TestFixture::kBytes);
   EXPECT_LE(sizeof(TypeParam), 2u);
}
"""


def test_a_typed_test_runs_once_for_each_type_of_its_list(tmp_path, capsys) -> None:
    assert run_program([_written(tmp_path, "typed_test.cxx", TYPED)], use_cache=False) == 1
    out = capsys.readouterr().out
    assert "[==========] 6 tests from 3 test suites ran." in out
    assert "[       OK ] Sized/1.KnowsItsSize" in out
    assert "[  FAILED  ] Sized/2.KnowsItsSize" in out and "[  PASSED  ] 5 tests." in out


def test_a_typed_test_suite_runs_for_the_types_it_is_instantiated_with(tmp_path, capsys) -> None:
    source = r"""
    #include <gtest/gtest.h>
    template <typename T> class Pair_Of : public testing::Test {};
    TYPED_TEST_SUITE_P(Pair_Of);
    TYPED_TEST_P(Pair_Of, Adds_Up) { TypeParam a = 3; EXPECT_EQ(a + a, TypeParam(6)); }
    TYPED_TEST_P(Pair_Of, Halves) { EXPECT_EQ(TypeParam(3) / 2, TypeParam(1.5)); }
    REGISTER_TYPED_TEST_SUITE_P(Pair_Of, Adds_Up, Halves);
    typedef testing::Types<int, double> Numbers;
    INSTANTIATE_TYPED_TEST_SUITE_P(My, Pair_Of, Numbers);
    """
    assert run_program([_written(tmp_path, "suite_test.cxx", source)], use_cache=False) == 0
    out = capsys.readouterr().out
    assert "[       OK ] My/Pair_Of/0.Adds_Up" in out and "[       OK ] My/Pair_Of/1.Halves" in out
    assert "[  PASSED  ] 4 tests." in out


#: A typed test whose body reaches a static member through an alias of its fixture's - the
#: ``TestFixture::Helper_t::kColumnType`` of a test that is run for each of its parameters.
CHAINED = r"""
#include <gtest/gtest.h>

template <typename PodT, int ColumnT>
struct Helper {
   using Pod_t = PodT;
   static constexpr int kColumnType = ColumnT;
};

template <typename HelperT>
class Packing : public testing::Test {
public:
   using Helper_t = HelperT;
};

using PackingTypes = testing::Types<Helper<double, 20>, Helper<float, 16>>;
TYPED_TEST_SUITE(Packing, PackingTypes);

TYPED_TEST(Packing, Splits)
{
   EXPECT_EQ(
      TestFixture::Helper_t::kColumnType, 12 + sizeof(typename TestFixture::Helper_t::Pod_t));
}
"""


def test_a_static_member_is_reached_through_an_alias_of_the_fixture(tmp_path, capsys) -> None:
    assert run_program([_written(tmp_path, "chained_test.cxx", CHAINED)], use_cache=False) == 0
    out = capsys.readouterr().out
    assert "[       OK ] Packing/0.Splits" in out and "[       OK ] Packing/1.Splits" in out
    assert "[  PASSED  ] 2 tests." in out


#: A typed test that reads a fixture's data member through an alias of the fixture.
FIELD = r"""
#include <gtest/gtest.h>

template <typename T>
class Boxed : public testing::Test {
protected:
   T fNumber = T(4);
};

using BoxedTypes = testing::Types<int, long>;
TYPED_TEST_SUITE(Boxed, BoxedTypes);

TYPED_TEST(Boxed, ReadsItsField)
{
   TestFixture::fNumber += 1;
   EXPECT_EQ(TestFixture::fNumber, 5);
}
"""


def test_a_typed_test_reads_a_fixture_field_through_its_alias(tmp_path, capsys) -> None:
    assert run_program([_written(tmp_path, "field_test.cxx", FIELD)], use_cache=False) == 0
    out = capsys.readouterr().out
    assert "[       OK ] Boxed/0.ReadsItsField" in out
    assert "[       OK ] Boxed/1.ReadsItsField" in out


def test_unordered_elements_are_matches_the_elements_in_any_order() -> None:
    from pycxx.runtime.gtest.matchers import UnorderedElementsAre

    rule = UnorderedElementsAre(1, 2, 3)
    assert rule.matches([3, 1, 2]) and rule.matches([1, 2, 3])
    assert not rule.matches([1, 2])  # one matcher with no element to pair with
    assert not rule.matches([1, 2, 4]) and not rule.matches([1, 2, 3, 3])
    assert rule.describe() == (
        "has 3 elements and there exists some permutation of them that:\n"
        "  - is equal to 1\n  - is equal to 2\n  - is equal to 3"
    )
    one = UnorderedElementsAre(7)
    assert one.describe() == "has 1 element that is equal to 7"
    assert UnorderedElementsAre().describe() == "is empty"
    assert UnorderedElementsAre().matches([])


#: An unordered container of enumerators, compared with the matchers gmock names them by.
UNORDERED = r"""
#include <gtest/gtest.h>
#include <algorithm>
#include <string>
#include <unordered_set>

enum class Kind { kSplitInt64, kSplitReal32, kSplitIndex64 };

TEST(Unordered, TypesInAnyOrder)
{
   std::unordered_set<Kind> types{Kind::kSplitInt64, Kind::kSplitReal32, Kind::kSplitIndex64};
   EXPECT_THAT(types, testing::UnorderedElementsAre(Kind::kSplitInt64, Kind::kSplitReal32,
                                                    Kind::kSplitIndex64));
}

TEST(Unordered, WhitespaceStripped)
{
   std::string text = " Split Int64 | 3 ";
   std::string type = text.substr(0, text.find('|'));
   type.erase(remove_if(type.begin(), type.end(), isspace), type.end());
   EXPECT_EQ("SplitInt64", type);
}
"""


def test_a_program_compares_an_unordered_container_of_enumerators_with_matchers(
    tmp_path, capsys
) -> None:
    assert run_program([_written(tmp_path, "unordered_test.cxx", UNORDERED)], use_cache=False) == 0
    assert "[  PASSED  ] 2 tests." in capsys.readouterr().out


#: gmock's ``ThrowsMessage<T>(matcher)``: what a callable throws, and the text it throws with.
THROWS_MESSAGE = r"""
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

static void refuse(int n)
{
   if (n < 0)
      throw std::invalid_argument("negative is not allowed");
}

TEST(Throws, TheMessageItThrowsWith)
{
   using ::testing::HasSubstr;
   using ::testing::ThrowsMessage;
   EXPECT_THAT([]() { refuse(-1); }, ThrowsMessage<std::invalid_argument>(HasSubstr("negative")));
}

TEST(Throws, AMessageItDoesNotThrowWith)
{
   using ::testing::HasSubstr;
   using ::testing::ThrowsMessage;
   EXPECT_THAT([]() { refuse(-1); }, ThrowsMessage<std::invalid_argument>(HasSubstr("too wide")));
}

TEST(Throws, AnotherTypeThanItThrows)
{
   using ::testing::HasSubstr;
   using ::testing::ThrowsMessage;
   EXPECT_THAT([]() { refuse(-1); }, ThrowsMessage<std::out_of_range>(HasSubstr("negative")));
}

TEST(Throws, NothingAtAll)
{
   using ::testing::HasSubstr;
   using ::testing::ThrowsMessage;
   EXPECT_THAT([]() { refuse(1); }, ThrowsMessage<std::invalid_argument>(HasSubstr("negative")));
}
"""


def test_a_matcher_reads_the_message_of_the_exception_a_callable_throws(
    tmp_path, capsys
) -> None:
    assert run_program([_written(tmp_path, "throws.cxx", THROWS_MESSAGE)], use_cache=False) == 1
    out = capsys.readouterr().out
    assert "[       OK ] Throws.TheMessageItThrowsWith" in out
    assert "Expected: throws an exception of type std::invalid_argument whose message " \
        'has substring "too wide"' in out
    assert '  Actual: it throws an exception whose message is "negative is not allowed".' in out
    assert "Expected: throws an exception of type std::out_of_range whose message " \
        'has substring "negative"' in out
    assert '  Actual: it throws ValueError with description "negative is not allowed".' in out
    assert "  Actual: it throws nothing." in out
    assert "[  PASSED  ] 1 test." in out
