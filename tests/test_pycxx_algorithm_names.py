"""The algorithm names the call emitter writes: the quantifiers, bounds, compactions."""

from __future__ import annotations

from pycxx import run_source


def test_the_quantifiers_ask_one_question_of_a_range(capsys) -> None:
    source = r"""
    #include <algorithm>
    #include <vector>
    #include <cstdio>
    void p() {
       std::vector<int> v{2, 4, 6};
       printf("%d %d %d\n",
              (int)std::all_of(v.begin(), v.end(), [](int x) { return x % 2 == 0; }),
              (int)std::any_of(v.begin(), v.end(), [](int x) { return x == 4; }),
              (int)std::none_of(v.begin(), v.end(), [](int x) { return x > 6; }));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 1 1\n"


def test_the_binary_bounds_and_the_search_of_a_sorted_range(capsys) -> None:
    """``lower_bound``/``upper_bound`` answer the index ``find_range`` answers, of C++'s
    iterators; ``binary_search`` answers the question C++ does."""
    source = r"""
    #include <algorithm>
    #include <vector>
    #include <cstdio>
    void p() {
       std::vector<int> v{1, 3, 5, 7};
       printf("%d %d %d\n", v[std::lower_bound(v.begin(), v.end(), 5)],
              v[std::upper_bound(v.begin(), v.end(), 5)],
              (int)std::binary_search(v.begin(), v.end(), 5));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 7 1\n"


def test_remove_and_unique_compact_in_place_and_answer_the_new_length(capsys) -> None:
    source = r"""
    #include <algorithm>
    #include <vector>
    #include <cstdio>
    void p() {
       std::vector<int> v{1, 2, 1, 3, 1};
       int kept = std::remove(v.begin(), v.end(), 1);
       printf("%d %d %d\n", kept, v[0], v[1]);
       std::vector<int> w{1, 1, 2, 2, 3};
       int n = std::unique(w.begin(), w.end());
       printf("%d %d %d\n", n, w[0], w[1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2 2 3\n3 1 2\n"


def test_clamp_answers_the_nearer_bound(capsys) -> None:
    source = r"""
    #include <algorithm>
    #include <cstdio>
    void p() {
       printf("%d %d %d\n", std::clamp(5, 1, 10), std::clamp(0, 1, 10), std::clamp(12, 1, 10));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 1 10\n"


def test_std_remove_of_one_argument_still_removes_a_file(capsys, tmp_path, monkeypatch) -> None:
    """``std::remove(path)`` is <cstdio>'s, untouched by the algorithm of the same name."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "gone.txt"
    target.write_text("x")
    source = r"""
    #include <cstdio>
    void p() { printf("%d\n", std::remove("gone.txt")); }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0\n"
    assert not target.exists()


def test_next_and_prev_step_a_containers_iterator(capsys) -> None:
    """``std::next(v.begin(), n)`` and ``std::prev(v.end())`` step the iterator the
    runtime walks; the array-pointer form is the iterator-results design item."""
    source = r"""
    #include <iterator>
    #include <vector>
    #include <cstdio>
    void p() {
       std::vector<int> v{1, 2, 3};
       printf("%d %d %d\n", *std::next(v.begin()), *std::next(v.begin(), 2),
              *std::prev(v.end()));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2 3 3\n"


def test_the_distance_of_a_range_that_only_walks_counts_its_steps(capsys) -> None:
    """``std::distance(v.begin(), v.end())`` is the container's length where it has one, and
    the count of a walk where it does not - ROOT 7's own range objects only step forward,
    and their test suite asks for the distance of the full range of a histogram's axes."""
    source = r"""
    #include <iterator>
    #include <vector>
    #include <cstdio>
    void p() {
       std::vector<int> v{1, 2, 3, 4};
       printf("%d %d\n", (int)std::distance(v.begin(), v.end()),
              (int)std::distance(v.begin() + 1, v.end()));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "4 3\n"


def test_the_distance_of_a_range_object_is_the_walk_over_it() -> None:
    """A range object with no length to subtract - only ``__iter__`` - is walked, as C++
    steps the iterator it cannot subtract."""
    from pycxx.std.objects import distance_range, range_length

    class Walked:
        def __init__(self, count: int) -> None:
            self._count = count

        def __iter__(self):
            return iter(range(self._count))

    assert range_length(Walked(5)) == 5
    assert distance_range(Walked(5), 0, None) == 5
    assert distance_range([1, 2, 3], 1, 3) == 2


def test_the_runtime_exports_every_name_the_standard_objects_export() -> None:
    """A name the standard library's own objects offer is a name the runtime a translation runs
    in offers too, so old pickles of it - and every emitter call - find it either way."""
    from pycxx.runtime import objects as runtime
    from pycxx.std import objects as standard

    missing = [name for name in standard.__all__ if not hasattr(runtime, name)]
    assert missing == []
