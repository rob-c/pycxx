"""``std::valarray``: the numeric arrays, and the reference tuple written through."""

from __future__ import annotations

from pycxx import run_source


def test_a_valarray_is_built_from_a_braced_list_and_indexed(capsys) -> None:
    """``std::valarray<int> v{1, 2, 3}`` holds its three values, read by index."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> v{1, 2, 3};
       printf("%d %d %d %d\n", v[0], v[1], v[2], (int)v.size());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2 3 3\n"


def test_a_valarray_built_from_a_count_holds_that_many_zeroes(capsys) -> None:
    """``std::valarray<double> v(4)`` is four values of the kind's zero."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<double> v(4);
       printf("%g %g %d\n", v[0], v[3], (int)v.size());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0 0 4\n"


def test_valarray_arithmetic_is_element_wise(capsys) -> None:
    """``a + b`` and ``a * b`` of two valarrays are the element-wise answers."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> a{1, 2, 3};
       std::valarray<int> b{4, 5, 6};
       std::valarray<int> c = a + b;
       std::valarray<int> d = a * b;
       std::valarray<int> e = a * 2;
       printf("%d %d %d %d %d %d %d\n", c[0], c[1], c[2], d[0], d[1], d[2], e[2]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 7 9 4 10 18 6\n"


def test_a_scalar_takes_the_valarray_as_its_other_side(capsys) -> None:
    """``2 - v`` and ``2 / v`` answer the scalar first, as the reflected operators do."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> v{5, 10};
       std::valarray<int> a = 2 - v;
       std::valarray<double> b = 20 / v;
       printf("%d %d %g %g\n", a[0], a[1], b[0], b[1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "-3 -8 4 2\n"


def test_a_valarray_sums_its_values(capsys) -> None:
    """``v.sum()`` is the total of the values the array holds."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> v{1, 2, 3};
       printf("%d\n", v.sum());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "6\n"


def test_apply_answers_a_new_valarray_of_the_function_of_each(capsys) -> None:
    """``v.apply(f)`` is a new valarray - the original unchanged, as C++'s does."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> v{1, 2, 3};
       std::valarray<int> w = v.apply([](int x) { return x * x; });
       printf("%d %d %d %d\n", w[0], w[1], w[2], v[0]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 4 9 1\n"


def test_a_forward_as_tuple_stored_writes_back_through_std_get(capsys) -> None:
    """``auto t = std::forward_as_tuple(x, d); std::get<0>(t) = 9;`` writes into the
    names the tuple was made of - the reference tuple C++ keeps."""
    source = r"""
    #include <tuple>
    #include <cstdio>
    void p() {
       int x = 5;
       double d = 2.5;
       auto t = std::forward_as_tuple(x, d);
       std::get<0>(t) = 9;
       printf("%d %g %g\n", x, std::get<1>(t), d);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "9 2.5 2.5\n"
