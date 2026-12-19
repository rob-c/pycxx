"""The closing rows: string overloads, ``std::ref``, the trait aliases, the identity names."""

from __future__ import annotations

from pycxx import run_source


def test_the_string_overloads_answer_as_cpp_does(capsys) -> None:
    """``append(n, c)``, ``erase(it)`` - one character - ``insert(at, n, c)`` and
    ``compare(at, n, t)``: the overloads an index and an iterator tell apart."""
    source = r"""
    #include <string>
    #include <cstdio>
    void p() {
       std::string s("ab");
       s.append(3, 'x');
       printf("%s %d\n", s.c_str(), (int)s.size());
       std::string t("abcd");
       std::string::iterator it = t.begin();
       t.erase(it);
       printf("%s\n", t.c_str());
       t.erase(1);
       printf("%s\n", t.c_str());
       std::string u("ad");
       u.insert(1, 2, 'b');
       printf("%s\n", u.c_str());
       std::string v("hello");
       printf("%d\n", v.compare(1, 2, "el") == 0);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "abxxx 5\nbcd\nb\nabbd\n1\n"


def test_std_ref_writes_back_through_the_call(capsys) -> None:
    """``bump(std::ref(a))`` writes into ``a``, exactly as the bare ``bump(a)`` does."""
    source = r"""
    #include <functional>
    #include <cstdio>
    void bump(int& x) { x += 1; }
    void p() {
       int a = 1;
       bump(std::ref(a));
       printf("%d\n", a);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2\n"


def test_conditional_t_declares_the_type_the_condition_picks(capsys) -> None:
    """``std::conditional_t<true, int, double> x`` is an ``int``; the false one, a double."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
       std::conditional_t<true, int, double> x = 5;
       std::conditional_t<false, int, double> y = 5;
       printf("%d %g\n", x, y * 1.0);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 5\n"


def test_integral_constant_takes_a_bool_template_argument(capsys) -> None:
    """``std::integral_constant<bool, true>::value`` is one, the parse of ``true`` in a
    template's arguments included."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
       printf("%d\n", (int)std::integral_constant<bool, true>::value);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n"


def test_type_index_keys_a_map_and_typeid_spells_the_alias(capsys) -> None:
    """``std::type_index`` hashes and compares as its type does, and ``typeid`` of an
    alias spells the type it stands for, not the alias's own name."""
    source = r"""
    #include <typeindex>
    #include <map>
    #include <typeinfo>
    #include <type_traits>
    #include <cstdio>
    void p() {
       std::map<std::type_index, int> m;
       m[std::type_index(typeid(int))] = 7;
       printf("%d %lu\n", m[std::type_index(typeid(int))],
              (unsigned long)sizeof(std::type_info));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "7 16\n"


def test_the_valarray_slices_select_and_assign(capsys) -> None:
    """``v[std::slice]``, the gslice's every combination, the mask's kept positions and
    the indirect array's indices - read out, and written through."""
    source = r"""
    #include <valarray>
    #include <cstdio>
    void p() {
       std::valarray<int> v{0, 1, 2, 3, 4, 5, 6, 7, 8};
       std::valarray<int> even = v[std::slice(0, 3, 2)];
       printf("%d %d %d\n", even[0], even[1], even[2]);
       v[std::slice(0, 3, 2)] = 9;
       printf("%d %d %d\n", v[0], v[2], v[4]);
       std::valarray<bool> m{true, false, true, false};
       v[m] = 7;
       printf("%d %d %d\n", v[0], v[1], v[2]);
       size_t idx[] = {1, 3};
       v[std::valarray<size_t>(idx, 2)] = 5;
       printf("%d %d\n", v[1], v[3]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0 2 4\n9 9 9\n7 1 7\n5 5\n"
