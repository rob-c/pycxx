"""The two ways a declaration names a type or a template without spelling it out.

``typedef const Base* init_func_t();`` names a *function type*: the ``(`` belongs to the
type, not to a declaration of a variable called ``init_func_t``, and ``init_func_t*`` is
therefore a pointer to a function. And a ``friend`` inside a class template names the
namespace-scope template for its own arguments - ``operator< <T>`` with them written,
``operator + <>`` with the class's own implied - where the ``<`` is not the operator's.

Both were refused as a declaration that had lost its ``;``, which is what ROOT's own
headers (``staticinit/ROOT-7775``, ``dict/algebra3``) are written with.
"""

from __future__ import annotations

import pytest

from pycxx import run_source


def printed(source: str, capsys: pytest.CaptureFixture[str]) -> str:
    run_source(source, "aliases.C")
    return capsys.readouterr().out


def test_a_typedef_of_a_function_type_names_a_pointer_that_calls_its_function(
    capsys,
) -> None:
    """``init_func_t* f = three`` is a pointer to ``three``, so ``f()`` is the call - and
    the typedef's own ``()`` is the parameters of the type, not of a variable."""
    source = """
    struct Holder {
        typedef int init_func_t();
    };

    int three() { return 3; }

    void aliases() {
        Holder::init_func_t* f = three;
        std::cout << f() << std::endl;
    }
    """
    assert printed(source, capsys) == "3\n"


def test_a_friend_naming_a_template_operator_reads_the_arguments_it_writes(
    capsys,
) -> None:
    """``friend bool operator< <T>(...)``: the first ``<`` is the operator's name and the
    second opens the template arguments, so the friend is a declaration of the template
    the class compares through rather than one that never ends."""
    source = """
    template <class T> class Box {
    public:
        Box(T v) : fValue(v) {}
        T fValue;
        friend bool operator< <T>(const Box<T>& a, const Box<T>& b);
    };

    template <class T> bool operator< (const Box<T>& a, const Box<T>& b) {
        return a.fValue < b.fValue;
    }

    void aliases() {
        Box<int> small(1);
        Box<int> large(2);
        std::cout << (small < large) << std::endl;
    }
    """
    assert printed(source, capsys) == "1\n"


def test_a_friend_naming_the_operator_for_its_own_arguments_reads_the_empty_angles(
    capsys,
) -> None:
    """``friend bool operator == <> (...)`` names the namespace-scope template with the
    class's own arguments implied: an empty ``<>``, which is neither a comparison with
    nothing nor the start of one."""
    source = """
    template <class T> class Box {
    public:
        Box(T v) : fValue(v) {}
        T fValue;
        friend bool operator == <> (const Box& a, const Box& b);
    };

    template <class T> bool operator == (const Box<T>& a, const Box<T>& b) {
        return a.fValue == b.fValue;
    }

    void aliases() {
        Box<int> one(2);
        Box<int> two(2);
        std::cout << (one == two) << std::endl;
    }
    """
    assert printed(source, capsys) == "1\n"
