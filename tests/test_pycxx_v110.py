"""Tests for pycxx v1.1.0: function macros, C3 base pruning, template methods, std::getenv."""

from __future__ import annotations

import pytest

from pycxx import run_source


def test_function_name_macros_expand_inside_functions_and_methods() -> None:
    source = r"""
    #include <string>
    struct S {
        std::string show(int x) { return std::string(__PRETTY_FUNCTION__) + "|" + __func__; }
    };
    std::string fn_macros() {
        S s;
        return s.show(1) + "|" + __FUNCTION__;
    }
    """
    out = run_source(source, "fn_macros.cxx")
    assert "S::show(int)" in out
    assert out.endswith("|show|fn_macros")


def test_redundant_ancestor_bases_build_valid_python_mro() -> None:
    source = r"""
    struct Fill { int f = 1; };
    struct Top { int t = 2; };
    struct Mid1 : public virtual Top { int m1 = 3; };
    struct Mid2 : public virtual Top { int m2 = 4; };
    struct Bottom : public Mid1, Mid2 { int b = 5; };
    struct Basement : public Fill, public Mid2, public Bottom { int z = 6; };
    int vbase() {
        Basement x;
        return x.f + x.t + x.m1 + x.m2 + x.b + x.z;
    }
    """
    assert run_source(source, "vbase.cxx") == 21


def test_member_function_template_accepts_explicit_template_arguments() -> None:
    source = r"""
    struct Box {
        int factor = 3;
        template <typename T>
        T scaled(T x) { return factor * x; }
    };
    int tmethod() {
        Box b;
        return b.scaled<int>(7) + b.scaled(2);
    }
    """
    assert run_source(source, "tmethod.cxx") == 27


def test_std_getenv_reads_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYCXX_ENV_PROBE", "found_it")
    source = r"""
    #include <cstdlib>
    #include <string>
    std::string probe_env() {
        const char* p = std::getenv("PYCXX_ENV_PROBE");
        return p ? std::string(p) : std::string("missing");
    }
    """
    assert run_source(source, "probe_env.cxx") == "found_it"
