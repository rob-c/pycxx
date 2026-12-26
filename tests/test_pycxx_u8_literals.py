"""A ``u8`` literal is its UTF-8 bytes, and these strings are one Latin-1 character per byte."""

from __future__ import annotations

from pycxx.execute import run_source


def test_a_u8_literal_carries_its_utf8_bytes(capsys) -> None:
    run_source(
        r'#include <string>' "\n"
        r'#include <iostream>' "\n"
        r'void f() { std::string s = u8"test \u0444"; '
        r'std::cout << s.length() << " " << (int)(unsigned char)s[5] << " "'
        r' << (int)(unsigned char)s[6] << std::endl; }',
        "f.C",
    )
    assert capsys.readouterr().out == "7 209 132\n"


def test_a_raw_u8_literal_carries_its_utf8_bytes_too(capsys) -> None:
    run_source(
        r'#include <string>' "\n"
        r'#include <iostream>' "\n"
        r'void f() { std::string s = u8R"(\u0444)"; '
        r'std::cout << s.length() << " " << (int)(unsigned char)s[0] << " "'
        r' << (int)(unsigned char)s[1] << std::endl; }',
        "f.C",
    )
    assert capsys.readouterr().out == "2 209 132\n"
