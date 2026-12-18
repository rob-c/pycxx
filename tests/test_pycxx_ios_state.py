"""``std::ios_base``'s names and the stream state they set, as translated C++ asks for them."""

from __future__ import annotations

from pycxx import run_source


def test_setstate_and_rdstate_through_the_translator(capsys) -> None:
    """``in.setstate(std::ios_base::failbit)`` fails the stream, and ``rdstate()`` reads
    back the same bit - the shape ``roottest``'s macros and ``tSemaphore.C`` use."""
    source = r"""
    #include <sstream>
    void state() {
       std::istringstream in("1");
       printf("%d\n", (int)in.good());
       in.setstate(std::ios_base::failbit);
       printf("%d %d\n", (int)in.fail(), (int)(in.rdstate() == std::ios_base::failbit));
       in.clear();
       printf("%d\n", (int)(in.rdstate() == std::ios_base::goodbit));
    }
    """
    run_source(source, "state.C")
    assert capsys.readouterr().out == "1\n1 1\n1\n"


def test_the_format_flag_names_resolve_to_one_value_each(capsys) -> None:
    """``std::ios_base::hex`` answers, and the mask is its members' bits - what
    ``ostr.setf(ios_base::hex)`` hands the stream, as ``cmspb_orig.C`` writes it."""
    source = r"""
    #include <ios>
    void flags() {
       std::ios_base::fmtflags f = std::ios_base::hex;
       printf("%d %d\n", (int)(f == std::ios_base::hex),
              (int)(std::ios_base::basefield
                    == (std::ios_base::dec | std::ios_base::oct | std::ios_base::hex)));
    }
    """
    run_source(source, "flags.C")
    assert capsys.readouterr().out == "1 1\n"


def test_setf_and_unsetf_change_the_base_the_stream_writes(capsys) -> None:
    """``ostr.unsetf(dec); ostr.setf(hex)`` writes hexadecimal, exactly as
    ``cmspb_orig.C`` changes a number's base - and what a stream's own
    ``setf`` answers is the flags it replaced, which C++ gives back."""
    source = r"""
    #include <sstream>
    void base() {
       std::ostringstream o;
       o << 255 << " ";
       o.unsetf(std::ios_base::dec);
       o.setf(std::ios_base::hex);
       o << 255 << " ";
       o.unsetf(std::ios_base::hex);
       o.setf(std::ios_base::oct);
       o << 255;
       printf("%s\n", o.str().c_str());
       std::ostringstream p;
       std::ios_base::fmtflags was = p.setf(std::ios_base::hex);
       printf("%d\n", (int)((was & std::ios_base::basefield) == std::ios_base::dec));
    }
    """
    run_source(source, "base.C")
    assert capsys.readouterr().out == "255 ff 377\n1\n"
