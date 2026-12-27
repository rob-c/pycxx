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


def test_a_failed_extraction_stores_zero_and_sets_failbit_without_the_eof_bit(capsys) -> None:
    """``is >> v`` of text that is not a number stores the zero C++11 says and fails the
    stream - without the eof bit, which the reference machine's library leaves down
    because the read never reached the end of the text, and bad() with it."""
    source = r"""
    #include <sstream>
    void failed() {
       std::istringstream is("abc");
       int v = 99;
       is >> v;
       printf("v=%d fail=%d state=%d eof=%d bad=%d\n", v, (int)is.fail(),
              (int)(is.rdstate() == std::ios_base::failbit), (int)is.eof(), (int)is.bad());
    }
    """
    run_source(source, "failed.C")
    assert capsys.readouterr().out == "v=0 fail=1 state=1 eof=0 bad=0\n"


def test_the_eof_bit_follows_the_last_extraction_and_a_later_read_stores_nothing(capsys) -> None:
    """``is >> a >> b >> c`` off the end of the text sets eofbit and not failbit - the
    read took its characters first - and a read through a stream already at its end
    stores nothing at all, as C++'s sentry fails before the extraction runs."""
    source = r"""
    #include <sstream>
    void ended() {
       std::istringstream is("1 2 3");
       int a, b, c;
       is >> a >> b >> c;
       printf("eof=%d fail=%d\n", (int)is.eof(), (int)is.fail());
       int d = 7;
       is >> d;
       printf("d=%d eof=%d fail=%d\n", d, (int)is.eof(), (int)is.fail());
    }
    """
    run_source(source, "ended.C")
    assert capsys.readouterr().out == "eof=1 fail=0\nd=7 eof=1 fail=1\n"


def test_a_file_that_cannot_open_leaves_failbit_without_the_eof_bit(capsys) -> None:
    """``std::ifstream in("no such path")`` fails the open with failbit alone - the end
    of nothing was never reached - so a getline through it reads no line and answers
    the stream's falsity, which the free ``std::getline`` gives back."""
    source = r"""
    #include <fstream>
    #include <string>
    void missing() {
       std::ifstream in("/no-such-dir-at-all/none.txt");
       std::string line;
       bool ok = static_cast<bool>(std::getline(in, line));
       printf("%s line=<%s>\n", ok ? "got" : "none", line.c_str());
       printf("%d %d\n", (int)in.eof(), (int)in.fail());
    }
    """
    run_source(source, "missing.C")
    assert capsys.readouterr().out == "none line=<>\n0 1\n"


def test_an_ofstream_that_cannot_open_answers_failbit_and_no_truth(capsys) -> None:
    """``std::ofstream f("/no-such-dir/out.txt")`` is closed, failed and false - the
    state C++'s own open failure leaves, which ``rdstate()`` reads back as the fail
    bit and ``if (!f)`` asks of one."""
    source = r"""
    #include <fstream>
    void refused() {
       std::ofstream f("/no-such-dir-at-all/out.txt");
       printf("%s %s\n", f.is_open() ? "open" : "closed", f.fail() ? "fail" : "good");
       printf("%d %d %d\n", (int)f.rdstate(), (int)f.bad(), (int)f.good());
       if (!f) printf("bad\n"); else printf("good\n");
    }
    """
    run_source(source, "refused.C")
    assert capsys.readouterr().out == "closed fail\n4 0 0\nbad\n"


def test_bad_stays_down_on_both_kinds_of_reading_stream(capsys) -> None:
    """``bad()`` is the bit a broken device raises, which neither a file read as one
    text nor a string held in one place can - the state the reference machine's
    library answers on both, whatever else has happened to them."""
    source = r"""
    #include <fstream>
    #include <sstream>
    void unbroken() {
       std::ifstream in("/no-such-dir-at-all/none.txt");
       printf("file=%d\n", (int)in.bad());
       std::istringstream is("abc");
       int v = 99;
       is >> v;
       printf("string=%d\n", (int)is.bad());
    }
    """
    run_source(source, "unbroken.C")
    assert capsys.readouterr().out == "file=0\nstring=0\n"


def test_openmode_values_combine_with_or_as_one_mask(tmp_path, capsys) -> None:
    """``std::ios::in | std::ios::out`` is one openmode value, as C++'s bitmask type
    builds - the mode a ``std::fstream`` is handed, which it reads as one."""
    (tmp_path / "w1.txt").write_text("alpha\nbeta\n")
    source = r"""
    #include <fstream>
    void mode() {
       std::ios::openmode m = std::ios::in | std::ios::out;
       printf("mode-ok\n");
       std::fstream f("__PATH__", std::ios::in | std::ios::out);
       printf("%s\n", f.is_open() ? "open" : "closed");
    }
    """.replace("__PATH__", str(tmp_path / "w1.txt"))
    run_source(source, "mode.C")
    assert capsys.readouterr().out == "mode-ok\nopen\n"


def test_a_fstream_opens_closes_and_reads_its_file(tmp_path, capsys) -> None:
    """``std::fstream f; f.open(path, std::ios::in)`` opens, reads a line where the
    file is, and ``close()`` answers closed - the open and the state a default-made
    fstream keeps, which a program that reopens one relies on."""
    (tmp_path / "w1.txt").write_text("alpha\nbeta\n")
    source = r"""
    #include <fstream>
    #include <string>
    void reopen() {
       std::fstream f;
       f.open("__PATH__", std::ios::in);
       printf("%s\n", f.is_open() ? "open" : "closed");
       std::string line;
       std::getline(f, line);
       printf("%s\n", line.c_str());
       f.close();
       printf("%s\n", f.is_open() ? "open" : "closed");
    }
    """.replace("__PATH__", str(tmp_path / "w1.txt"))
    run_source(source, "reopen.C")
    assert capsys.readouterr().out == "open\nalpha\nclosed\n"


def test_a_fstream_writes_where_reading_left_its_one_position(tmp_path, capsys) -> None:
    """``std::fstream`` keeps one position: ``<<`` after a ``getline`` writes at the
    place reading stopped, which a reader of the file sees - measured of the machine's
    libc++, whose buffer writes the ``XY`` past the read line and not over the file."""
    path = tmp_path / "io.txt"
    source = r"""
    #include <fstream>
    #include <string>
    void both() {
       { std::ofstream f("__PATH__"); f << "abcdef" << std::endl; }
       std::fstream f("__PATH__", std::ios::in | std::ios::out);
       std::string line;
       std::getline(f, line);
       printf("%s\n", line.c_str());
       f << "XY" << std::endl;
       f.close();
       std::ifstream chk("__PATH__");
       std::getline(chk, line);
       printf("%s\n", line.c_str());
    }
    """.replace("__PATH__", str(path))
    run_source(source, "both.C")
    assert capsys.readouterr().out == "abcdef\nabcdef\n"
    assert path.read_text() == "abcdef\nXY\n"


def test_uppercase_capitals_the_digits_and_the_float_letters_and_nothing_else(capsys) -> None:
    """``std::uppercase`` capitals the hexadecimal digits and the letters of a
    floating form - and neither the words ``boolalpha`` writes nor any string, as the
    reference machine's library prints them - and ``nouppercase`` takes it back."""
    source = r"""
    #include <sstream>
    void capitals() {
       std::ostringstream o;
       o << std::uppercase << std::hex << 255 << " " << 1.5e100 << " "
         << std::string("mixed Case") << " " << std::boolalpha << true << " " << std::oct << 9;
       printf("%s\n", o.str().c_str());
       std::ostringstream p;
       p << std::uppercase << std::hex << 255;
       p << std::nouppercase << 255;
       printf("%s\n", p.str().c_str());
    }
    """
    run_source(source, "capitals.C")
    assert capsys.readouterr().out == "FF 1.5E+100 mixed Case true 11\nFFff\n"


def test_quoted_round_trips_its_quotes_and_escapes(capsys) -> None:
    """``<< std::quoted(s)`` writes the text inside its delimiters with every delimiter
    and escape escaped, and ``>> std::quoted(s)`` takes that form back off - the
    round trip a value written to a stream and read back relies on."""
    source = r"""
    #include <sstream>
    #include <iomanip>
    void quotes() {
       std::ostringstream o;
       o << std::quoted(std::string("he said \"hi\""));
       printf("%s\n", o.str().c_str());
       std::istringstream in("\"hello world\"");
       std::string s;
       in >> std::quoted(s);
       printf("%s %d\n", s.c_str(), (int)in.fail());
    }
    """
    run_source(source, "quotes.C")
    assert capsys.readouterr().out == "\"he said \\\"hi\\\"\"\nhello world 0\n"


def test_setf_without_a_mask_leaves_the_base_decimal(capsys) -> None:
    """``o.setf(std::ios_base::hex)`` with no mask sets the bit beside ``dec`` and not
    in place of it, and C++'s number writer, asked for a basefield holding two bits,
    writes neither - the decimal the reference machine's library prints."""
    source = r"""
    #include <sstream>
    void plain() {
       std::ostringstream o;
       o.setf(std::ios_base::hex);
       o << 255;
       printf("%s\n", o.str().c_str());
    }
    """
    run_source(source, "plain.C")
    assert capsys.readouterr().out == "255\n"


def test_std_ws_skips_the_leading_blanks_without_failing_the_stream(capsys) -> None:
    """``in >> std::ws >> s`` reads the word past the blanks, and the sentry's
    whitespace skip is not a read that fails - the stream stays good, where an
    extraction that ran out of text would have set the fail bit."""
    source = r"""
    #include <sstream>
    #include <string>
    void blanks() {
       std::istringstream in("   hello");
       std::string s;
       in >> std::ws >> s;
       printf("%s %d\n", s.c_str(), (int)in.fail());
    }
    """
    run_source(source, "blanks.C")
    assert capsys.readouterr().out == "hello 0\n"


def test_a_stringstream_reads_back_what_it_wrote(capsys) -> None:
    """``std::stringstream`` is both directions of one buffer: ``>>`` reads what ``<<``
    wrote, ``str(text)`` begins the buffer again, and ``seekg(0)`` rewinds the reading
    position over what is already there - the three ways a program goes back over it."""
    source = r"""
    #include <sstream>
    #include <string>
    void bothways() {
       std::stringstream ss;
       ss << "17 half";
       int a; std::string b;
       ss >> a >> b;
       printf("%d,%s\n", a, b.c_str());
       std::stringstream st;
       st.str("5 6");
       int x, y;
       st >> x >> y;
       printf("%d\n", x + y);
       std::stringstream su;
       su << "xyz";
       su.seekg(0);
       std::string s;
       su >> s;
       printf("%s\n", s.c_str());
    }
    """
    run_source(source, "bothways.C")
    assert capsys.readouterr().out == "17,half\n11\nxyz\n"


def test_member_getline_writes_the_line_into_the_char_buffer() -> None:
    """``in.getline(buf, n)`` writes the line into the memory ``char buf[n]`` is - the
    buffer the ROOT dialect's buffer methods make of the array, with the NUL that ends
    a C string behind it - and a second call reads the second line, as the member's
    own position moves."""
    from pycxx.std.istreams import istringstream
    from pycxx.std.objects import array

    stream = istringstream("alpha\nbeta\n")
    first, second = array("char", 80), array("char", 80)
    assert stream.getline(first, 80) is stream and str(first) == "alpha"
    assert stream.getline(second, 80) is stream and str(second) == "beta"
    assert first[5] == 0  # the NUL that ends the C string, one behind its letters
    assert not stream.fail() and not stream.eof()  # the last delimiter was found, not the end


def test_a_buffer_class_in_the_dialect_extracts_through_its_target() -> None:
    """``b >> p`` on a dialect's buffer class is an extraction: it fills ``p`` and a
    global target is rebound rather than assigned as a local."""
    from dataclasses import replace

    from pycxx import Dialect, translate

    dialect = replace(Dialect(), extracting_classes=frozenset({"LabBuf"}))
    source = "struct LabBuf {};\nint p = 0;\nvoid f() { LabBuf b; b >> p; }\n"
    made = translate(source, "buffer.C", dialect)
    assert "global p\n" in made
    assert "p = extracted(b, p, 'int')" in made
