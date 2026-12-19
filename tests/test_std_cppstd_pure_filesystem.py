"""``std::filesystem``'s operations: made, moved, copied and listed, as the engine answers them."""

from __future__ import annotations

from pathlib import Path

from pycxx import run_source
from pycxx.std import filesystem


def test_create_directory_makes_one_and_answers_false_for_the_second(tmp_path: Path) -> None:
    made = tmp_path / "one"
    assert filesystem.create_directory(made) and made.is_dir()
    assert filesystem.create_directory(made) is False
    file = tmp_path / "file"
    file.write_text("x")
    try:
        filesystem.create_directory(file)
        raise AssertionError("a file in the place raises, as C++ throws")
    except FileExistsError:
        pass


def test_remove_all_counts_what_went_and_answers_zero_for_nothing(tmp_path: Path) -> None:
    file = tmp_path / "f"
    file.write_text("x")
    assert filesystem.remove_all(file) == 1 and not file.exists()
    nested = tmp_path / "d"
    (nested / "sub").mkdir(parents=True)
    (nested / "a").write_text("x")
    (nested / "sub" / "b").write_text("x")
    assert filesystem.remove_all(nested) == 4 and not nested.exists()
    assert filesystem.remove_all(tmp_path / "missing") == 0


def test_rename_moves_and_copy_file_copies_but_never_replaces(tmp_path: Path) -> None:
    source, moved, copied = tmp_path / "s", tmp_path / "m", tmp_path / "c"
    source.write_text("text")
    filesystem.rename(source, moved)
    assert not source.exists() and moved.read_text() == "text"
    assert filesystem.copy_file(moved, copied) and copied.read_text() == "text"
    try:
        filesystem.copy_file(moved, copied)
        raise AssertionError("a target that exists raises, as copy_options::none does")
    except FileExistsError:
        pass


def test_directory_iterator_gives_the_entries_sorted_with_their_paths(tmp_path: Path) -> None:
    (tmp_path / "b").write_text("x")
    (tmp_path / "a").write_text("x")
    entries = filesystem.directory_iterator(tmp_path)
    assert [e.path().filename().string() for e in entries] == ["a", "b"]
    assert all(e.is_regular_file() and not e.is_directory() for e in entries)


def test_the_operations_through_the_translator(tmp_path: Path, capsys) -> None:
    root = tmp_path / "p14"
    root.mkdir()
    source = r"""
    #include <filesystem>
    #include <cstdio>
    void p() {
       const char* d = "ROOT";
       bool c = std::filesystem::create_directory(d);
       printf("%d %d\n", (int)c, (int)std::filesystem::is_directory(d));
       std::filesystem::rename("FROM", "TO");
       std::filesystem::copy_file("TO", "COPY");
       printf("%d %d %d\n", (int)std::filesystem::exists("FROM"),
              (int)std::filesystem::exists("TO"), (int)std::filesystem::exists("COPY"));
       long n = (long)std::filesystem::remove_all(d);
       printf("%ld %d\n", n, (int)std::filesystem::exists(d));
    }
    """.replace("ROOT", str(root / "made")).replace("FROM", str(root / "s")) \
       .replace("TO", str(root / "t")).replace("COPY", str(root / "c"))
    (root / "s").write_text("x")
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 1\n0 1 1\n1 0\n"
