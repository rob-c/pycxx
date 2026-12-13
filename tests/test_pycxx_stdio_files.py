"""C's ``remove`` and ``rename``, as ``<cstdio>`` gives them to a program, ``std::`` or not."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program

PROGRAM = r"""
#include <cstdio>
int main() {
   FILE *f = fopen("NAME", "w"); fputs("kept", f); fclose(f);
   printf("%d %d\n", rename("NAME", "NAME.new"), std::rename("NAME", "NAME.new") == 0);
   printf("%d ", remove("NAME") == 0); printf("%d ", remove("NAME.new"));
   printf("%d\n", std::remove("NAME.new") == 0);
   return 0;
}
"""


def test_a_file_is_renamed_and_removed_and_one_that_is_not_there_is_not(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "files.cpp"
    source.write_text(PROGRAM.replace("NAME", str(tmp_path / "a.txt")))
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "0 0\n0 0 0\n"
    assert not list(tmp_path.glob("a.txt*"))


def test_a_function_of_the_program_s_own_called_remove_is_the_one_it_calls(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "own.cpp"
    source.write_text(
        "#include <cstdio>\nint remove(int k) { return k + 1; }\n"
        'int main() { printf("%d\\n", remove(4)); return 0; }\n'
    )
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "5\n"
