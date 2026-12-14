"""Exercise a real Clang header module and its compiler-independent exported calls."""

import shutil
import subprocess

import pytest

from pycxx.native import CompilationError, Dictionary, Session

pytest.importorskip("clang.cindex")
pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="requires clang++")


def test_a_clang_header_module_is_indexed_and_linked_by_its_module_name(tmp_path) -> None:
    header = tmp_path / "Lab.hpp"
    header.write_text("""
        namespace lab {
            struct Sample { int n; int squared() const {return n*n;} };
            inline int triple(int i) {return 3*i;}
        }
    """)
    module_map = tmp_path / "module.modulemap"
    module_map.write_text('module Lab { header "Lab.hpp" export * }')
    module = tmp_path / "Lab.pcm"
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-fPIC",
            "-fmodules",
            "-fno-implicit-modules",
            "-x",
            "c++",
            "-Xclang",
            "-fmodules",
            "-Xclang",
            "-emit-module",
            "-Xclang",
            "-fmodule-name=Lab",
            "-c",
            str(module_map),
            "-o",
            str(module),
        ],
        check=True,
    )
    session = Session()
    try:
        api = session.import_module(module)
    except CompilationError as error:
        if "Use libclang from the compiler" in str(error):
            pytest.skip("The installed libclang and clang++ use incompatible AST formats.")
        raise
    index = tmp_path / "module.json"
    api.write(index)
    assert Dictionary.read(index) == api
    assert api.module == "Lab" and session.sizeof("lab::Sample") == 4
    assert session.gbl.lab.Sample(6).squared() == 36
    assert session.gbl.lab.triple(7) == 21
    binary = session.compile_dictionary(api, tmp_path / "lab.so")
    module.rename(tmp_path / "hidden.pcm")
    other = Session(compiler="missing-compiler")
    other.register(Dictionary.from_library(binary))
    assert other.gbl.lab.Sample(8).squared() == 64


def test_an_invalid_module_does_not_publish_any_names(tmp_path) -> None:
    module = tmp_path / "invalid.pcm"
    module.write_bytes(b"invalid")
    session = Session()
    with pytest.raises(CompilationError, match="Clang"):
        session.import_module(module)
    assert session.dictionaries == ()
