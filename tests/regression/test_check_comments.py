"""Tests for ``ci/check_comments.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "ci" / "check_comments.py"


def _load_checker() -> Any:
    if not _SCRIPT.exists():
        pytest.skip("ci/check_comments.py is not present in this checkout")
    spec = importlib.util.spec_from_file_location("check_comments", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bare_directives_allowed():
    cc = _load_checker()
    src = (
        "import os  # noqa: F401\n"
        "import sys  # noqa: F401, E402\n"
        "x = 1  # noqa\n"
        "y = x.foo  # type: ignore[attr-defined]\n"
        "z = x.bar  # type: ignore[attr-defined, no-redef]\n"
        "if False:  # pragma: no cover\n"
        "    pass\n"
        "w = x.baz  # type: ignore[arg-type]  # noqa: F401\n"
    )
    assert cc.check_source(src, "src/gatac/example.py") == []


def test_directive_with_prose_or_missing_code_rejected():
    cc = _load_checker()
    src = (
        "x = 1  # noqa: BLE001 - reason\n"
        "y = 2  # type: ignore[attr-defined]  # scipy-stubs\n"
        "z = 3  # pragma: no cover - unreachable\n"
        "w = 4  # type: ignore\n"
    )
    violations = cc.check_source(src, "src/gatac/example.py")
    assert [v.line for v in violations] == [1, 2, 3, 4]
    assert all(v.kind == "comment" for v in violations)


def test_quirk_comments_and_continuations():
    cc = _load_checker()
    src = (
        "# QUIRK(cuDF 26.02): page v2 fails in low_memory reader\n"
        "# and uint16 fails BYTE_STREAM_SPLIT decoding.\n"
        "x = 1\n"
        "y = 2  # QUIRK(ArchR): tie-break last\n"
    )
    assert cc.check_source(src, "src/gatac/example.py") == []


def test_malformed_quirks_and_broken_continuations_rejected():
    cc = _load_checker()
    src = (
        "# QUIRK(): missing source\n"
        "# QUIRK(cuDF):\n"
        "# QUIRK(cuDF): ---\n"
        "# QUIRK(kvikio): valid start\n"
        "# -----\n"
        "a = 1  # QUIRK(kvikio): inline cannot continue\n"
        "# standalone after inline\n"
        "# QUIRK(kvikio): valid block\n"
        "\n"
        "# separated by blank line\n"
        "#: sphinx attribute comment\n"
        "# ordinary narration\n"
    )
    violations = cc.check_source(src, "src/gatac/example.py")
    assert [v.line for v in violations] == [1, 2, 3, 5, 7, 10, 11, 12]


def test_displaced_string_statements():
    cc = _load_checker()
    allowed = (
        '"""Module docstring."""\n'
        "PUBLIC = 1\n"
        '"""Public module attribute docstring."""\n'
        "TYPED: int = 2\n"
        '"""Typed public module attribute docstring."""\n'
        "class Foo:\n"
        '    """Class docstring."""\n'
        "    bar: int = 3\n"
        '    """Public class attribute docstring."""\n'
        "    def method(self):\n"
        '        """Method docstring."""\n'
        "        return self.bar\n"
        "async def coro():\n"
        '    """Async docstring."""\n'
        "    return 1\n"
    )
    assert cc.check_source(allowed, "src/gatac/example.py") == []

    disallowed = (
        "_PRIVATE = 1\n"
        '"""Private attribute docstring not allowed."""\n'
        "def f():\n"
        '    """Function docstring."""\n'
        "    x = 1\n"
        '    """Displaced prose inside function."""\n'
        "    if x:\n"
        '        """Displaced prose inside branch."""\n'
        "        pass\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        '        """Displaced prose inside except."""\n'
        "        pass\n"
        "class C:\n"
        "    _secret: int = 0\n"
        '    """Private class attribute not allowed."""\n'
    )
    violations = cc.check_source(disallowed, "src/gatac/example.py")
    assert [v.line for v in violations] == [2, 6, 8, 13, 17]
    assert all(v.kind == "string-stmt" for v in violations)

    fstr_and_bytes = (
        'f"f-string cannot be a module docstring"\n'
        'b"bytes cannot be a statement"\n'
        "def g():\n"
        '    f"f-string cannot be a function docstring"\n'
        "    x = 1\n"
        '    f"displaced {x}"\n'
        "    return x\n"
    )
    fstr_violations = cc.check_source(fstr_and_bytes, "src/gatac/example.py")
    assert [v.line for v in fstr_violations] == [1, 2, 4, 6]
    assert all(v.kind == "string-stmt" for v in fstr_violations)


def test_quirk_continuation_cap():
    cc = _load_checker()
    src = "# QUIRK(cuDF 26.02): line 0\n# line 1\n# line 2\n# line 3\n# line 4 exceeds cap\nx = 1\n"
    violations = cc.check_source(src, "src/gatac/example.py")
    assert [v.line for v in violations] == [5]


def test_cuda_scope_order_fstrings_and_all_source_args():
    cc = _load_checker()
    reassigned = 'import cupy as cp\nsrc = "void k() { /* hidden */ }"\ncp.RawKernel(src, "k")\nsrc = "void k() {}"\n'
    v1 = cc.check_source(reassigned, "src/gatac/example.py")
    assert len(v1) == 1 and v1[0].kind == "cuda-comment"

    aug = 'import cupy as cp\nsrc = "void k() {"\nsrc += " // appended comment\\n}"\ncp.RawKernel(src, "k")\n'
    v2 = cc.check_source(aug, "src/gatac/example.py")
    assert len(v2) == 1 and v2[0].kind == "cuda-comment"

    shadowed = 'import cupy as cp\nsrc = "void k() {}"\ndef make(src):\n    return cp.RawKernel(src, "k")\n'
    v3 = cc.check_source(shadowed, "src/gatac/example.py")
    assert len(v3) == 1 and v3[0].kind == "cuda-unresolved"

    fstr_unresolved = 'import cupy as cp\ncp.RawModule(code=f"{build()}")\n'
    v4 = cc.check_source(fstr_unresolved, "src/gatac/example.py")
    assert len(v4) == 1 and v4[0].kind == "cuda-unresolved"

    fstr_scalar = 'import cupy as cp\nN = 32\ncp.RawModule(code=f"__device__ int k() {{ return {N}; }}")\n'
    assert cc.check_source(fstr_scalar, "src/gatac/example.py") == []

    extra_args = (
        "import cupy as cp\n"
        'cp.ReductionKernel("T x", "T y", "x", "a + b", "y = a", "0 /* bad id */", "sum")\n'
        'cp.ReductionKernel("T x", "T y", "x", "a + b", "y = a", identity="0 // bad kw id", name="sum")\n'
        'cp.ElementwiseKernel("T x", "T y", "y = x;", "id", True, "// bad pos preamble")\n'
        'cp.RawModule(path="some_kernel.cu")\n'
    )
    v5 = cc.check_source(extra_args, "src/gatac/example.py")
    assert [v.kind for v in v5] == [
        "cuda-comment",
        "cuda-comment",
        "cuda-comment",
        "cuda-unresolved",
    ]


def test_syntax_error_reported_cleanly():
    cc = _load_checker()
    violations = cc.check_source("def broken(:\n", "src/gatac/example.py")
    assert len(violations) == 1 and violations[0].kind == "syntax"


def test_cuda_kernels_checked_and_preprocessor_preserved():
    cc = _load_checker()
    clean = (
        "import cupy as cp\n"
        '_SRC = r"""\n'
        "#include <stdint.h>\n"
        "#define BLOCK 32\n"
        'extern "C" __global__ void k(float* a) {\n'
        '    const char* s = "// not a comment /* either */";\n'
        "    #pragma unroll\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        // QUIRK(CUDA): comparisons keep NaN\n"
        "        // instead of fmin/fmax swallowing it.\n"
        "        /* QUIRK(cuSPARSE): deterministic reduction */\n"
        "        a[i] = 0.0f;\n"
        "    }\n"
        "}\n"
        '"""\n'
        "_m = cp.RawModule(code=_SRC)\n"
        '_ew = cp.ElementwiseKernel("float32 x", "float32 y", "y = x;", "id", preamble="#define Z 1")\n'
        '_red = cp.ReductionKernel("T x", "T y", "x", "a + b", "y = a", "0", "sum")\n'
    )
    assert cc.check_source(clean, "src/gatac/example.py") == []

    dirty = (
        "import cupy as cp\n"
        '_PART = "int x = 1; // bad named comment\\n"\n'
        "_m = cp.RawModule(code=_PART)\n"
        '_rk = cp.RawKernel("/* bad block */\\nvoid k() {}", "k")\n'
        '_ew = cp.ElementwiseKernel("float32 x", "float32 y", "y = x; // bad op", "id", preamble="// bad preamble")\n'
        '_red = cp.ReductionKernel("T x", "T y", "x /* bad map */", "a + b", "y = a", "0", "sum")\n'
        '_dyn = cp.RawKernel(make_source(), "k")\n'
    )
    violations = cc.check_source(dirty, "src/gatac/example.py")
    kinds = [v.kind for v in violations]
    assert kinds == [
        "cuda-comment",
        "cuda-comment",
        "cuda-comment",
        "cuda-comment",
        "cuda-comment",
        "cuda-unresolved",
    ]


def test_minpack_cu_exemption_is_path_scoped():
    cc = _load_checker()
    src = (
        "from pathlib import Path\n"
        "import cupy as cp\n"
        "def _load():\n"
        '    code = (Path(__file__).parent / "_minpack_relu.cu").read_text()\n'
        "    return cp.RawModule(code=code)\n"
    )
    assert cc.check_source(src, "src/gatac/tobias/footprint.py") == []
    violations = cc.check_source(src, "src/gatac/other.py")
    assert len(violations) == 1 and violations[0].kind == "cuda-unresolved"


def test_cli_exit_codes(tmp_path: Path):
    cc = _load_checker()
    src_dir = tmp_path / "src" / "gatac"
    src_dir.mkdir(parents=True)

    clean = src_dir / "clean.py"
    clean.write_text("# QUIRK(cuDF 26.02): page v1 required\nx = 1\n", encoding="utf-8")
    assert cc.main(["--repo-root", str(tmp_path)]) == 0
    assert cc.main(["--repo-root", str(tmp_path), str(clean)]) == 0

    dirty = src_dir / "dirty.py"
    dirty.write_text("# narration\ny = 2\n", encoding="utf-8")
    assert cc.main(["--repo-root", str(tmp_path), str(dirty)]) == 1
    assert cc.main(["--repo-root", str(tmp_path)]) == 1


def test_repo_src_passes_and_resolves_all_kernels():
    cc = _load_checker()
    assert cc.main([]) == 0
    for path in cc._discover_python_files(cc.DEFAULT_SRC_ROOT):
        rel_path = cc._to_rel_path(path, cc.REPO_ROOT)
        violations = cc.check_source(path.read_text(encoding="utf-8"), rel_path)
        assert violations == [], rel_path


@pytest.mark.parametrize(
    ("path", "selected"),
    [
        ("src/gatac/pp/filter.py", True),
        ("src/gatac/__init__.py", True),
        ("ci/check_comments.py", True),
        ("src/gatac/tobias/_minpack_relu.cu", False),
        ("tests/regression/test_gpu.py", False),
    ],
)
def test_hook_runs_on_changed_source_files(path, selected):
    import re

    config = (_REPO_ROOT / ".pre-commit-config.yaml").read_text()
    hook = config.split("id: check-comments", 1)[1].split("- id:", 1)[0]
    files = re.search(r"^\s*files:\s*(\S+)\s*$", hook, re.MULTILINE)
    assert files is not None
    assert bool(re.search(files.group(1), path)) is selected
