# Agent Guidelines

## Development & Testing

- **Local checks:** Run `uv run prek run --all-files` (`hatch` must be on `PATH` for the mypy hook).
- **GPU tests:** Most tests require CUDA/RAPIDS. Without a local GPU, run them on Modal via `uvx --with pyyaml modal run ci/modal_gpu.py --pytest-args "<path> -x"` (see `docs/contributing.md`). Never claim GPU tests passed without running them.

## Code Conventions

- **Lazy imports:** Keep `import gatac` RAPIDS-free. Every GPU subpackage `__init__` must call `gatac._rapids.require()` first, and heavy optional dependencies (`cugraph`, `cuml`, `gseapy`, `annoy`, `pyBigWig`, `scanpy`) stay function-local.
- **Upstream parity:** Odd-looking behavior matching ArchR, SnapATAC2, MACS3 3.0, or TOBIAS is intentional — do not "fix" it without confirming against upstream behavior.
- **Comments (`src/gatac/`):** Enforced by `ci/check_comments.py` (`prek`) and Ruff `ERA001`. Do not write narration, section banners, commented-out code, or prose after directives; encode constraints in code, shared constants, types, assertions, or tests first. Only bare directives (`# noqa: CODE`, `# type: ignore[code]`, `# pragma: no cover`) and `# QUIRK(<source>): <reason>` (or `// QUIRK(<source>):` in CUDA) for proven external library/GPU/OS bugs or upstream parity are allowed — never re-tag narration as `# QUIRK(...)`.
- **Docstrings:** Keep docstrings strictly for caller-visible API contracts (and public module/class attribute docstrings); do not displace internal workarounds into docstrings or bare strings. (`tests/`, vendored `src/gatac/tobias/_minpack_relu.cu`, and config files are out of scope of the comment linter.)
- **Reviews & audits:** Derive behavior from the implementation and tests first; challenge any newly added `# QUIRK(...)` and remove it if code, types, assertions, or tests can replace it.

## Repository Hygiene

- **Submodules:** `reproducibility/` and `tutorials/` are separate git submodules; never edit them in place.
- **Release notes:** User-visible changes add a one-line bullet to the next version's page, `docs/release-notes/X.Y.Z.md` whose heading says `the-future` (format in `docs/contributing.md`). Never edit `blank.md` or a released version's page; `tests/regression/test_release_notes.py` checks the layout.
- **Template files:** Files outside `[tool.cruft].skip` in `pyproject.toml` (e.g. `pyproject.toml` itself, `.pre-commit-config.yaml`, `docs/conf.py`, `.readthedocs.yaml`, `.github/workflows/autofix.yaml`) receive `cookiecutter-scverse` updates as a patch on `cruft update`: keep edits to them small and self-contained so the patch still applies, and never edit `.cruft.json` by hand.
