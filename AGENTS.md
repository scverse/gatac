# Agent Guidelines

## Comments Policy (`src/gatac/`)

This codebase follows a strict **no-comments** policy in `src/gatac/` (enforced mechanically by `ci/check_comments.py` via `prek` and Ruff `ERA001`) to prevent prose anchoring during reviews and self-copying bias during feature addition.

### Rules

1. **No narration, banners, or commented-out code.** Do not write step-by-step comments, `# ----` / `# ====` section dividers, inline shape notes, or prose trailers on directives.
2. **Encode constraints in code first.** Prefer clear helper names, single-definition shared constants/layouts, types, runtime assertions, and regression tests over comments.
3. **Only two comment forms are allowed in `src/gatac/`** (and embedded CUDA `RawKernel` / `RawModule` / `ElementwiseKernel` / `ReductionKernel` strings):
   - **Bare tooling directives** with zero trailing prose: `# noqa: CODE`, `# type: ignore[code]`, `# pragma: no cover`.
   - **Explicitly sourced quirks**: `# QUIRK(<source>): <reason>` (or `// QUIRK(<source>): <reason>` in CUDA) **only** for proven external constraints outside our control — e.g. a pinned library/GPU/CUDA/OS bug (`cuDF 26.02`, `kvikio`, `CuPy 14.0.1`, `nvCOMP`, `numpy.add.reduceat`) or required upstream parity (`ArchR`, `SnapATAC2`, `MACS3 3.0`, `TOBIAS`). Every quirk must name its concrete source so it stays scoped and falsifiable; never re-tag narration or internal logic as `# QUIRK(...)`.
4. **Do not displace comments into docstrings or bare strings.** Standalone non-docstring string literals are rejected by CI. Keep docstrings strictly for caller-visible API contracts (and public module/class attribute docstrings); do not dump internal implementation workarounds into docstrings.
5. **Out of scope:** `tests/` (may briefly document fixture provenance and independent expected values), vendored `src/gatac/tobias/_minpack_relu.cu`, and repo config files (`pyproject.toml`, `hatch.toml`, `.github/`).

### Review & Audit Guidance

- When auditing or reviewing code, derive behavior from the implementation and tests first; challenge any newly added `# QUIRK(...)` comment and delete it if the constraint can be fixed in code, typed, asserted, or tested instead.

## Repository Conventions

- **Checks & GPU tests:** Run `uv run prek run --all-files` locally (`hatch` must be on `PATH` for the mypy hook). GPU tests require CUDA; without a local GPU, run them on Modal via `uvx --with pyyaml modal run ci/modal_gpu.py --pytest-args "<path> -x"` (see `docs/contributing.md`). Never claim GPU tests passed without running them.
- **Lazy imports:** Keep `import gatac` RAPIDS-free. Every GPU subpackage `__init__` must call `gatac._rapids.require()` first, and heavy optional dependencies (`cugraph`, `cuml`, `gseapy`, `annoy`, `pyBigWig`, `scanpy`) stay function-local.
- **Upstream parity:** Odd-looking behavior matching ArchR, SnapATAC2, MACS3 3.0, or TOBIAS is intentional — do not "fix" it without confirming against upstream behavior.
- **Submodules:** `reproducibility/` and `tutorials/` are separate git submodules; never edit them in place.
- **Release notes & template files:** User-visible changes add a one-line bullet to the `the-future` file in `docs/release-notes/` (format in `docs/contributing.md`). Files outside `[tool.cruft].skip` belong to `cookiecutter-scverse` and are overwritten on `cruft update`.
