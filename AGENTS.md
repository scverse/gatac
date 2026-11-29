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
