"""
The GPU reader of h5ad count matrices (``gatac.io._h5counts``): every HDF5
layout GATAC and anndata write, read byte for byte as h5py reads it; layouts
it cannot read refused before any read; corrupt deflate chunks refused while
decoding; row and column selections, from views and arguments, composed.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("cudf")
pytest.importorskip("kvikio")

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from gatac.dr._stream import StreamedCounts  # noqa: E402
from gatac.io import _h5counts as h5counts  # noqa: E402
from gatac.io._h5counts import open_counts  # noqa: E402

N_ROWS, N_COLS = 300, 70


def _matrix(dtype=np.uint16, density=0.15, seed=0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    X = sp.random(N_ROWS, N_COLS, density=density, format="csr", random_state=seed, dtype=np.float64)
    X.data = (rng.integers(1, 200, X.nnz)).astype(dtype)
    return sp.csr_matrix(X, dtype=dtype)


def _skeleton(path, n_rows=N_ROWS, n_cols=N_COLS) -> None:
    ad.AnnData(
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_rows)]),
        var=pd.DataFrame(index=[f"f{j}" for j in range(n_cols)]),
    ).write_h5ad(path)


LAYOUTS = {
    "contiguous": {},
    "chunked": {"chunks": (64,)},
    "gzip": {"chunks": (64,), "compression": "gzip"},
    "shuffle_gzip": {"chunks": (64,), "compression": "gzip", "shuffle": True},
    "big_chunks_gzip": {"chunks": (1 << 14,), "maxshape": (None,), "compression": "gzip", "shuffle": True},
}


def _write(path, X, layout="contiguous", indices_dtype=np.int32, indptr_dtype=np.int64, data_kw=None):
    """An h5ad whose X is ``X`` in the given HDF5 layout."""
    _skeleton(path, *X.shape)
    kw = LAYOUTS[layout] if data_kw is None else data_kw
    with h5py.File(path, "a") as f:
        g = f.create_group("X")
        g.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.array(X.shape)})
        for name, arr in (("data", X.data), ("indices", X.indices.astype(indices_dtype))):
            if arr.size == 0 and "chunks" in kw:
                g.create_dataset(name, shape=(0,), dtype=arr.dtype, maxshape=(None,), **kw)
            else:
                g.create_dataset(name, data=arr, **kw)
        g.create_dataset("indptr", data=X.indptr.astype(indptr_dtype), **kw)
    return path


def _host(C: StreamedCounts) -> sp.csr_matrix:
    """The matrix of ``C`` back on the host."""
    data = cp.asnumpy(C._data) if isinstance(C._data, cp.ndarray) else C._data
    indices = cp.asnumpy(C._indices) if isinstance(C._indices, cp.ndarray) else C._indices
    return sp.csr_matrix((data, indices, C.indptr.get()), shape=C.shape)


def _same(C: StreamedCounts, X: sp.csr_matrix) -> None:
    got = _host(C)
    assert got.shape == X.shape
    expected_dtype = X.dtype if X.dtype in (np.uint8, np.uint16, np.int32, np.float32) else np.float32
    assert got.dtype == expected_dtype and C._indices.dtype == np.int32
    # scipy-stubs lack the elementwise != of sparse matrices
    assert (got != X.astype(expected_dtype)).nnz == 0  # type: ignore[attr-defined]
    # the products see the same matrix
    x = np.random.default_rng(1).random(X.shape[1]).astype(np.float32)
    np.testing.assert_allclose(C.dot(cp.asarray(x)).get(), X.astype(np.float64) @ x, rtol=1e-4)


@pytest.mark.parametrize(
    "layout, value_dtype",
    # every layout, and every value type where its size matters: shuffled
    [(layout, np.uint16) for layout in LAYOUTS]
    + [("shuffle_gzip", t) for t in (np.uint8, np.int32, np.float32, np.float64)],
)
def test_reads_every_layout(tmp_path, layout, value_dtype):
    X = _matrix(value_dtype)
    for idx_dtype, ptr_dtype in ((np.int32, np.int32), (np.int64, np.int64)):
        path = _write(tmp_path / f"{idx_dtype.__name__}.h5ad", X, layout, idx_dtype, ptr_dtype)
        _same(open_counts(path, chunk_size=64), X)


# -- refused before any read ---------------------------------------------------


@pytest.fixture
def no_reads(monkeypatch):
    """Fail the test if the reader is ever created."""

    def refuse(*args, **kwargs):
        raise AssertionError("the file was read")

    monkeypatch.setattr(h5counts, "_Reader", refuse)


def test_refuses_other_filters(tmp_path, no_reads):
    path = _write(tmp_path / "f.h5ad", _matrix(), data_kw={"chunks": (64,), "compression": "lzf"})
    with pytest.raises(ValueError, match="filters"):
        open_counts(path)


# -- corrupt chunks refused while decoding -----------------------------------------


def _with_chunk(tmp_path, X, chunk: bytes):
    """A gzip file whose first data chunk is replaced by the raw stored bytes ``chunk``."""
    path = _write(tmp_path / "c.h5ad", X, "gzip")
    with h5py.File(path, "a") as f:
        f["X/data"].id.write_direct_chunk((0,), chunk)
    return path


def test_refuses_corrupt_chunks(tmp_path):
    """A chunk whose bytes changed raises instead of giving wrong counts."""
    X = _matrix()
    good = zlib.compress(np.ascontiguousarray(X.data[:64]).tobytes(), 6)
    with pytest.raises(ValueError, match="Adler-32"):
        open_counts(_with_chunk(tmp_path, X, good[:-1] + bytes([good[-1] ^ 0xFF])))


# -- selections ----------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    X = _matrix(np.uint16)
    return _write(tmp_path / "w.h5ad", X, "shuffle_gzip"), X


@pytest.mark.parametrize(
    "rows, features",
    [
        (None, None),
        (slice(10, 200), slice(5, 60)),
        (slice(None, None, 3), np.array([60, 2, 9, 0])),
        (np.arange(N_ROWS) % 4 != 0, np.arange(N_COLS) % 2 == 0),
        (np.array([5, 3, 299, 0, 3, 3, 150]), None),  # reordered and repeated
    ],
)
def test_selections(written, rows, features):
    path, X = written
    expected = X if rows is None else X[np.arange(N_ROWS)[rows]]
    if features is not None:
        expected = expected[:, np.arange(N_COLS)[features]]
    _same(open_counts(path, rows=rows, features=features), sp.csr_matrix(expected))


def test_backed_views_compose_with_selections(written):
    """A backed view's rows and columns, then ``rows=`` / ``features=`` relative to the view."""
    path, X = written
    backed = ad.read_h5ad(path, backed="r")
    rows, cols = np.array([7, 1, 250, 1, 40, 100]), np.array([30, 3, 50, 10, 0])
    view = backed[rows, cols]
    _same(open_counts(view), sp.csr_matrix(X[rows][:, cols]))
    sub = np.array([True, False, True, True, False])
    _same(open_counts(view, rows=[4, 0], features=sub), sp.csr_matrix(X[rows[[4, 0]]][:, cols[sub]]))
    _same(open_counts(backed[10:50:2]), sp.csr_matrix(X[10:50:2]))
    _same(open_counts(backed), X)
    backed.file.close()


def test_over_the_gpu_budget_reads_block_by_block(written, monkeypatch):
    """Too big for the GPU: decoded in small blocks into host memory, chunks streamed; same matrix."""
    path, X = written
    monkeypatch.setattr(h5counts, "_free_gpu_bytes", lambda: 0)
    monkeypatch.setattr(h5counts, "_MIN_BLOCK_ENTRIES", 200)
    for rows, features in ((None, None), (np.array([299, 4, 4, 120, 0]), np.array([9, 3]))):
        C = open_counts(path, rows=rows, features=features, chunk_size=40, memory_fraction=1e-12)
        assert not isinstance(C._data, cp.ndarray) and C._streamed
        expected = X if rows is None else X[rows][:, features]
        _same(C, sp.csr_matrix(expected))


def test_kvikio_threads_and_import_order():
    """In a fresh process: nvCOMP after cuDF, and kvikio's threads set to the CPUs."""
    import os
    import subprocess
    import sys

    code = (
        "import os, gatac\n"
        "from gatac.io._h5counts import _kvikio\n"
        "from gatac.io.gpu_convert import _nvcomp\n"
        "import kvikio.defaults as d\n"
        "_kvikio(); _nvcomp()\n"
        "print(d.get('num_threads'), len(os.sched_getaffinity(0)))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "KVIKIO_NTHREADS"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    threads, cpus = map(int, out.stdout.split()[-2:])
    assert threads == cpus


def _rich_adata() -> ad.AnnData:
    """X, CSR layers of three value and two index types, a dense layer, raw, obsm, uns and a categorical obs column."""
    X = _matrix()
    a = ad.AnnData(
        X,
        obs=pd.DataFrame(
            {"group": pd.Categorical(["a", "b", "c"] * (N_ROWS // 3))}, index=[f"c{i}" for i in range(N_ROWS)]
        ),
        var=pd.DataFrame(index=[f"f{j}" for j in range(N_COLS)]),
        # anndata annotates obsm values as Sequence, arrays work
        obsm={"X_emb": np.arange(N_ROWS * 2, dtype=np.float32).reshape(N_ROWS, 2)},  # type: ignore[dict-item]
        uns={"params": {"k": 3}},
    )
    a.layers["normalized"] = sp.csr_matrix(X / 7.0)  # float64
    wide = sp.csr_matrix(X, dtype=np.int64)  # int64 values, indices and indptr, as stored by anndata
    wide.indices, wide.indptr = wide.indices.astype(np.int64), wide.indptr.astype(np.int64)
    a.layers["int64"] = wide
    a.layers["dense"] = X.toarray()
    a.raw = a[:, :40].copy()
    return a


@pytest.mark.parametrize("compression", [None, "gzip", "lzf"])
def test_read_h5ad_reads_what_anndata_reads(tmp_path, monkeypatch, compression):
    """``gatac.io.read_h5ad`` gives what ``anndata.read_h5ad`` gives: X, the CSR layers and raw.X
    through the GPU reader with their stored value dtypes and the index dtype scipy chooses (as
    anndata from 0.14), a filter it does not read (lzf) and dense layers through anndata."""
    from gatac.io import read_h5ad

    path = tmp_path / "a.h5ad"
    _rich_adata().write_h5ad(path, compression=compression)
    calls = []
    real = h5counts.read_whole
    monkeypatch.setattr(h5counts, "read_whole", lambda m, **kw: calls.append(m.path) or real(m, **kw))

    got, expected = read_h5ad(path), ad.read_h5ad(path)
    assert len(calls) == (0 if compression == "lzf" else 4)  # X, two CSR layers, raw.X
    for g, e in [(got.X, expected.X), (got.raw.X, expected.raw.X)] + [
        (got.layers[k], expected.layers[k]) for k in expected.layers
    ]:
        assert type(g) is type(e) and g.dtype == e.dtype
        if sp.issparse(e):
            # lzf: anndata reads the whole file, with the index dtypes of the installed version
            ref = e if compression == "lzf" else sp.csr_matrix((e.data, e.indices, e.indptr), shape=e.shape)
            assert (g.indices.dtype, g.indptr.dtype) == (ref.indices.dtype, ref.indptr.dtype)
        assert (g != e).sum() == 0
    pd.testing.assert_frame_equal(got.obs, expected.obs)
    pd.testing.assert_frame_equal(got.raw.var, expected.raw.var)
    np.testing.assert_array_equal(got.obsm["X_emb"], expected.obsm["X_emb"])
    assert got.uns["params"]["k"] == 3


def test_read_h5ad_to_gpu_and_backed(tmp_path):
    """``to_gpu=True``: cupy CSR matrices, float32 for integer counts, raw.X kept on the host;
    ``backed``: anndata's backed AnnData."""
    import cupyx.scipy.sparse as cusp

    from gatac.io import read_h5ad

    path = tmp_path / "a.h5ad"
    a = _rich_adata()
    a.write_h5ad(path, compression="gzip")
    got = read_h5ad(path, to_gpu=True)
    assert cusp.isspmatrix_csr(got.X) and got.X.dtype == np.float32
    assert (got.X.get() != a.X).nnz == 0
    assert got.layers["normalized"].dtype == np.float64
    assert sp.issparse(got.raw.X)

    backed = read_h5ad(path, backed="r")
    assert backed.isbacked and (backed.X.to_memory() != a.X).nnz == 0
    backed.file.close()
    with pytest.raises(ValueError, match="to_gpu does not apply"):
        read_h5ad(path, backed="r", to_gpu=True)


def _write_gapped_chunked(path, arr: np.ndarray, chunk_len: int = 64):
    """An HDF5 file with an uncompressed chunked 1-D dataset whose chunks have non-zero file gaps."""
    assert len(arr) % chunk_len == 0 and len(arr) >= 3 * chunk_len
    with h5py.File(path, "w", rdcc_nbytes=0) as f:
        ds = f.create_dataset("d", shape=(0,), maxshape=(None,), chunks=(chunk_len,), dtype=arr.dtype)
        for idx, start in enumerate(range(0, len(arr), chunk_len)):
            ds.resize((start + chunk_len,))
            ds[start : start + chunk_len] = arr[start : start + chunk_len]
            f.flush()
            f.create_dataset(f"pad_{idx}", data=np.arange(1024, dtype=np.uint8))
            f.flush()
    return path


def test_chunked_uncompressed_gapless_vs_gapped(tmp_path, monkeypatch):
    """Gapless uncompressed chunked blocks skip ``_copy_spans``; gapped blocks still repack via it."""
    from gatac.io import gpu_convert

    calls = 0
    real_copy_spans = gpu_convert._copy_spans

    def tracked_copy_spans(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_copy_spans(*args, **kwargs)

    monkeypatch.setattr(gpu_convert, "_copy_spans", tracked_copy_spans)

    arr = np.arange(64 * 6, dtype=np.uint16) * 3 + 1

    gapless_path = tmp_path / "gapless.h5"
    with h5py.File(gapless_path, "w") as f:
        f.create_dataset("d", data=arr, chunks=(64,))
        lay_gapless = h5counts._inspect(f["d"], "d")
    offs, sizes = lay_gapless.chunks()
    cb = lay_gapless.chunk_len * lay_gapless.dtype.itemsize
    assert int((offs + sizes).max() - offs.min()) == len(offs) * cb

    dst = cp.empty(len(arr), cp.float32)
    with h5counts._Reader(gapless_path, block_bytes=1 << 20, max_decoded_bytes=1 << 20) as r:
        r.read(lay_gapless, 0, len(arr), dst)
        part = cp.empty(150, cp.uint16)
        r.read(lay_gapless, 25, 175, part)
    assert calls == 0
    np.testing.assert_array_equal(dst.get(), arr.astype(np.float32))
    np.testing.assert_array_equal(part.get(), arr[25:175])

    gapped_path = _write_gapped_chunked(tmp_path / "gapped.h5", arr, chunk_len=64)
    with h5py.File(gapped_path, "r") as f:
        lay_gapped = h5counts._inspect(f["d"], "d")
    offs, sizes = lay_gapped.chunks()
    assert int((offs + sizes).max() - offs.min()) > len(offs) * cb

    dst_g = cp.empty(len(arr), cp.float32)
    with h5counts._Reader(gapped_path, block_bytes=1 << 20, max_decoded_bytes=1 << 20) as r:
        r.read(lay_gapped, 0, len(arr), dst_g)
        part_g = cp.empty(150, cp.uint16)
        r.read(lay_gapped, 25, 175, part_g)
    assert calls >= 2
    np.testing.assert_array_equal(dst_g.get(), arr.astype(np.float32))
    np.testing.assert_array_equal(part_g.get(), arr[25:175])


def test_contiguous_staged_double_buffered(tmp_path):
    """Staged contiguous reads overlap double buffers across multiple blocks when ``n * itemsize > block_bytes``."""
    arr = np.arange(1024, dtype=np.uint16) * 5 + 3
    path = tmp_path / "contig.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=arr)
        lay = h5counts._inspect(f["d"], "d")

    dst = cp.empty(len(arr), cp.float32)
    part = cp.empty(300, cp.float32)
    with h5counts._Reader(path, block_bytes=256, max_decoded_bytes=256) as r:
        r.read(lay, 0, len(arr), dst)
        r.read(lay, 111, 411, part)
    np.testing.assert_array_equal(dst.get(), arr.astype(np.float32))
    np.testing.assert_array_equal(part.get(), arr[111:411].astype(np.float32))


def test_managed_memory_dst_and_rmm_allocator(tmp_path, monkeypatch):
    """KvikIO pread targets stay in plain device memory for managed ``dst`` and under an RMM managed allocator."""
    import rmm

    from gatac.io import read_h5ad

    real_pread = h5counts._Reader._pread
    pread_count = 0

    def checked_pread(self, buf, nbytes: int, offset: int, *, sync: bool = True) -> None:
        nonlocal pread_count
        pread_count += 1
        assert h5counts._is_device_mem(buf), "pread buffer must live in plain device memory"
        return real_pread(self, buf, nbytes, offset, sync=sync)

    monkeypatch.setattr(h5counts._Reader, "_pread", checked_pread)

    X = _matrix(np.uint16)
    paths = {
        layout: _write(tmp_path / f"{layout}.h5ad", X, layout) for layout in ("contiguous", "chunked", "shuffle_gzip")
    }

    # Managed-memory dst (same dtype as disk -> contiguous must take staged path, not direct pread)
    for layout, path in paths.items():
        with h5py.File(path, "r") as f:
            lay = h5counts._inspect(f["X/data"], "X/data")
        nbytes = lay.n * lay.dtype.itemsize
        mem = cp.cuda.ManagedMemory(nbytes)
        dst = cp.ndarray((lay.n,), lay.dtype, cp.cuda.MemoryPointer(mem, 0))
        assert not h5counts._is_device_mem(dst)
        with h5counts._Reader(path, block_bytes=512, max_decoded_bytes=1 << 20) as r:
            r.read(lay, 0, lay.n, dst)
        np.testing.assert_array_equal(dst.get(), X.data, err_msg=layout)

    # Active RMM managed allocator for CuPy across contiguous, chunked (gapless & gapped), and compressed reads
    gapped_arr = np.arange(64 * 5, dtype=np.uint16) + 7
    gapped_path = _write_gapped_chunked(tmp_path / "gapped_rmm.h5", gapped_arr, chunk_len=64)
    prev_mr = rmm.mr.get_current_device_resource()
    rmm.mr.set_current_device_resource(rmm.mr.ManagedMemoryResource())
    cp.cuda.set_allocator(rmm.allocators.cupy.rmm_cupy_allocator)
    try:
        assert not h5counts._is_device_mem(cp.empty(16, cp.uint8))
        assert h5counts._is_device_mem(h5counts._device_empty(16))

        for layout, path in paths.items():
            got = read_h5ad(path, to_gpu=True)
            assert (got.X.get() != X).nnz == 0, layout

        with h5py.File(gapped_path, "r") as f:
            lay_g = h5counts._inspect(f["d"], "d")
        dst_g = cp.empty(len(gapped_arr), cp.float32)
        with h5counts._Reader(gapped_path, block_bytes=1 << 20, max_decoded_bytes=1 << 20) as r:
            r.read(lay_g, 0, len(gapped_arr), dst_g)
        np.testing.assert_array_equal(dst_g.get(), gapped_arr.astype(np.float32))
    finally:
        cp.cuda.set_allocator(cp.get_default_memory_pool().malloc)
        rmm.mr.set_current_device_resource(prev_mr)

    assert pread_count > 0


def test_int64_csr_index_selection_above_int32_max(tmp_path, monkeypatch):
    """``read_h5ad(..., to_gpu=True)`` and ``gpu_csr`` select int64 indices/indptr when ``nnz > _INT32_MAX``."""
    import cupyx.scipy.sparse as cusp

    from gatac.io import read_h5ad, write_h5ad

    rng = np.random.default_rng(7)
    X = sp.random(70, 20, density=0.5, format="csr", random_state=7, dtype=np.float32)
    X.data = rng.integers(1, 50, X.nnz).astype(np.float32)
    assert X.nnz > 100
    path = _write(tmp_path / "m.h5ad", X, "shuffle_gzip", indices_dtype=np.int32, indptr_dtype=np.int32)

    got_default = read_h5ad(path, to_gpu=True)
    assert got_default.X.indices.dtype == np.int32 and got_default.X.indptr.dtype == np.int32
    got_gpu = h5counts.gpu_csr(path)
    assert got_gpu.indices.dtype == np.int32 and got_gpu.indptr.dtype == np.int32
    assert (got_gpu.get() != X).nnz == 0

    seen_dtypes: list[tuple[np.dtype, np.dtype]] = []
    real_csr = cusp.csr_matrix

    def spy_csr(arg1, *args, **kwargs):
        if isinstance(arg1, tuple) and len(arg1) == 3:
            seen_dtypes.append((arg1[1].dtype, arg1[2].dtype))
        return real_csr(arg1, *args, **kwargs)

    monkeypatch.setattr(h5counts, "_INT32_MAX", 100)
    monkeypatch.setattr(cusp, "csr_matrix", spy_csr)

    got_wide = read_h5ad(path, to_gpu=True)
    assert (got_wide.X.get() != X).nnz == 0
    got_gpu_wide = h5counts.gpu_csr(path)
    assert (got_gpu_wide.get() != X).nnz == 0
    assert seen_dtypes == [(np.dtype(np.int64), np.dtype(np.int64))] * 2

    # End-to-end check that write_h5ad handles a CuPy CSR matrix with genuine int64 index arrays
    monkeypatch.undo()
    X64 = cusp.csr_matrix._from_parts(
        cp.asarray(X.data, dtype=cp.float32),
        cp.asarray(X.indices, dtype=cp.int64),
        cp.asarray(X.indptr, dtype=cp.int64),
        shape=X.shape,
    )
    assert X64.indices.dtype == np.int64 and X64.indptr.dtype == np.int64
    a64 = ad.AnnData(
        X64,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])]),
        var=pd.DataFrame(index=[f"f{j}" for j in range(X.shape[1])]),
    )
    for comp in ("gzip", None):
        out = tmp_path / f"wide_{comp}.h5ad"
        write_h5ad(out, a64, compression=comp)
        back = read_h5ad(out)
        assert (back.X != X).nnz == 0

    import gatac as ga

    evals32, emb32 = ga.dr.spectral(
        ad.AnnData(X.copy(), obs=a64.obs, var=a64.var), n_comps=4, features=None, inplace=False
    )
    evals64, emb64 = ga.dr.spectral(a64.copy(), n_comps=4, features=None, inplace=False)
    np.testing.assert_array_equal(evals64, evals32)
    np.testing.assert_array_equal(emb64, emb32)
