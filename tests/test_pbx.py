"""Tests for zero-dependency native PBX v1 (.pbx) ingestion in Fulcrum."""
from __future__ import annotations

import base64
import json
import os
import struct
import sys
import warnings
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import _pbx


def _shuffle(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(raw) + co.flush()


def _encode_shard(sizes: np.ndarray, idx: np.ndarray, vals: np.ndarray, width: int, lut_map: dict[float, int]) -> bytes:
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx_u = idx.astype(dt)
    gaps = np.empty_like(idx_u)
    if idx_u.size:
        gaps[0] = idx_u[0]
        if idx_u.size > 1:
            gaps[1:] = idx_u[1:] - idx_u[:-1]
    codes = np.empty(vals.size, dtype=np.uint8)
    esc = []
    for k, v in enumerate(vals.astype(np.float32)):
        c = lut_map.get(float(v), _pbx.ESCAPE)
        codes[k] = c
        if c == _pbx.ESCAPE:
            esc.append(np.float32(v))
    out = _shuffle(sizes.astype("<u4")) + _shuffle(gaps) + codes.tobytes()
    if esc:
        out += _shuffle(np.asarray(esc, dtype="<f4"))
    return out


def write_synthetic_pbx(
    path: Path,
    X: sp.csr_matrix,
    gene_names: list[str],
    obs: dict[str, np.ndarray],
    *,
    latent: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    meta: dict | None = None,
    cell_codec: int = _pbx.CODEC_NONE,
) -> Path:
    """Minimal self-contained PBX v1 writer for unit tests (supports deflate-raw gene shards + cell chunks)."""
    X_csr = X.tocsr().astype(np.float32)
    X_csc = X_csr.tocsc()
    n_cells, n_genes = X_csr.shape
    blocks_meta = []
    payloads = []
    cur = 0

    def add_block(name: str, btype: str, arrays_spec: list[tuple[str, str, list[int], str | None, bytes]], extra: dict | None = None):
        nonlocal cur
        pad = (-cur) & 7
        if pad:
            payloads.append(b"\x00" * pad)
            cur += pad
        raw_parts = []
        arr_meta = []
        at = 0
        for aname, dtype, shape, flt, abytes in arrays_spec:
            arr_meta.append({"name": aname, "dtype": dtype, "shape": shape, "at": at, "bytes": len(abytes), **({"filter": flt} if flt else {})})
            raw_parts.append(abytes)
            at += len(abytes)
        raw = b"".join(raw_parts)
        packed = _deflate_raw(raw)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        entry = {"name": name, "type": btype, "codec": _pbx.CODEC_DEFLATE, "offset": cur, "size": len(packed), "raw": len(raw), "crc": crc, "arrays": arr_meta}
        if extra:
            entry.update(extra)
        blocks_meta.append(entry)
        payloads.append(packed)
        cur += len(packed)

    if xy is not None:
        xy32 = np.asarray(xy, dtype="<f4")
        add_block("cell/xy", "view", [("xy", "f32", list(xy32.shape), "shuffle", _shuffle(xy32))])
    for col, vals in obs.items():
        arr = np.asarray(vals)
        if arr.dtype.kind in ("U", "S", "O"):
            cats, codes = np.unique(arr.astype(str), return_inverse=True)
            c16 = codes.astype("<u2")
            add_block(f"cell/{col}", "column", [(col, "u16", [len(c16)], "shuffle", _shuffle(c16))], extra={"categories": cats.tolist()})
        else:
            f32 = arr.astype("<f4")
            add_block(f"cell/{col}", "column", [(col, "f32", [len(f32)], "shuffle", _shuffle(f32))])
    bc_bytes = "\n".join(f"cell_{i}" for i in range(n_cells)).encode("utf-8")
    add_block("cell/barcode", "column", [("barcode", "utf8", [n_cells], None, bc_bytes)])
    gn_bytes = "\n".join(gene_names).encode("utf-8")
    add_block("gene/name", "gene", [("name", "utf8", [n_genes], None, gn_bytes)])
    if latent is not None:
        lat32 = np.asarray(latent, dtype="<f4")
        add_block("latent", "latent", [("latent", "f32", list(lat32.shape), "shuffle", _shuffle(lat32))])

    # Dictionary of up to 255 frequent float32 count values
    uniq = np.unique(X_csr.data)[:255] if X_csr.nnz else np.array([], dtype="<f4")
    lut = uniq.astype("<f4")
    lut_map = {float(v): i for i, v in enumerate(lut)}

    # Gene shards (always deflate-raw)
    g_width = 2 if n_cells < 65536 else 4
    g_starts = list(range(0, n_genes, max(1, n_genes // 2)))
    if g_starts[-1] != n_genes:
        g_starts.append(n_genes)
    g_off, g_sz, g_raw, g_val, g_crc = [], [], [], [], []
    for a, b in zip(g_starts[:-1], g_starts[1:]):
        pad = (-cur) & 7
        if pad:
            payloads.append(b"\x00" * pad)
            cur += pad
        sub = X_csc[:, a:b]
        sizes = np.diff(sub.indptr).astype("<u4")
        raw = _encode_shard(sizes, sub.indices, sub.data, g_width, lut_map)
        packed = _deflate_raw(raw)
        g_off.append(cur); g_sz.append(len(packed)); g_raw.append(len(raw)); g_val.append(int(sub.nnz))
        g_crc.append(zlib.crc32(packed) & 0xFFFFFFFF)
        payloads.append(packed); cur += len(packed)

    # Cell chunks
    c_width = 2 if n_genes < 65536 else 4
    c_starts = list(range(0, n_cells, max(1, n_cells // 2)))
    if c_starts[-1] != n_cells:
        c_starts.append(n_cells)
    c_off, c_sz, c_raw, c_val, c_crc = [], [], [], [], []
    for a, b in zip(c_starts[:-1], c_starts[1:]):
        pad = (-cur) & 7
        if pad:
            payloads.append(b"\x00" * pad)
            cur += pad
        sub = X_csr[a:b]
        sizes = np.diff(sub.indptr).astype("<u4")
        raw = _encode_shard(sizes, sub.indices, sub.data, c_width, lut_map)
        if cell_codec == _pbx.CODEC_NONE:
            packed = raw
        elif cell_codec == _pbx.CODEC_DEFLATE:
            packed = _deflate_raw(raw)
        elif cell_codec == _pbx.CODEC_ZSTD:
            import zstandard
            packed = zstandard.ZstdCompressor().compress(raw)
        else:
            raise ValueError(cell_codec)
        c_off.append(cur); c_sz.append(len(packed)); c_raw.append(len(raw)); c_val.append(int(sub.nnz))
        c_crc.append(zlib.crc32(packed) & 0xFFFFFFFF)
        payloads.append(packed); cur += len(packed)

    directory = {
        "format": "pbx",
        "version": 1,
        "meta": meta or {"accession": path.stem, "modality": "rna"},
        "blocks": blocks_meta,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "escape": _pbx.ESCAPE,
            "genes": {"codec": _pbx.CODEC_DEFLATE, "index_width": g_width, "start": g_starts, "offset": g_off, "size": g_sz, "raw": g_raw, "values": g_val, "crc": g_crc},
            "cells": {"codec": cell_codec, "index_width": c_width, "start": c_starts, "offset": c_off, "size": c_sz, "raw": c_raw, "values": c_val, "crc": c_crc},
        },
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = _pbx.HEADER_LENGTH
    data_offset = (dir_offset + len(dir_packed) + 7) & ~7
    dir_pad = b"\x00" * (data_offset - (dir_offset + len(dir_packed)))
    body = b"".join(payloads)
    file_len = data_offset + len(body)
    flags = 4 if latent is not None else 0
    h_prefix = struct.pack(
        "<8sHHIQIIIIIIQI",
        _pbx.MAGIC, 1, _pbx.HEADER_LENGTH, flags, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc, data_offset, file_len, data_offset,
    )
    h_crc = zlib.crc32(h_prefix) & 0xFFFFFFFF
    path.write_bytes(h_prefix + struct.pack("<I", h_crc) + dir_packed + dir_pad + body)
    return path


def _make_cohort(seed: int = 42, D: int = 10, G: int = 60, n_per: int = 80):
    rng = np.random.default_rng(seed)
    K = 6
    Zs, Xs, donors, grps = [], [], [], []
    base = np.full(G, 2.5)
    for d in range(D):
        is_case = d >= D // 2
        n0 = int(n_per * (0.75 if is_case else 0.45))
        n1 = n_per - n0
        z0 = rng.normal(0.0, 0.7, (n0, K)).astype(np.float32)
        z1 = (np.r_[7.0, np.zeros(K - 1)] + rng.normal(0.0, 0.7, (n1, K))).astype(np.float32)
        lam0 = base.copy()
        if is_case:
            lam0[:10] *= 3.0
        x0 = rng.poisson(lam0, (n0, G)).astype(np.float32)
        x1 = rng.poisson(base, (n1, G)).astype(np.float32)
        Zs.append(np.vstack([z0, z1]))
        Xs.append(np.vstack([x0, x1]))
        donors.append(np.full(n_per, f"D{d:02d}"))
        grps.append(np.full(n_per, "case" if is_case else "ctrl"))
    Z = np.vstack(Zs)
    X = sp.csr_matrix(np.vstack(Xs))
    genes = [f"G{g:03d}" for g in range(G)]
    obs = {"donor": np.concatenate(donors), "condition": np.concatenate(grps)}
    return Z, X, genes, obs


def test_pbx_single_file_bit_exact_parity_with_anndata(tmp_path):
    """Single .pbx path through fulcrum.fit() matches manual AnnData bit-for-bit (0 flips, 0.0 FDR/LFC diff)."""
    Z, X, genes, obs = _make_cohort(seed=101)
    pbx_p = write_synthetic_pbx(tmp_path / "study.pbx", X, genes, obs, latent=Z)

    a_ref = ad.AnnData(
        X=X,
        obs=pd.DataFrame(obs, index=[f"cell_{i}" for i in range(len(Z))]),
        var=pd.DataFrame({"gene_name": genes}, index=genes),
        obsm={"X_latent": Z},
    )
    r_pbx = fl.fit(pbx_p, sample_key="donor", design="~ condition", contrast="condition", test_intrinsic=True, seed=0)
    r_ref = fl.fit(a_ref, sample_key="donor", design="~ condition", contrast="condition", use_rep="X_latent", test_intrinsic=True, seed=0)

    assert r_pbx.n_leaves == r_ref.n_leaves
    assert int((r_pbx.da_sig != r_ref.da_sig).sum()) == 0
    assert int((r_pbx.state_sig != r_ref.state_sig).sum()) == 0
    assert float(np.max(np.abs(r_pbx.da_fdr - r_ref.da_fdr))) == 0.0
    assert float(np.max(np.abs(r_pbx.da_lfc - r_ref.da_lfc))) == 0.0
    assert float(np.max(np.abs(r_pbx.state_fdr - r_ref.state_fdr))) == 0.0
    assert len(r_pbx.input_sha256) == 64
    gt_pbx, gt_ref = r_pbx.gene_table(top_n=15), r_ref.gene_table(top_n=15)
    pd.testing.assert_frame_equal(gt_pbx, gt_ref)


def test_pbx_multi_file_list_and_gene_alignment_bit_exact(tmp_path):
    """Sequence [p1, p2] with permuted + extra genes aligns by gene/name and matches concatenated AnnData bit-for-bit."""
    Z, X, genes, obs = _make_cohort(seed=202, D=10, G=50, n_per=60)
    mid = 5 * 60
    # File 1 has genes + 3 extra genes; File 2 has reversed genes + 2 different extra genes
    genes1 = genes + ["EXTRA_A", "EXTRA_B", "EXTRA_C"]
    X1 = sp.hstack([X[:mid], sp.csr_matrix((mid, 3), dtype=np.float32)], format="csr")
    perm = list(reversed(range(len(genes))))
    genes2 = [genes[j] for j in perm] + ["EXTRA_X", "EXTRA_Y"]
    X2 = sp.hstack([X[mid:, perm], sp.csr_matrix((len(Z) - mid, 2), dtype=np.float32)], format="csr")

    p1 = write_synthetic_pbx(tmp_path / "arm_ctrl.pbx", X1, genes1, {k: v[:mid] for k, v in obs.items()}, latent=Z[:mid])
    p2 = write_synthetic_pbx(tmp_path / "arm_case.pbx", X2, genes2, {k: v[mid:] for k, v in obs.items()}, latent=Z[mid:])

    a_ref = ad.AnnData(
        X=X,
        obs=pd.DataFrame(obs),
        var=pd.DataFrame({"gene_name": genes}, index=genes),
        obsm={"X_latent": Z},
    )
    r_list = fl.fit([p1, p2], sample_key="donor", design="~ condition", contrast="condition", test_intrinsic=True, seed=0)
    r_ref = fl.fit(a_ref, sample_key="donor", design="~ condition", contrast="condition", use_rep="X_latent", test_intrinsic=True, seed=0)

    assert int((r_list.da_sig != r_ref.da_sig).sum()) == 0
    assert int((r_list.state_sig != r_ref.state_sig).sum()) == 0
    assert float(np.max(np.abs(r_list.da_fdr - r_ref.da_fdr))) == 0.0
    assert float(np.max(np.abs(r_list.da_lfc - r_ref.da_lfc))) == 0.0
    assert float(np.max(np.abs(r_list.state_fdr - r_ref.state_fdr))) == 0.0
    assert list(r_list.gene_names) == genes


def test_pbx_pure_stdlib_deflate_gene_shard_fallback_and_pca_fallback(tmp_path, monkeypatch):
    """Forcing panbiota_atlas=None & zstandard=None falls back to pure-stdlib deflate-raw gene shards cleanly, and missing latent auto-computes PCA."""
    Z, X, genes, obs = _make_cohort(seed=303, D=8, G=50, n_per=50)
    # Write a .pbx with NO latent block (forces deterministic sparse PCA fallback)
    pbx_nolat = write_synthetic_pbx(tmp_path / "no_latent.pbx", X, genes, obs, latent=None)

    monkeypatch.setattr(_pbx, "_has_zstd", lambda: False)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    monkeypatch.setitem(sys.modules, "zstandard", None)

    a_cell = fl.read_pbx(pbx_nolat, as_anndata=True, force_gene_fallback=False)
    a_gene = fl.read_pbx(pbx_nolat, as_anndata=True, force_gene_fallback=True)
    assert np.array_equal(a_cell.X.toarray(), a_gene.X.toarray())
    assert "X_latent" not in a_gene.obsm

    # Direct fit() on a .pbx with no latent computes deterministic sparse PCA automatically
    r = fl.fit(pbx_nolat, sample_key="donor", design="~ condition", contrast="condition", test_intrinsic=True, seed=0)
    assert r.n_leaves >= 1 and r.states is not None and len(r.input_sha256) == 64


def test_pbx_corrupt_magic_and_crc_raise_value_error(tmp_path):
    """Invalid magic or corrupted header/block CRC-32 raises clean ValueError (PbxError)."""
    bad_magic = tmp_path / "bad.pbx"
    bad_magic.write_bytes(b"NOTPBX1\x00" + b"\x00" * 128)
    with pytest.raises(ValueError, match="Not a PBX v1 file"):
        fl.read_pbx(bad_magic)

    Z, X, genes, obs = _make_cohort(seed=404, D=4, G=20, n_per=20)
    good = write_synthetic_pbx(tmp_path / "good.pbx", X, genes, obs, latent=Z)
    raw = bytearray(good.read_bytes())
    raw[16] ^= 0x01  # corrupt header n_cells -> header CRC-32 mismatch
    corrupt_hdr = tmp_path / "corrupt_hdr.pbx"
    corrupt_hdr.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CRC-32"):
        fl.read_pbx(corrupt_hdr)

    raw2 = bytearray(good.read_bytes())
    raw2[-5] ^= 0xFF  # corrupt payload byte -> chunk CRC-32 mismatch
    corrupt_blk = tmp_path / "corrupt_blk.pbx"
    corrupt_blk.write_bytes(bytes(raw2))
    with pytest.raises(ValueError, match="CRC-32"):
        fl.read_pbx(corrupt_blk)


_CANARY_SRR = os.environ.get("FULCRUM_PBX_CANARY_SRR")
_CANARY_XEN = os.environ.get("FULCRUM_PBX_CANARY_XEN")


@pytest.mark.skipif(
    not (_CANARY_SRR and _CANARY_XEN and Path(_CANARY_SRR).is_file() and Path(_CANARY_XEN).is_file()),
    reason="Optional external .pbx canary env vars not set",
)
def test_pbx_real_canary_cell_vs_gene_shard_parity():
    """Verify bit-exact cell-chunk vs deflate-raw gene-shard parity on external .pbx canaries when configured."""
    a_srr_c = fl.read_pbx(_CANARY_SRR, as_anndata=True, force_gene_fallback=False)
    a_srr_g = fl.read_pbx(_CANARY_SRR, as_anndata=True, force_gene_fallback=True)
    assert a_srr_c.shape[0] > 0 and a_srr_c.shape[1] > 0
    assert (a_srr_c.X - a_srr_g.X).nnz == 0

    a_xen_c = fl.read_pbx(_CANARY_XEN, as_anndata=True, force_gene_fallback=False)
    a_xen_g = fl.read_pbx(_CANARY_XEN, as_anndata=True, force_gene_fallback=True)
    assert a_xen_c.shape[0] > 0 and a_xen_c.shape[1] > 0
    assert float(np.mean(a_xen_c.X.data != np.floor(a_xen_c.X.data))) == 0.0
    assert (a_xen_c.X - a_xen_g.X).nnz == 0


def test_pbx_strips_seven_held_back_legacy_blocks_and_preserves_nan(tmp_path):
    """PBX_METHOD_CONTRACT & TD-349: never expose the 7 held-back legacy blocks; preserve NaN floats & reject truncated files."""
    Z, X, genes, obs = _make_cohort(seed=505, D=4, G=20, n_per=20)
    obs_with_legacy = dict(obs)
    obs_with_legacy["pseudotime"] = np.linspace(0.0, 1.0, len(Z), dtype=np.float32)
    obs_with_legacy["fate_entropy"] = np.ones(len(Z), dtype=np.float32)
    obs_with_legacy["cyclic_phase"] = np.zeros(len(Z), dtype=np.float32)
    obs_with_legacy["growth_rate"] = np.ones(len(Z), dtype=np.float32)
    Xf = X.astype(np.float32).copy()
    Xf.data[0] = 1.75
    Xf.data[1] = np.nan
    p = write_synthetic_pbx(tmp_path / "legacy_and_nan.pbx", Xf, genes, obs_with_legacy, latent=Z, meta={"accession": "TEST", "flow": {"bad": 1}})
    a = fl.read_pbx(p, as_anndata=True)
    for forbidden in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert forbidden not in a.obs.columns and forbidden not in a.obsm
    assert "flow" not in a.uns.get("pbx", {})
    assert float(a.X.data[0]) == 1.75
    assert np.isnan(a.X.data[1])

    trunc = tmp_path / "truncated.pbx"
    trunc.write_bytes(p.read_bytes()[:-16])
    with pytest.raises(ValueError, match="Truncated"):
        fl.read_pbx(trunc)
