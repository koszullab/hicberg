"""numba kernels (kernels_v2) give the same results as the numpy versions of repeat_index_v2."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernels_v2 as kv          # noqa: E402
import repeat_index_v2 as ri     # noqa: E402


@pytest.mark.skipif(not kv.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("L", [5, 20, 21, 31, 32, 150, 2300, 50000])
def test_kernels_equal_numpy(L):
    rng = np.random.default_rng(L)
    for trial in range(10):
        c = rng.integers(0, 4, L).astype(np.uint8)
        if trial % 2 and L > 3:
            c[rng.integers(0, L, 1 + L // 500)] = 4
        for k in (21, 31):
            assert np.array_equal(ri._kmer_codes_np(c, k), kv.kmer_codes(c, k))
            assert np.array_equal(ri.kmer_hashes_np(c, k), kv.kmer_hashes(c, k))
        rc = np.where(c < 4, 3 - c, 4).astype(np.uint8)[::-1]      # non-contiguous view, as in score_bin
        assert np.array_equal(ri._kmer_codes_np(rc, 21), ri._kmer_codes(rc, 21))


@pytest.mark.skipif(not kv.HAVE_NUMBA, reason="numba not installed")
def test_score_bin_numba_equals_numpy(tmp_path):
    """RepeatIndex.score_bin with the numba core = the numpy version (scores and tied placements, in
    order), on unique, tandem (satellite-like) and reverse reads, with qualities, Ns and anchors."""
    rng = np.random.default_rng(3)
    g = rng.choice(list("ACGT"), 40000)
    unit = rng.choice(list("ACGT"), 37)
    g[10000:16000] = np.tile(unit, 6000 // 37 + 1)[:6000]           # tandem array
    g[25000:25600] = g[5000:5600]
    g[30000:30010] = "N"
    genome = tmp_path / "g.fa"
    genome.write_text(">chrA\n" + "".join(g) + "\n")
    ri.build_repeat_index(genome, tmp_path / "rix", log=lambda m: None)
    idx = ri.RepeatIndex(tmp_path / "rix")
    comp = bytes.maketrans(b"ACGTN", b"TGCAN")
    n = 0
    for start in list(range(0, 39800, 397)) + [10050, 12000, 15950, 29950]:
        for L in (40, 150):
            if start + L > 40000:
                continue
            read = bytearray("".join(g[start:start + L]).encode())
            for e in rng.integers(0, L, 2):
                read[e] = ord("ACGT"[(b"ACGT".find(bytes([read[e]])) + 1) % 4]) if read[e] != ord("N") else ord("A")
            for rd in (bytes(read), bytes(read).translate(comp)[::-1]):
                quals = bytes(rng.integers(35, 75, L).astype(np.uint8))
                anchor = "".join(g[start:start + L]).encode()
                for b in {(start // 2000) * 2000, max(0, start // 2000 - 1) * 2000}:
                    for kw in ({}, {"quals": quals}, {"anchor": anchor}, {"min_votes": 0.2}):
                        idx.no_numba = True
                        ref = idx.score_bin(rd, "chrA", b, **kw)
                        idx.no_numba = False
                        assert idx.score_bin(rd, "chrA", b, **kw) == ref, (start, L, b, kw)
                        n += 1
    assert n > 1000


@pytest.mark.skipif(not kv.HAVE_NUMBA, reason="numba not installed")
def test_lookup_numba_equals_numpy(tmp_path):
    """repeat_index_v2.lookup (numba: minimizers_core + lookup_count) = lookup_np, on reads of a toy genome with
    tandem and interspersed copies; the per-bin counters are left clean."""
    rng = np.random.default_rng(5)
    g = rng.choice(list("ACGT"), 60000)
    unit = rng.choice(list("ACGT"), 171)
    g[20000:30000] = np.tile(unit, 10000 // 171 + 1)[:10000]
    for s in (5000, 40000, 52000):
        g[s:s + 800] = g[1000:1800]
    genome = tmp_path / "g.fa"; genome.write_text(">chrA\n" + "".join(g) + "\n")
    ri.build_repeat_index(genome, tmp_path / "rix", log=lambda m: None)
    idx = ri.load_repeat_index(tmp_path / "rix")
    for start in range(0, 59800, 173):
        read = "".join(g[start:start + 150]).encode()
        for mf in (0.3, 0.8):
            a, b = ri.lookup_np(idx, read, mf), ri.lookup(idx, read, mf)
            assert all(np.array_equal(x, y) for x, y in zip(a, b)), (start, mf)
    assert idx["_cnt"].sum() == 0 and idx["_csum"].sum() == 0
