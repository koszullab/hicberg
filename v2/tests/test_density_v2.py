"""Tests for density_v2.py."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import generic_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import density_v2 as dn  # noqa: E402


def _slow_nanmean(values):        # the v1 callback (hicberg.utils.nanmean_filter)
    vals = values[~np.isnan(values)]
    return np.mean(vals) if len(vals) > 0 else np.nan


@pytest.mark.parametrize("shape, size", [((30, 30), 5), ((12, 40), 7), ((4, 4), 15), ((3, 50), 45)])
def test_fast_nanmean_filter_equals_generic_filter(shape, size):
    rng = np.random.default_rng(0)
    z = rng.random(shape)
    z[rng.random(shape) < 0.3] = np.nan
    slow = generic_filter(z, _slow_nanmean, size=size, mode="mirror")
    np.testing.assert_allclose(dn.nanmean_filter(z, size), slow, rtol=1e-10, equal_nan=True)


def test_iterative_fill_only_fills_holes():
    z = np.ones((20, 20)) * 2.0
    z[5:8, 5:8] = np.nan
    z[0, 0] = 7.0
    out = dn.iterative_fill(z, 3)
    assert not np.isnan(out).any()
    assert out[0, 0] == 7.0 and out[10, 10] == 2.0


def test_detrend_intra_mean_of_positive_values_per_diagonal():
    mat = np.array([[4., 2., 0.],
                    [2., 6., 1.],
                    [0., 1., np.nan]])
    out = dn.detrend_intra(mat)
    # diagonal 0: positives 4, 6 → mean 5 ; diagonal 1: 2, 1, 2, 1 → 1.5 ; diagonal 2: none
    np.testing.assert_allclose(out[0, 0], 4 / 5)
    np.testing.assert_allclose(out[1, 2], 1 / 1.5)
    assert out[0, 2] == 0 and np.isnan(out[2, 2])


def test_detrend_intra_caps_large_values_to_one():
    mat = np.full((5, 5), 1.0)
    mat[0, 4] = mat[4, 0] = 1000.0     # diagonal 4: only these two → ratio 1 (not capped)
    mat[1, 2] = 100.0                  # diagonal 1: mean of (1,1,1,1,100,1,1,1) → ratio ≈ 7.8
    out = dn.detrend_intra(mat, max_val=5)
    assert out[1, 2] == 1.0            # >= max_val → 1
    assert out[0, 4] == pytest.approx(1.0)


def test_contact_matrix_counts_and_symmetry(tmp_path):
    pairs = tmp_path / "x.pairs"
    pairs.write_text(
        "## pairs format v1.0\n"
        "r1\tchrA\t1\tchrA\t150\t+\t-\n"       # bins 0 and 1 (bin_size 100)
        "r2\tchrA\t150\tchrA\t1\t-\t+\n"       # same contact, other order
        "r3\tchrA\t100\tchrB\t50\t+\t+\n"      # chrA bin 0 (v2 binning) – chrB bin 0
        "r4\tchrA\t250\tchrA\t250\t+\t-\n"     # diagonal, last (partial) bin 2
    )
    sizes = {"chrA": 250, "chrB": 100}
    m = dn.contact_matrix(pairs, sizes, 100).toarray()
    assert m.shape == (4, 4)                    # 3 bins (ceil) + 1
    assert m[0, 1] == m[1, 0] == 2
    assert m[0, 3] == m[3, 0] == 1
    assert m[2, 2] == 1                         # diagonal counted once
    assert np.array_equal(m, m.T)


def test_unbiased_keeps_zeros_and_averages_one():
    rng = np.random.default_rng(0)
    mat = rng.poisson(0.15, (60, 60)).astype(float)       # sparse, ~86% zeros
    mat = np.triu(mat) + np.triu(mat, 1).T
    exp_d, _ = dn.expected_unbiased(mat, True, log_pool=None)          # per diagonal
    with np.errstate(divide="ignore", invalid="ignore"):
        oe = np.where(exp_d > 0, mat / exp_d, np.nan)
    dist = np.abs(np.subtract.outer(np.arange(60), np.arange(60)))
    empty_diag = np.array([np.diagonal(mat, k).sum() == 0 for k in range(60)])[dist]
    assert np.all(oe[(mat == 0) & ~empty_diag] == 0)       # zeros stay zeros
    assert np.all(np.isnan(oe[empty_diag]))                 # no expected → NaN (filled later)
    for k in range(0, 50):
        diag = np.diagonal(oe, k)
        if np.nansum(np.diagonal(mat, k)) > 0:
            assert np.nanmean(diag) == pytest.approx(1.0)
    # default: diagonals pooled in log-distance groups → no NaN on an empty
    # diagonal whose group has contacts, and the whole matrix averages 1
    pooled = dn.obs_exp_unbiased(mat, intra=True)
    assert np.isnan(pooled).sum() < np.isnan(oe).sum()
    assert np.nanmean(pooled[np.triu_indices(60)]) == pytest.approx(1.0, abs=0.1)


def test_sparse_trans_block_not_inflated():
    rng = np.random.default_rng(1)
    mat = rng.poisson(0.13, (200, 300)).astype(float)      # like yeast trans at 2 kb
    v1 = dn.block_density(mat, intra=False, method="v1")
    ub = dn.block_density(mat, intra=False, method="unbiased")
    assert np.median(v1) > 1.6                              # v1: ≈ 1 + fraction of zeros
    assert np.median(ub) == pytest.approx(1.0, abs=0.1)


def test_unbiased_bad_bins_filled():
    mat = np.full((40, 40), 3.0)
    mat[10:13, :] = np.nan
    mat[:, 10:13] = np.nan
    d = dn.block_density(mat, intra=True, patch_small=5, patch_large=9, method="unbiased")
    assert np.isfinite(d).all()
    np.testing.assert_allclose(d, 1.0)


def test_masked_bins_neutral_not_extrapolated():
    # a masked band (no unique data, e.g. a satellite array) between flanks depleted relative to
    # the rest of the chromosome: the smoothing used to extrapolate the flank value (< 1) into
    # the band while the diagonal was forced to 1; the band must now be neutral (1)
    n = 100
    k = np.arange(n)
    d = np.abs(np.subtract.outer(k, k))
    f = np.where((k >= 30) & (k < 70), 0.4, 1.0)
    rng = np.random.default_rng(0)
    mat = rng.poisson(2000.0 / (1 + d) * np.where(d > 0, np.outer(f, f), 1.0)).astype(float)
    mat[40:60, :] = np.nan
    mat[:, 40:60] = np.nan
    out = dn.block_density(mat, intra=True, method="unbiased", smoothing="gaussian", n_min=50,
                           masked="neutral")
    np.testing.assert_allclose(out[40:60, :], 1.0)
    np.testing.assert_allclose(out[:, 40:60], 1.0)
    assert np.median(out[30:40, 0:20]) < 0.85         # the flanks keep their measured depletion
    assert np.isfinite(out).all()


def test_block_density_neutral_on_uniform_matrix():
    mat = np.full((30, 30), 5.0)
    d = dn.block_density(mat, intra=True, patch_small=3, patch_large=5)
    np.testing.assert_allclose(d, 1.0)
    d = dn.block_density(np.full((10, 20), 5.0), intra=False, patch_small=3, patch_large=5)
    np.testing.assert_allclose(d, 1.0)


def test_adaptive_filter_small_window_where_dense():
    counts = np.full((100, 100), 0.1)          # sparse background
    counts[45:55, 45:55] = 20.0                # dense peak (like CEN-CEN)
    z = counts / counts.mean()
    out, chosen = dn.adaptive_filter(z, counts, windows=(5, 11, 21, 45), n_min=100)
    assert chosen[50, 50] == 5                 # 25 px × 20 ≥ 100
    assert chosen[5, 5] == 45                  # background never reaches 100 → largest
    fixed = dn.nanmean_filter(z, 45)
    assert out[50, 50] > 3 * fixed[50, 50]     # the peak is not diluted


def test_adaptive_density_unbiased_peak():
    rng = np.random.default_rng(0)
    lam = np.full((150, 200), 0.13)
    lam[70:80, 95:105] = 3.0                   # centromere-like enrichment
    mat = rng.poisson(lam).astype(float)
    fixed = dn.block_density(mat, intra=False, method="unbiased", smoothing="fixed")
    adapt = dn.block_density(mat, intra=False, method="unbiased", smoothing="adaptive")
    assert np.median(adapt) == pytest.approx(np.median(fixed), abs=0.15)   # neutral background kept
    assert adapt[75, 100] > 2 * fixed[75, 100]                              # sharper peak


def test_weights_one_change_nothing():
    rng = np.random.default_rng(2)
    mat = rng.poisson(2.0, (30, 30)).astype(float)
    mat = np.triu(mat) + np.triu(mat, 1).T
    np.testing.assert_allclose(dn.obs_exp_unbiased(mat, True, np.ones(30), np.ones(30)),
                               dn.obs_exp_unbiased(mat, True), equal_nan=True)
    t = rng.poisson(0.5, (10, 20)).astype(float)
    np.testing.assert_allclose(dn.obs_exp_unbiased(t, False, np.ones(10), np.ones(20)),
                               dn.obs_exp_unbiased(t, False), equal_nan=True)


def test_short_last_bin_not_depleted_with_weights():
    # uniform contact rate per bp; last bin only 25% wide → its counts are ×0.25
    w = np.r_[np.ones(39), 0.25]
    mat = 40.0 * np.outer(w, w)
    plain = dn.obs_exp_unbiased(mat, True)
    weighted = dn.obs_exp_unbiased(mat, True, w, w)
    assert plain[10, 39] < 0.5                      # seen as depleted without weights
    np.testing.assert_allclose(weighted, 1.0)       # neutral with weights
    t = 10.0 * np.outer(np.ones(8), w)
    np.testing.assert_allclose(dn.obs_exp_unbiased(t, False, np.ones(8), w), 1.0)


def test_bin_weights(tmp_path):
    p = tmp_path / "mappability.npy"
    np.save(p, {"chrA": np.array([1.0, 0.5, 0.8])})
    np.testing.assert_allclose(dn.bin_weights(p, {"chrA": 450}, 200), [1.0, 0.5, 0.8 * 50 / 200])


def test_obs_exp_binned():
    rng = np.random.default_rng(3)
    t = rng.poisson(0.13, (40, 60)).astype(float)          # sparse trans block
    t[5, :] = np.nan                                         # excluded bin
    b = dn.obs_exp_binned(t, False, k=5)
    assert b.shape == (8, 12)
    # sum obs / sum exp: the mean over blocks weighted by expected is exactly 1
    exp, defined = dn.expected_unbiased(t, False)
    np.testing.assert_allclose(np.nansum(b * dn.block_sum(exp, 5)) / exp.sum(), 1.0)
    np.testing.assert_allclose(dn.obs_exp_binned(t, False, k=1), dn.obs_exp_unbiased(t, False),
                               equal_nan=True)


def test_contact_matrix_split_halves_sum_to_full(tmp_path):
    pairs = tmp_path / "x.pairs"
    rng = np.random.default_rng(4)
    lines = ["## pairs format v1.0"]
    for k in range(500):
        c1, c2 = rng.choice(["chrA", "chrB"], 2)
        lines.append(f"r{k}\t{c1}\t{rng.integers(1, 1000)}\t{c2}\t{rng.integers(1, 1000)}\t+\t-")
    pairs.write_text("\n".join(lines) + "\n")
    sizes = {"chrA": 1000, "chrB": 1000}
    full, (h0, h1) = dn.contact_matrix(pairs, sizes, 100, split_halves=True)
    assert (full != dn.contact_matrix(pairs, sizes, 100)).nnz == 0
    assert (full != h0 + h1).nnz == 0
    assert 0.35 < h0.sum() / full.sum() < 0.65


def test_reproducible_n_min_on_pure_noise_and_structure():
    from scipy import sparse
    rng = np.random.default_rng(5)

    def halves_from(rate):
        out = []
        for _ in range(2):
            u = sparse.triu(sparse.csr_matrix(rng.poisson(rate).astype(np.int64)))
            out.append((u + u.T - sparse.diags(u.diagonal())).tocsr())
        return out

    sizes = {"chrA": 6000, "chrB": 6000}
    # flat rate: fluctuations are pure noise → never reproducible → largest threshold
    best, part = dn.reproducible_n_min(halves_from(np.full((120, 120), 0.5)), sizes, 100,
                                       grid=(10, 50, 400))
    assert best == {"intra": 400, "trans": 400}
    # strong fine structure (checkerboard of 10-bin patches): reproducible at small thresholds
    rate = np.full((120, 120), 2.0)
    blocks = (np.add.outer(np.arange(120) // 10, np.arange(120) // 10) % 2).astype(bool)
    rate[blocks] = 20.0
    best, part = dn.reproducible_n_min(halves_from(rate), sizes, 100, grid=(10, 50, 400), target=0.8)
    assert best["trans"] < 400 and part["trans"][10] > 0.8


def test_adaptive_filter_shrinks_sparse_pixels_towards_one():
    rng = np.random.default_rng(0)
    n = 60
    expected = np.full((n, n), 0.01)                       # 0.01 contact expected per pixel
    counts = rng.poisson(expected * 3).astype(float)       # 3× enriched but very sparse
    z = np.divide(counts, expected)
    old, _ = dn.adaptive_filter(z, counts, windows=(1, 5), n_min=200)
    new, chosen = dn.adaptive_filter(z, counts, windows=(1, 5), n_min=200, expected=expected)
    assert np.nanmax(old) > 10                             # noise of the previous fallback
    assert (chosen == 0).all()                             # no window reaches 200 contacts
    assert 0.9 < new.min() and new.max() < 1.2             # shrunk towards 1
    # dense: same as before (n_min reached), shrinkage not used
    dense = rng.poisson(np.full((n, n), 50.0)).astype(float)
    a, _ = dn.adaptive_filter(dense / 50, dense, windows=(1, 5), n_min=200)
    b, _ = dn.adaptive_filter(dense / 50, dense, windows=(1, 5), n_min=200,
                              expected=np.full((n, n), 50.0))
    np.testing.assert_allclose(a, b)


def test_data_density_bin_size():
    L = 10_000_000
    xs = {"c": np.array([0, 1_000, 10_000, 100_000, 1_000_000])}
    dense = {"c": np.array([[1e6, 1e6, 1e6, 1e6, 1e6]] * 4)}
    sparse_ = {"c": np.array([[1e2, 1e2, 1e2, 1e1, 1e1]] * 4)}
    b, fb = dn.data_density_bin_size(dense, xs, {"c": L}, 2000)
    assert b == 2000 and fb == 0
    b2, fb2 = dn.data_density_bin_size(sparse_, xs, {"c": L}, 2000)
    assert b2 > 2000 and fb2 <= 0.05


def test_adaptive_gaussian_recovers_enrichment_without_blocks():
    rng = np.random.default_rng(2)
    n = 120
    expected = np.full((n, n), 0.5)
    truth = np.ones((n, n))
    truth[30:60, 70:100] = 2.0                               # a 2x enriched domain
    counts = rng.poisson(expected * truth).astype(float)
    d, sig = dn.adaptive_gaussian(counts, expected, n_min=200)
    assert d[40:50, 80:90].mean() == pytest.approx(2.0, rel=0.2)
    assert d[90:110, 5:25].mean() == pytest.approx(1.0, rel=0.15)
    # continuous: no jump larger than the noise between neighbouring pixels
    assert np.nanmax(np.abs(np.diff(np.log2(d[90:110, 5:25]), axis=1))) < 0.2
    # shrinkage where no kernel reaches n_min (tiny block)
    tiny, s2 = dn.adaptive_gaussian(np.zeros((4, 4)), np.full((4, 4), 0.01), n_min=200)
    assert (s2 == 0).all() and ((tiny > 0.9) & (tiny <= 1.0)).all()   # no contact → ≈ 1


def test_cap_outlier_pixels():
    counts = np.array([[104.0, 1.0], [300.0, 15.0]])
    expected = np.array([[0.012, 0.01], [5.0, 0.01]])
    out = dn.cap_outlier_pixels(counts, expected)
    assert out[0, 0] == 20                      # jackpot: capped
    assert out[1, 0] == 300                     # near diagonal: 300 < 100 x 5
    assert out[1, 1] == 15 and out[0, 1] == 1   # below the absolute cap


def test_contact_matrix_min_cis_distance(tmp_path):
    p = tmp_path / "u.pairs"
    p.write_text("## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n"
                 "a\tchrA\t1000\tchrA\t1500\t+\t-\n"      # 500 bp: left out
                 "b\tchrA\t1000\tchrA\t9000\t+\t-\n"      # 8 kb: kept
                 "c\tchrA\t1000\tchrB\t1200\t+\t-\n")     # trans: kept
    sizes = {"chrA": 20000, "chrB": 20000}
    full = dn.contact_matrix(p, sizes, 2000)
    cut = dn.contact_matrix(p, sizes, 2000, min_cis_distance=5000)
    assert full.sum() - full.diagonal().sum() / 2 > cut.sum() - cut.diagonal().sum() / 2
    assert cut[0, 0] == 0 and cut[0, 4] == 1 and cut[0, 10] == 1


def test_block_density_informative_diagonal():
    n = 40
    k = np.arange(n)
    mat = (1000.0 / (1 + np.abs(np.subtract.outer(k, k)))).copy()
    mat[np.arange(10), np.arange(10)] *= 3                  # a compact domain on the diagonal
    one = dn.block_density(mat, intra=True, method="unbiased", smoothing="gaussian", n_min=50)
    inf = dn.block_density(mat, intra=True, method="unbiased", smoothing="gaussian", n_min=50,
                           diag="informative")
    np.testing.assert_allclose(np.diag(one), 1.0)
    assert np.diag(inf)[:10].mean() > np.diag(inf)[20:].mean()


def test_fill_masked_by_diagonal_follows_the_distance():
    # density decreasing with the distance, a masked band: the band takes, at each distance,
    # the value of the flanks at that distance (no isotropic blob)
    n = 30
    k = np.arange(n)
    d = np.abs(np.subtract.outer(k, k))
    z = 2.0 / (1 + d)
    bad = np.zeros(n, bool)
    bad[10:20] = True
    zz = z.copy()
    zz[10:20, :] = 99.0
    zz[:, 10:20] = 99.0
    out = dn.fill_masked_by_diagonal(zz, bad)
    full = np.array([(~bad[:n - k] | False).any() and (~(bad[:n - k] | bad[k:])).any() for k in range(n)])
    keep = full[d]                                       # diagonals with measured pixels: exact
    np.testing.assert_allclose(out[keep], z[keep])
    np.testing.assert_allclose(out[~keep], z[~keep], rtol=0.05)   # fully masked diagonal (d = 10):
    np.testing.assert_allclose(out, out.T)                         # mean of its neighbours


def test_fill_masked_lines_trans_band():
    """Trans block with masked bands of rows and columns: filled between the mean profiles of the
    flanks; the band x band corner takes the flank x flank values (2026-12-01)."""
    import density_v2 as dv
    z = np.ones((20, 12))
    z[0:5, :] = 2.0                         # flank above the masked rows 5-14
    z[15:20, :] = 4.0                       # flank below
    bad_r = np.zeros(20, bool); bad_r[5:15] = True
    bad_c = np.zeros(12, bool); bad_c[4:8] = True
    z[bad_r, :] = 1.0; z[:, bad_c] = 1.0
    z[0:5, 0:4] = 6.0; z[0:5, 8:12] = 6.0   # flank x flank enriched
    out = dv.fill_masked_lines(z, bad_r, bad_c, flank=5)
    t = np.arange(1, 11) / 11
    assert np.allclose(out[5:15, 0], (1 - t) * 6.0 + t * 4.0)       # between the two flank means
    assert np.allclose(out[0:5, 4:8], 6.0)                           # flank rows x masked columns
    assert (out[5:15, 4:8] > 1.5).all()                              # corner no longer 1
    assert np.allclose(out[~bad_r][:, ~bad_c], z[~bad_r][:, ~bad_c])
    edge = np.zeros(20, bool); edge[:3] = True                       # band at the chromosome end
    out2 = dv.fill_masked_lines(np.arange(240, dtype=float).reshape(20, 12), edge, np.zeros(12, bool), flank=2)
    assert np.allclose(out2[0], np.arange(240, dtype=float).reshape(20, 12)[3:5].mean(axis=0))


def test_fill_masked_lines_skips_poorly_mappable_rows():
    """Rows with a low mappable weight (islands inside a band) are filled too and are not used as
    anchors: the band takes the values of the well-mappable flanks."""
    import density_v2 as dv
    z = np.ones((9, 3)); z[0] = 2.0; z[8] = 4.0
    bad = np.zeros(9, bool); bad[1:4] = True; bad[5:8] = True       # row 4: island inside the band
    w = np.ones(9); w[4] = 0.05
    out = dv.fill_masked_lines(z, bad, np.zeros(3, bool), w, None, flank=1)
    assert np.allclose(out[1:8, 0], 2 + 2 * np.arange(1, 8) / 8)     # one run 1-7 between rows 0 and 8


def test_fill_masked_lines_merges_islands_of_large_bands_only():
    """A small mappable island inside a large band is filled (merged); the mappable rows between small
    runs (segmental duplications) are kept."""
    import density_v2 as dv
    z = np.arange(200, dtype=float)[:, None] * np.ones((1, 2))
    bad = np.zeros(200, bool)
    bad[20:60] = True; bad[63:100] = True              # large band with a 3-row island (60-62)
    bad[150:153] = True; bad[156:159] = True           # two small runs, 3 rows apart
    out = dv.fill_masked_lines(z, bad, np.zeros(2, bool), flank=5, gap=10, big=20)
    assert not np.allclose(out[60:63, 0], z[60:63, 0])  # island filled
    assert np.allclose(out[153:156, 0], z[153:156, 0])  # rows between the small runs kept


def test_correct_density_blocks(tmp_path):
    """Block correction: the bins of interval a x interval b (and the mirror of an intra block) are multiplied."""
    import density_v2 as dn
    maps = {("c1", "c1"): np.ones((10, 10)), ("c1", "c2"): np.ones((10, 5)), ("c2", "c2"): np.ones((5, 5))}
    t = tmp_path / "b.tsv"
    t.write_text("# test\nc1\t0\t200\tc1\t500\t700\t3\nc2\t0\t100\tc1\t900\t1000\t0.5\n")
    n = dn.correct_density_blocks(maps, ["c1", "c2"], 100, dn.read_density_blocks(t))
    m = maps[("c1", "c1")]
    assert m[0, 5] == 3 and m[6, 1] == 3 and m[0, 0] == 1 and m[2, 5] == 1
    assert maps[("c1", "c2")][9, 0] == 0.5 and maps[("c1", "c2")][8, 0] == 1    # swapped order handled
    assert n == 2 * 2 * 2 + 1
