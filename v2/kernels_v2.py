"""
kernels_v2.py — numba versions of the inner loops of the index-only re-attribution (2026-12-01).

Same results as the numpy versions of repeat_index_v2 (tests/test_kernels_v2.py compares them), compiled
with numba when it is installed (HICBERG_NO_NUMBA=1 to disable): the numpy versions build k shifted copies
of each array (k = 21 or 31) and pay the numpy call overhead on short reads, millions of times per run.
  kmer_codes(codes, k)   forward 2-bit value of each k-mer (N -> -1)            (repeat_index_v2._kmer_codes)
  kmer_hashes(codes, k)  splitmix64 of each canonical k-mer (N -> INVALID)      (repeat_index_v2.kmer_hashes)
"""
import os

import numpy as np

INVALID = np.uint64(0xFFFFFFFFFFFFFFFF)

try:
    if os.environ.get("HICBERG_NO_NUMBA"):
        raise ImportError
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                                     # pragma: no cover
    HAVE_NUMBA = False

if HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def kmer_codes(codes, k):
        n = len(codes) - k + 1
        if n <= 0:
            return np.zeros(0, np.int64)
        out = np.empty(n, np.int64)
        mask = (np.int64(1) << (2 * k)) - 1
        v = np.int64(0)
        last_bad = -1                                   # position of the last N
        for i in range(len(codes)):
            c = np.int64(codes[i])
            if c >= 4:
                last_bad = i
                c = 0
            v = ((v << 2) | c) & mask
            j = i - k + 1
            if j >= 0:
                out[j] = -1 if last_bad >= j else v
        return out

    @njit(cache=True, nogil=True)
    def _splitmix64(x):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))

    @njit(cache=True, nogil=True)
    def kmer_hashes(codes, k):
        n = len(codes) - k + 1
        if n <= 0:
            return np.zeros(0, np.uint64)
        out = np.empty(n, np.uint64)
        mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
        shift = np.uint64(2 * (k - 1))
        f = np.uint64(0)
        r = np.uint64(0)
        last_bad = -1
        for i in range(len(codes)):
            c = np.uint64(codes[i])
            if codes[i] >= 4:
                last_bad = i
                c = np.uint64(0)
            f = ((f << np.uint64(2)) | c) & mask
            r = (r >> np.uint64(2)) | ((np.uint64(3) - c) << shift)
            j = i - k + 1
            if j >= 0:
                if last_bad >= j:
                    out[j] = INVALID
                else:
                    out[j] = _splitmix64(f if f < r else r)
        return out
else:                                                   # pragma: no cover
    kmer_codes = kmer_hashes = None


if HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def score_bin_core(ref_codes, a, r, rc, vote_f, vote_r, pen, k, min_votes):
        """Core of RepeatIndex.score_bin (same results, same order of the tied placements):
        diagonals voted by the exact k-mers of vote_f (forward) / vote_r (reverse) in ref_codes, kept if
        >= min_votes x the best vote; on each, the best-scoring segment of the read (r / rc), +2 match,
        -pen mismatch, -1 N. Returns (best score, 5' positions, is_reverse flags); best = INT64_MIN and
        empty arrays if no anchor / no overlap."""
        L = len(r)
        nref = len(ref_codes)
        ref = kmer_codes(ref_codes, k)
        order = np.argsort(ref, kind="mergesort")
        sref = ref[order]
        cand_votes = np.empty(0, np.int64)
        cand_diag = np.empty(0, np.int64)
        cand_rev = np.empty(0, np.bool_)
        for s in range(2):
            vs = vote_f if s == 0 else vote_r
            v = kmer_codes(vs, k)
            nd = 0
            diags = np.empty(0, np.int64)
            # count the matches first
            tot = 0
            for qi in range(len(v)):
                if v[qi] < 0:
                    continue
                lo = np.searchsorted(sref, v[qi], side="left")
                hi = np.searchsorted(sref, v[qi], side="right")
                tot += hi - lo
            if tot == 0:
                continue
            diags = np.empty(tot, np.int64)
            for qi in range(len(v)):
                if v[qi] < 0:
                    continue
                lo = np.searchsorted(sref, v[qi], side="left")
                hi = np.searchsorted(sref, v[qi], side="right")
                for t in range(lo, hi):
                    diags[nd] = order[t] - qi
                    nd += 1
            diags = np.sort(diags)
            # unique with counts (ascending diagonals)
            u = np.empty(nd, np.int64)
            c = np.empty(nd, np.int64)
            m = 0
            for t in range(nd):
                if m > 0 and diags[t] == u[m - 1]:
                    c[m - 1] += 1
                else:
                    u[m] = diags[t]
                    c[m] = 1
                    m += 1
            cand_votes = np.concatenate((cand_votes, c[:m]))
            cand_diag = np.concatenate((cand_diag, u[:m]))
            cand_rev = np.concatenate((cand_rev, np.full(m, s == 1)))
        best = np.iinfo(np.int64).min
        out_pos = np.empty(0, np.int64)
        out_rev = np.empty(0, np.bool_)
        if len(cand_votes) == 0:
            return best, out_pos, out_rev
        top = cand_votes.max()
        pos_l = np.empty(len(cand_votes), np.int64)
        rev_l = np.empty(len(cand_votes), np.bool_)
        n_out = 0
        have_best = False
        for ci in range(len(cand_votes)):
            if cand_votes[ci] < min_votes * top:
                continue
            d = cand_diag[ci]
            is_rev = cand_rev[ci]
            j0 = max(0, -d)
            j1 = min(L, nref - d)
            if j1 <= j0:
                continue
            # maximum subarray over j in [j0, j1): S[0] = 0, S[t + 1] = S[t] + sc(j0 + t)
            S = 0
            mn = 0                       # min of S[0..t]
            mn_idx = 0                   # last index reaching it
            bgain = np.iinfo(np.int64).min
            be = -1
            bst = 0
            for t in range(j1 - j0):
                j = j0 + t
                g = d + j
                rb = ref_codes[g]
                qb = rc[j] if is_rev else r[j]
                if rb == 4 or qb == 4:
                    sc = -1
                elif rb == qb:
                    sc = 2
                else:
                    sc = -(pen[L - 1 - j] if is_rev else pen[j])
                # m[t] = min(S[0..t]) with S = prefix before adding sc
                if S <= mn:
                    mn = S
                    mn_idx = t
                gain = S + sc - mn
                if gain > bgain:
                    bgain = gain
                    be = t
                    bst = mn_idx
                S += sc
            first = a + d + j0 + bst
            end = a + d + j0 + be + 1
            p = end if is_rev else first + 1
            if not have_best or bgain > best:
                best = bgain
                have_best = True
                n_out = 0
                pos_l[0] = p
                rev_l[0] = is_rev
                n_out = 1
            elif bgain == best:
                dup = False
                for q in range(n_out):
                    if pos_l[q] == p and rev_l[q] == is_rev:
                        dup = True
                        break
                if not dup:
                    pos_l[n_out] = p
                    rev_l[n_out] = is_rev
                    n_out += 1
        return best, pos_l[:n_out], rev_l[:n_out]
else:                                                   # pragma: no cover
    score_bin_core = None


if HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def minimizers_core(h, w):
        """Sorted unique positions of the (w, k) minimizers of a hash array (leftmost smallest hash of every window
        of w consecutive k-mers; INVALID never selected): same as repeat_index_v2.minimizers."""
        n = len(h)
        if n == 0:
            return np.zeros(0, np.int64)
        if n < w:
            best = 0
            for j in range(1, n):
                if h[j] < h[best]:
                    best = j
            if h[best] == INVALID:
                return np.zeros(0, np.int64)
            out = np.empty(1, np.int64); out[0] = best
            return out
        out = np.empty(n - w + 1, np.int64)
        m = 0
        last = -1
        for i in range(n - w + 1):
            best = i
            for j in range(i + 1, i + w):
                if h[j] < h[best]:
                    best = j
            if best != last:                      # windows advance left to right: positions are non-decreasing
                if h[best] != INVALID:
                    out[m] = best; m += 1
                last = best
        return out[:m]

    @njit(cache=True, nogil=True)
    def lookup_core(keys, offsets, bins, copies, hu, min_fraction):
        """Bins sharing >= min_fraction of the best bin's read minimizers (hu: sorted unique hashes of the read's
        minimizers): (bins ascending, shared, copies / shared), as repeat_index_v2.lookup."""
        nk = len(keys)
        tot = 0
        for h in hu:
            i = np.searchsorted(keys, h)
            if i < nk and keys[i] == h:
                tot += offsets[i + 1] - offsets[i]
        if tot == 0:
            return np.zeros(0, np.uint32), np.zeros(0, np.int64), np.zeros(0)
        b = np.empty(tot, np.int64); cp = np.empty(tot, np.float64)
        m = 0
        for h in hu:
            i = np.searchsorted(keys, h)
            if i < nk and keys[i] == h:
                for t in range(offsets[i], offsets[i + 1]):
                    b[m] = bins[t]; cp[m] = copies[t]; m += 1
        order = np.argsort(b, kind="mergesort")
        ub = np.empty(tot, np.int64); sh = np.zeros(tot, np.int64); cs = np.zeros(tot, np.float64)
        u = -1
        for t in order:
            if u < 0 or b[t] != ub[u]:
                u += 1; ub[u] = b[t]
            sh[u] += 1; cs[u] += cp[t]
        u += 1
        best = sh[:u].max()
        keep = np.zeros(u, np.bool_)
        for j in range(u):
            keep[j] = sh[j] >= min_fraction * best
        nkeep = keep.sum()
        ob = np.empty(nkeep, np.uint32); osh = np.empty(nkeep, np.int64); ow = np.empty(nkeep, np.float64)
        q = 0
        for j in range(u):
            if keep[j]:
                ob[q] = ub[j]; osh[q] = sh[j]; ow[q] = cs[j] / sh[j]; q += 1
        return ob, osh, ow
else:                                                   # pragma: no cover
    minimizers_core = lookup_core = None


if HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def lookup_count(keys, offsets, bins, copies, hu, min_fraction, cnt, csum):
        """lookup_core without the sort of all the (minimizer, bin) entries: counts in dense per-bin arrays cnt
        (int64) / csum (float64) of the genome's size, all zero on entry and reset on exit (reused by the
        caller); only the bins touched are sorted. Same output as lookup_core / repeat_index_v2.lookup."""
        nk = len(keys)
        touched = np.empty(64, np.int64)
        nt = 0
        for h in hu:
            i = np.searchsorted(keys, h)
            if i < nk and keys[i] == h:
                for t in range(offsets[i], offsets[i + 1]):
                    bb = np.int64(bins[t])
                    if cnt[bb] == 0:
                        if nt == len(touched):
                            nw = np.empty(2 * nt, np.int64); nw[:nt] = touched; touched = nw
                        touched[nt] = bb; nt += 1
                    cnt[bb] += 1; csum[bb] += copies[t]
        if nt == 0:
            return np.zeros(0, np.uint32), np.zeros(0, np.int64), np.zeros(0)
        tb = np.sort(touched[:nt])
        best = 0
        for bb in tb:
            if cnt[bb] > best:
                best = cnt[bb]
        nkeep = 0
        for bb in tb:
            if cnt[bb] >= min_fraction * best:
                nkeep += 1
        ob = np.empty(nkeep, np.uint32); osh = np.empty(nkeep, np.int64); ow = np.empty(nkeep, np.float64)
        q = 0
        for bb in tb:
            if cnt[bb] >= min_fraction * best:
                ob[q] = bb; osh[q] = cnt[bb]; ow[q] = csum[bb] / cnt[bb]; q += 1
            cnt[bb] = 0; csum[bb] = 0.0
        return ob, osh, ow
else:                                                   # pragma: no cover
    lookup_count = None
