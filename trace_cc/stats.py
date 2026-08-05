"""Resampling and exact tests. Standard library only, no SciPy.

The paired tests are exact rather than Monte-Carlo: burden values live on a coarse
rational grid, so for small n the whole sign-flip null is obtained by integer
convolution instead of sampling, and the p-value carries no simulation noise.

Bootstrap seeds are fixed (``trace_cc.verifier.BOOTSTRAP_SEED``), so every interval
is reproducible bit for bit.
"""
from __future__ import annotations

import random
from fractions import Fraction
from math import comb

from .verifier import BOOTSTRAP_SEED

NBOOT = 10000


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not s:
        return None
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def boot_mean_ci(xs, n=NBOOT, seed=BOOTSTRAP_SEED):
    """(mean, lo95, hi95) by percentile bootstrap over the units in ``xs``."""
    if not xs:
        return None, None, None
    rnd = random.Random(seed)
    m = sum(xs) / len(xs)
    draws = sorted(sum(xs[rnd.randrange(len(xs))] for _ in xs) / len(xs)
                   for _ in range(n))
    return m, draws[int(0.025 * n)], draws[int(0.975 * n) - 1]


def paired_boot_ci(diffs, n=NBOOT, seed=BOOTSTRAP_SEED, stat=None):
    """Percentile CI for a statistic of paired differences, resampling pairs."""
    stat = stat or (lambda xs: sum(xs) / len(xs))
    rnd = random.Random(seed)
    out = sorted(stat([diffs[rnd.randrange(len(diffs))] for _ in diffs])
                 for _ in range(n))
    return [out[int(0.025 * n)], out[int(0.975 * n) - 1]]


def exact_sign_test(diffs) -> dict:
    """Two-sided exact binomial sign test; zeros dropped, as is standard."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "n_positive": 0, "p_two_sided": 1.0}
    pos = sum(1 for d in nz if d > 0)
    tail = sum(comb(n, i) for i in range(0, min(pos, n - pos) + 1))
    return {"n_nonzero": n, "n_positive": pos,
            "p_two_sided": min(1.0, 2 * tail / (2 ** n))}


def exact_permutation_test(diffs) -> dict:
    """Exact sign-flip permutation test on the paired mean.

    The null flips each paired difference's sign independently, giving 2^n
    equally likely sums. Differences are placed on an integer grid and the null
    distribution is convolved exactly, so this is a true exact p-value.
    """
    scale = 3
    ints = []
    for d in diffs:
        f = Fraction(d).limit_denominator(1000) * scale
        if f.denominator != 1:                        # need a finer grid
            # scale must be folded into a single int before multiplying: writing
            # d * 3 * 5 instead of d * 15 rounds differently for some floats and
            # shifts a grid point, which moves the p-value.
            scale *= f.denominator
            return _perm_core([int(round(x * scale)) for x in diffs], diffs)
        ints.append(int(f))
    return _perm_core(ints, diffs)


def _perm_core(ints, diffs) -> dict:
    obs = sum(ints)
    dist = {0: 1}
    for v in ints:
        nd: dict[int, int] = {}
        for s, c in dist.items():
            nd[s + v] = nd.get(s + v, 0) + c
            nd[s - v] = nd.get(s - v, 0) + c
        dist = nd
    total = sum(dist.values())
    ge = sum(c for s, c in dist.items() if abs(s) >= abs(obs))
    return {"observed_sum": sum(diffs), "n_permutations": total,
            "p_two_sided": ge / total,
            "method": "exact sign-flip permutation over 2^n outcomes, "
                      "computed by convolution on the integer grid"}


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties at 0.5. pos = failures, neg = controls.

    Appendix statistic only. The primary question is not whether a score
    classifies a trajectory as failed, but whether failures accumulate more
    burden within matched pairs.
    """
    if not pos or not neg:
        return None
    tot = 0.0
    for a in pos:
        for b in neg:
            tot += 1.0 if a > b else (0.5 if a == b else 0.0)
    return tot / (len(pos) * len(neg))


def boot_two_sample_ci(pos, neg, stat, n=NBOOT, seed=BOOTSTRAP_SEED):
    """Percentile CI for a two-sample statistic, resampling each group."""
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        p = [pos[rnd.randrange(len(pos))] for _ in pos]
        q = [neg[rnd.randrange(len(neg))] for _ in neg]
        v = stat(p, q)
        if v is not None:
            out.append(v)
    if not out:
        return [None, None]
    out.sort()
    return [out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]]
