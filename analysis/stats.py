"""JISA v2 statistics module (Phase A5).

Inference unit = held-out Test participant (n = 10). The 90 ordered
train/cal/test splits are averaged within Test participant first (9
calibration assignments each) and are never treated as independent units.

Functions
---------
participant_macro(rows, value)          split rows -> {participant: mean over its 9 splits}
signflip_exact(d, alternative)          exact sign-flip randomisation p (2^n patterns)
holm(pvals)                             Holm step-down adjusted p-values
bootstrap_ci(d, seed)                   participant-level percentile CI of the mean
paired_contrast(a, b, ...)              full record for a paired participant contrast
noninferiority_log_ratio(fa, fb, ...)   one-sided log-ratio non-inferiority (FPR)
two_way_cluster_bootstrap(...)          descriptive CI resampling test AND calibration participants

The 2x2 kit's signflip_exact / ci reproduce exactly via
signflip_exact(d, "two-sided") and bootstrap_ci(d, seed, n_boot=5000, method="kit").
"""
from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

EPS = 1e-12


def test_participant(split: str) -> str:
    return split.split("__cal_")[0].removeprefix("test_")


def cal_participant(split: str) -> str:
    return split.split("__cal_")[1]


def participant_macro(rows: Iterable[Mapping], value: str, *, expect_per_participant: int | None = 9):
    g = defaultdict(list)
    for r in rows:
        g[test_participant(r["split"])].append(float(r[value]))
    if expect_per_participant is not None:
        bad = {p: len(v) for p, v in g.items() if len(v) != expect_per_participant}
        if bad:
            raise ValueError(f"participant macro incomplete: {bad}")
    return {p: statistics.mean(v) for p, v in sorted(g.items())}


def signflip_exact(d: Sequence[float], alternative: str = "two-sided") -> float:
    """Exact sign-flip p-value for H0: distribution of d symmetric about 0."""
    d = [float(x) for x in d]
    n = len(d)
    if n == 0 or n > 20:
        raise ValueError("exact enumeration requires 1 <= n <= 20")
    obs = sum(d) / n
    cnt = 0
    for signs in itertools.product((-1, 1), repeat=n):
        v = sum(x * s for x, s in zip(d, signs)) / n
        if alternative == "two-sided":
            cnt += abs(v) >= abs(obs) - 1e-14
        elif alternative == "greater":
            cnt += v >= obs - 1e-14
        elif alternative == "less":
            cnt += v <= obs + 1e-14
        else:
            raise ValueError(alternative)
    return cnt / 2 ** n


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def bootstrap_ci(d: Sequence[float], seed: int, n_boot: int = 10000, level: float = 0.95,
                 method: str = "percentile") -> tuple[float, float]:
    """Participant-level percentile bootstrap CI of the mean.

    method="kit" reproduces the 2x2 kit's ci() (index-based percentile)."""
    rng = random.Random(seed)
    n = len(d)
    vals = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    if method == "kit":
        return vals[int(lo_q * (len(vals) - 1))], vals[int(hi_q * (len(vals) - 1))]
    # linear-interpolated percentile
    def q(p):
        x = p * (len(vals) - 1)
        lo = math.floor(x)
        hi = min(lo + 1, len(vals) - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (x - lo)
    return q(lo_q), q(hi_q)


def paired_contrast(a: Mapping[str, float], b: Mapping[str, float], *, seed: int,
                    alternative: str = "two-sided", scale: float = 100.0, n_boot: int = 10000) -> dict:
    """a - b per participant. Returns mean/median (scaled, e.g. pp), CI, wins, p."""
    ps = sorted(a)
    if sorted(b) != ps:
        raise ValueError("participant sets differ")
    d = [a[p] - b[p] for p in ps]
    lo, hi = bootstrap_ci(d, seed, n_boot=n_boot)
    sd = statistics.stdev(d) if len(d) > 1 else float("nan")
    return dict(
        n_participants=len(d), mean_delta=statistics.mean(d) * scale,
        median_delta=statistics.median(d) * scale, sd_delta=sd * scale,
        dz=(statistics.mean(d) / sd) if sd and sd > 0 else float("nan"),
        ci95_low=lo * scale, ci95_high=hi * scale,
        wins=sum(x > EPS for x in d), ties=sum(abs(x) <= EPS for x in d), losses=sum(x < -EPS for x in d),
        p_signflip=signflip_exact(d, alternative), alternative=alternative,
        per_participant={p: x * scale for p, x in zip(ps, d)},
    )


def noninferiority_log_ratio(f_new: Mapping[str, float], f_ref: Mapping[str, float], *,
                             margin_ratio: float = 1.25, floor: float = 1e-4, seed: int = 0) -> dict:
    """One-sided non-inferiority of an FPR: H0 mean log(f_new/f_ref) >= log(margin).

    Unit-level log-ratios with a floor (FPR 0 -> floor) are shifted by log(margin)
    and tested with an exact one-sided sign-flip ('less') when n <= 20, otherwise
    a one-sided t-test (n large, e.g. external users)."""
    us = sorted(f_new)
    if sorted(f_ref) != us:
        raise ValueError("unit sets differ")
    lr = [math.log(max(f_new[u], floor) / max(f_ref[u], floor)) for u in us]
    shifted = [x - math.log(margin_ratio) for x in lr]
    if len(us) <= 20:
        p = signflip_exact(shifted, "less")
        test = "exact_signflip_one_sided"
    else:
        from scipy import stats as st
        res = st.ttest_1samp(shifted, 0.0, alternative="less")
        p = float(res.pvalue)
        test = "one_sample_t_one_sided"
    lo, hi = bootstrap_ci(lr, seed)
    return dict(n_units=len(us), mean_log_ratio=statistics.mean(lr),
                geometric_ratio=math.exp(statistics.mean(lr)), ci95_ratio=(math.exp(lo), math.exp(hi)),
                margin_ratio=margin_ratio, p_noninferiority=p, test=test, floor=floor)


def two_way_cluster_bootstrap(rows: Sequence[Mapping], value_a: str, value_b: str | None = None, *,
                              seed: int = 0, n_boot: int = 5000, scale: float = 100.0) -> dict:
    """Descriptive only. Resample Test participants and calibration participants
    independently (with replacement), keep splits whose (test, cal) pair is
    drawn, weight by multiplicity. Statistic = mean(value_a - value_b) over splits."""
    tests = sorted({test_participant(r["split"]) for r in rows})
    cals = sorted({cal_participant(r["split"]) for r in rows})
    cell = defaultdict(list)
    for r in rows:
        v = float(r[value_a]) - (float(r[value_b]) if value_b else 0.0)
        cell[(test_participant(r["split"]), cal_participant(r["split"]))].append(v)
    cellmean = {k: statistics.mean(v) for k, v in cell.items()}
    rng = random.Random(seed)
    stats_ = []
    for _ in range(n_boot):
        tw = defaultdict(int)
        cw = defaultdict(int)
        for _ in tests:
            tw[rng.choice(tests)] += 1
        for _ in cals:
            cw[rng.choice(cals)] += 1
        num = den = 0.0
        for (t, c), v in cellmean.items():
            w = tw.get(t, 0) * cw.get(c, 0)
            num += w * v
            den += w
        if den > 0:
            stats_.append(num / den)
    stats_.sort()
    point = statistics.mean(cellmean.values())
    lo = stats_[int(0.025 * (len(stats_) - 1))]
    hi = stats_[int(0.975 * (len(stats_) - 1))]
    return dict(point=point * scale, ci95_low=lo * scale, ci95_high=hi * scale,
                n_boot_effective=len(stats_), descriptive_only=True)


def _selftest():
    assert abs(signflip_exact([1.0] * 10) - 2 / 1024) < 1e-12
    assert abs(signflip_exact([1.0] * 10, "greater") - 1 / 1024) < 1e-12
    h = holm({"a": 0.01, "b": 0.04})
    assert abs(h["a"] - 0.02) < 1e-12 and abs(h["b"] - 0.04) < 1e-12
    assert bootstrap_ci([5.0] * 10, 42, n_boot=5000, method="kit") == (5.0, 5.0)
    ni = noninferiority_log_ratio({str(i): 0.01 for i in range(10)}, {str(i): 0.01 for i in range(10)})
    assert ni["p_noninferiority"] == 1 / 1024
    print("STATS_SELFTEST_PASS")


if __name__ == "__main__":
    _selftest()
