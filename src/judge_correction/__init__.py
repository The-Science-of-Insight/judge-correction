"""judge_label_budget 0.1.0: correct an automated judge's pass rate with a few human labels.

For teams that score every agent run with an automated judge (pass or fail) and have human labels on a random
subset of the same runs. It returns the judge's raw pass rate, a power-tuned prediction-powered estimate of the
true pass rate with a 95% interval, the human-only Wilson interval on the same labels, and the Rogan-Gladen
correction with the adjusted interval of Lee and colleagues; it checks whether a calibration set labelled on
another agent still describes the judge on this one, and plans how many labels a target interval width needs.

When to trust it (all from our own simulation, case study "label-budget", Agentic Evals, 2026-12-15; not
tested on real judges or real agents):
  * The labelled runs are a simple random sample of the runs the judge scored, drawn before looking at
    verdicts, and the human label is the truth you care about.
  * About 100 or more labels. With 50 labels the tuned interval covered as little as 90% in our grid; from 100
    labels it stayed at or above about 93%.
  * Labels come from the agent you are reporting on. A calibration set from another agent transferred well when
    only the pass rate changed, but not when the judge became more lenient or stricter on the new agent, and a
    50-label check missed that change in many evaluations (see transfer_check).

When not to trust it:
  * Rare events (pass or failure rates near 0 or 1): Wald intervals undercover; use a sparse-count method.
  * Labels chosen by the judge's verdict, by difficulty or adaptively: the estimates assume random labelling.
  * Stopping when the interval first looks narrow enough: intervals are fixed-sample, not anytime-valid.
  * plan_labels gives a rough size: in our simulation the planned number reached the target width in only
    30% to 57% of evaluations. Labelling in batches and stopping once the interval is narrow enough is not
    validated either: in our simulation its coverage fell to 88.4%. Use either only as a rough budget, and do
    not report the interval at which a batch rule stopped as a 95% interval.

Python API:
    from judge_label_budget import estimate, transfer_check, plan_labels
    rep = estimate(judge, human)     # judge: 0/1 per run; human: 0/1 or None (unlabelled) per run
    print(rep["tuned_ppi"])          # {"estimate", "lo", "hi", "lam"}
Command line:
    python judge_label_budget.py runs.csv      # columns judge,human (human blank when unlabelled)

numpy only. Its tests (test_judge_label_budget.py) reproduce every number of the case study's four rounds.
"""
import csv
import json
import sys

import numpy as np

__version__ = "0.1.0"
Z95 = 1.959963984540054


def wilson_interval(k, m, z=Z95):
    """Wilson score interval for k passes in m human labels (human labels only, judge ignored)."""
    k, m = np.asarray(k, float), np.asarray(m, float)
    ph = k / m
    c = (ph + z * z / (2 * m)) / (1 + z * z / m)
    h = z * np.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / (1 + z * z / m)
    return ph, np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def rogan_gladen_interval(p, q0, q1, n, m0, m1, z=Z95):
    """Rogan-Gladen corrected pass rate with the adjusted Wald interval of Lee and colleagues (their equations 6
    to 8, following Lang and Reiczigel). p: judge pass rate on n runs; q0, q1: specificity and sensitivity
    measured on m0 truly failing and m1 truly passing labelled runs. Vectorised; returns (estimate, lo, hi),
    clipped to [0, 1]. Where the adjusted judge is no better than chance the interval is [0, 1]."""
    p, q0, q1 = (np.asarray(a, float) for a in (p, q0, q1))
    n, m0, m1 = (np.asarray(a, float) for a in (n, m0, m1))
    with np.errstate(divide="ignore", invalid="ignore"):
        den_raw = q0 + q1 - 1
        est = np.clip((p + q0 - 1) / den_raw, 0, 1)
        pt = (n * p + z * z / 2) / (n + z * z)
        q0t = (m0 * q0 + 1) / (m0 + 2)
        q1t = (m1 * q1 + 1) / (m1 + 2)
        nt, m0t, m1t = n + z * z, m0 + 2, m1 + 2
        den = q0t + q1t - 1
        th = (pt + q0t - 1) / den
        dth = 2 * z * z * (-(1 - th) * q0t * (1 - q0t) / m0t + th * q1t * (1 - q1t) / m1t)
        se = np.sqrt(pt * (1 - pt) / nt + (1 - th) ** 2 * q0t * (1 - q0t) / m0t + th ** 2 * q1t * (1 - q1t) / m1t) / den
        lo = np.clip(th + dth - z * se, 0, 1)
        hi = np.clip(th + dth + z * se, 0, 1)
    bad = ~(den > 0) | ~np.isfinite(lo) | ~np.isfinite(hi)
    lo = np.where(bad, 0.0, lo)
    hi = np.where(bad, 1.0, hi)
    est = np.where(np.isfinite(est), est, np.nan)
    return est, lo, hi


def ppi_interval(p_all, n, d_mean, d_var, m, z=Z95):
    """Plain prediction-powered (difference) estimate: judge pass rate on all n runs plus the mean of (human
    label minus judge verdict) on m labelled runs. Wald interval from var(J)/n + var(Z - J)/m. Vectorised;
    returns (estimate, lo, hi), clipped to [0, 1]."""
    p_all, d_mean, d_var = (np.asarray(a, float) for a in (p_all, d_mean, d_var))
    est = p_all + d_mean
    se = np.sqrt(p_all * (1 - p_all) / n + d_var / m)
    return np.clip(est, 0, 1), np.clip(est - z * se, 0, 1), np.clip(est + z * se, 0, 1)


def tuned_ppi_from_counts(tab_lab, j_unlab, n_unlab, z=Z95):
    """Power-tuned prediction-powered interval (PPI++ for a mean, Angelopoulos, Duchi and Zrnic) from counts:
    tab_lab holds the 2x2 counts (Z1J1, Z1J0, Z0J1, Z0J0) of the m labelled runs (one row per evaluation),
    j_unlab the judge pass count on the n_unlab runs without labels. estimate = mean_lab(Z) + lam *
    (mean_unlab(J) - mean_lab(J)), lam = cov(Z, J) / ((1 + m / n_unlab) var(J)), clipped to [0, 1]; lam = 0 is
    human labels alone, lam = 1 is plain PPI. Wald interval. Returns (estimate, lo, hi, lam)."""
    t = np.asarray(tab_lab, float)
    a, b, c, d = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    m = a + b + c + d
    ju = np.asarray(j_unlab, float)
    nu = np.asarray(n_unlab, float)
    mz, mj = (a + b) / m, (a + c) / m
    vz = (mz - mz ** 2) * m / (m - 1)
    vj_lab = (mj - mj ** 2) * m / (m - 1)
    cov = (a / m - mz * mj) * m / (m - 1)
    pj_u = ju / nu
    vj_all = ((ju + a + c) / (nu + m)) * (1 - (ju + a + c) / (nu + m))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(vj_all > 0, cov / ((1 + m / nu) * vj_all), 0.0)
    lam = np.clip(np.nan_to_num(lam), 0.0, 1.0)
    est = mz + lam * (pj_u - mj)
    var = lam ** 2 * pj_u * (1 - pj_u) / nu + (vz + lam ** 2 * vj_lab - 2 * lam * cov) / m
    se = np.sqrt(np.maximum(var, 0.0))
    return np.clip(est, 0, 1), np.clip(est - z * se, 0, 1), np.clip(est + z * se, 0, 1), lam


def _check_tab(tab, name):
    """2x2 counts as a 2D array with 4 columns (Z1J1, Z1J0, Z0J1, Z0J0), one row per evaluation."""
    t = np.asarray(tab, float)
    if t.ndim != 2 or t.shape[1] != 4:
        raise ValueError(f"{name} must be 2D with 4 columns (Z1J1, Z1J0, Z0J1, Z0J0), one row per evaluation")
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError(f"{name} must hold finite, non-negative counts")
    return t


def transfer_check(lab_a, lab_b, alpha=0.05):
    """Does the judge err on agent B's labelled runs as it did on agent A's? Two-proportion z-tests of
    sensitivity (on truly passing runs) and specificity (on truly failing runs), each at alpha / 2
    (Bonferroni); flags when either rejects. lab_a, lab_b: 2x2 counts (Z1J1, Z1J0, Z0J1, Z0J0), one row per
    evaluation. A test with no runs of a kind on either side cannot reject. alpha must be 0.05 or 0.10.
    A flag means do not transfer; no flag is weak evidence: with 50 labels on B it missed a 20-point drop in
    specificity in about a third of our evaluations and a 10-point drop in sensitivity in about two thirds."""
    zc = {0.025: 2.241402727604947, 0.05: 1.959963984540054}[alpha / 2] if alpha / 2 in (0.025, 0.05) else None
    if zc is None:
        raise ValueError("alpha must be 0.05 or 0.10")
    a, b = _check_tab(lab_a, "lab_a"), _check_tab(lab_b, "lab_b")
    if a.shape[0] != b.shape[0]:
        raise ValueError("lab_a and lab_b must have the same number of rows")
    flags = np.zeros(a.shape[0], bool)
    for hit, miss in ((0, 1), (3, 2)):
        na, nb = a[:, hit] + a[:, miss], b[:, hit] + b[:, miss]
        ok = (na > 0) & (nb > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pa, pb = a[:, hit] / na, b[:, hit] / nb
            pp = (a[:, hit] + b[:, hit]) / (na + nb)
            se = np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
            zz = np.where(ok & (se > 0), np.abs(pa - pb) / se, 0.0)
        flags |= zz > zc
    return flags


def plan_labels(pilot_tab, target_width, z=Z95, cap=None):
    """Labels needed for a tuned PPI interval of total width target_width, from a pilot's 2x2 counts:
    m = ceil((2 z)^2 (var(Z) - cov(Z, J)^2 / var(J)) / w^2), ignoring the small term from the unlabelled
    runs. Vectorised; at least the pilot size, at most cap. A rough size only: in our simulation it reached
    the target width in 30% to 57% of evaluations and coverage at the planned count fell to 88.3%. Labelling
    in batches and stopping on width is not a validated substitute (coverage fell to 88.4%); treat both as a
    rough budget, not as the interval to report. Raises ValueError if target_width is not a positive finite
    number, if pilot_tab is not 2D with 4 columns, or if any pilot has fewer than 2 labels."""
    try:
        w = float(target_width)
    except (TypeError, ValueError):
        raise ValueError("target_width must be a positive finite number") from None
    if not np.isfinite(w) or w <= 0:
        raise ValueError("target_width must be a positive finite number")
    t = _check_tab(pilot_tab, "pilot_tab")
    if np.any(t.sum(axis=1) < 2):
        raise ValueError("each pilot needs at least 2 labels")
    a, b, c, d = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    m = a + b + c + d
    mz, mj = (a + b) / m, (a + c) / m
    vz = (mz - mz ** 2) * m / (m - 1)
    vj = (mj - mj ** 2) * m / (m - 1)
    cov = (a / m - mz * mj) * m / (m - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(vj > 0, vz - np.clip(cov, 0, None) ** 2 / vj, vz)
    resid = np.maximum(resid, 0.0)
    need = np.ceil((2 * z) ** 2 * resid / w ** 2)
    need = np.maximum(need, m)
    if cap is not None:
        need = np.minimum(need, cap)
    return need.astype(int)


# ---------- per-run interface for a team's own data ----------
def _check_runs(judge, human):
    judge = np.asarray(judge, dtype=object)
    human = np.asarray(human, dtype=object)
    if judge.ndim != 1 or human.ndim != 1 or len(judge) != len(human):
        raise ValueError("judge and human must be one-dimensional and of equal length")
    if len(judge) == 0:
        raise ValueError("no runs")
    if any(j not in (0, 1, True, False) for j in judge):
        raise ValueError("judge verdicts must be 0 or 1 for every run")
    lab = np.array([h is not None and not (isinstance(h, float) and np.isnan(h)) for h in human])
    if any(h not in (0, 1, True, False) for h in human[lab]):
        raise ValueError("human labels must be 0, 1 or None (unlabelled)")
    j = judge.astype(int)
    z = np.where(lab, human, 0).astype(int)
    return j, z, lab


def counts(judge, human):
    """2x2 counts (Z1J1, Z1J0, Z0J1, Z0J0) of the labelled runs."""
    j, z, lab = _check_runs(judge, human)
    jl, zl = j[lab], z[lab]
    return np.array([np.sum(zl & jl), np.sum(zl & (1 - jl)), np.sum((1 - zl) & jl), np.sum((1 - zl) & (1 - jl))])


def estimate(judge, human, min_labels=100):
    """Every estimate for one evaluation. judge: 0/1 verdict per run; human: 0/1 per run, None if unlabelled.
    Returns a dict with the raw judge pass rate, tuned_ppi (recommended), human_only, rogan_gladen, the counts
    and warnings. Labelled runs must be a random sample of the runs."""
    j, z, lab = _check_runs(judge, human)
    n, m = len(j), int(lab.sum())
    if m < 2:
        raise ValueError("need at least 2 human-labelled runs")
    if m == n:
        raise ValueError("every run is labelled; use the human pass rate directly")
    tab = counts(judge, human)
    ju = int(j[~lab].sum())
    e, lo, hi, lam = tuned_ppi_from_counts(tab[None, :], [ju], [n - m])
    he, hlo, hhi = wilson_interval(tab[0] + tab[1], m)
    m1, m0 = tab[0] + tab[1], tab[2] + tab[3]
    q1 = tab[0] / m1 if m1 else 0.5
    q0 = tab[3] / m0 if m0 else 0.5
    re_, rlo, rhi = rogan_gladen_interval(j.mean(), q0, q1, n, m0, m1)
    q0t, q1t = (m0 * q0 + 1) / (m0 + 2), (m1 * q1 + 1) / (m1 + 2)    # the adjustment rogan_gladen_interval uses
    warn = []
    if m < min_labels:
        warn.append(f"only {m} labels; with 50 labels the tuned interval covered as little as 90% in simulation")
    if min(m1, m0) < 5:
        warn.append("fewer than 5 labelled runs of one kind; intervals near 0 or 1 are unreliable")
    if not q0t + q1t - 1 > 0 or not (np.isfinite(rlo) and np.isfinite(rhi)):
        warn.append("the judge is no better than chance on the labelled runs after the adjustment of Lee and "
                    "colleagues; the Rogan-Gladen interval is [0, 1]")
    return {"n_runs": n, "n_labels": m, "judge_pass_rate": float(j.mean()), "counts": tab.tolist(),
            "tuned_ppi": {"estimate": float(e[0]), "lo": float(lo[0]), "hi": float(hi[0]), "lam": float(lam[0])},
            "human_only": {"estimate": float(he), "lo": float(hlo), "hi": float(hhi)},
            "rogan_gladen": {"estimate": float(re_), "lo": float(rlo), "hi": float(rhi),
                             "sensitivity": float(q1), "specificity": float(q0)},
            "warnings": warn}


def main(argv):
    if len(argv) != 1:
        print("usage: python judge_label_budget.py runs.csv   (columns judge,human; human blank if unlabelled)")
        return 2
    judge, human = [], []
    with open(argv[0], newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "judge" not in reader.fieldnames or "human" not in reader.fieldnames:
            print("error: the CSV needs a header with columns judge and human", file=sys.stderr)
            return 2
        for line, row in enumerate(reader, start=2):
            jv = (row.get("judge") or "").strip()
            h = (row.get("human") or "").strip()
            try:
                judge.append(int(jv))
                human.append(int(h) if h != "" else None)
            except ValueError:
                print(f"error: line {line}: judge must be 0 or 1 and human 0, 1 or blank; got judge={jv!r}, "
                      f"human={h!r}", file=sys.stderr)
                return 2
    try:
        rep = estimate(judge, human)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
