"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Agentic Evals, issue of 2026-12-15, theme "label-budget" (few human labels can correct judge scores and keep
intervals valid). Our own simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a team has an automated judge's pass or fail verdict on every agent run and human
labels on a few hundred of them, which correction of the judge's pass rate gives an interval that covers the
true pass rate about 95% of the time, how many human labels does it need, and when does a calibration set
labelled on one agent stop transferring to another? We set no expected answer, and every round is reported.
This file was written for all four rounds by an earlier build that was interrupted after running rounds 1 to
3; rounds 2 to 4 were designed after that build had seen its own runs of the rounds before them, not after
the recorded runs that the article reports (see the article's Declarations).

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: each agent run truly passes (Z = 1) with probability theta. The judge says pass (J = 1) with
probability q1 (sensitivity) when the run passes and 1 - q0 (one minus specificity) when it fails. The judge
scores all n runs; humans label m of them. The functions below marked "tool" are the ones that
judge_label_budget.py packages; its tests check that the tool reproduces this file's numbers exactly.
"""
import json, sys, time
import numpy as np

SEED, SCALE = 20261215, 1.0
Z95 = 1.959963984540054          # standard normal 0.975 quantile
N_RUNS = 2000                    # runs the judge scores in one evaluation


def reps(n):
    return max(50, int(n * SCALE))


# ---------- the methods packaged in the tool ----------
def rogan_gladen_interval(p, q0, q1, n, m0, m1, z=Z95):
    """Tool. Rogan-Gladen corrected pass rate with the adjusted Wald interval of Lee and colleagues (their
    equations 6 to 8, following Lang and Reiczigel). p: judge pass rate on n runs; q0, q1: specificity and
    sensitivity measured on m0 truly failing and m1 truly passing labelled runs. Vectorised; returns
    (estimate, lo, hi), all clipped to [0, 1]. Where the adjusted judge is no better than chance
    (q0 + q1 <= 1 after adjustment) the interval is [0, 1]."""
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
    """Tool. Prediction-powered (difference) estimate: judge pass rate on all n runs plus the mean of
    (human label minus judge verdict) on m labelled runs drawn at random from the same runs. Wald interval
    from var(J)/n + var(Z - J)/m. Vectorised; returns (estimate, lo, hi), clipped to [0, 1]."""
    p_all, d_mean, d_var = (np.asarray(a, float) for a in (p_all, d_mean, d_var))
    est = p_all + d_mean
    se = np.sqrt(p_all * (1 - p_all) / n + d_var / m)
    return np.clip(est, 0, 1), np.clip(est - z * se, 0, 1), np.clip(est + z * se, 0, 1)


def wilson_interval(k, m, z=Z95):
    """Tool. Wilson score interval for k passes in m human labels (human labels only, judge ignored)."""
    k, m = np.asarray(k, float), np.asarray(m, float)
    ph = k / m
    c = (ph + z * z / (2 * m)) / (1 + z * z / m)
    h = z * np.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / (1 + z * z / m)
    return ph, np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


# ---------- simulated world ----------
def simulate_counts(rng, R, theta, q0, q1, n, m):
    """R independent evaluations. Each: n runs, true pass Z ~ Bern(theta), judge verdict J with sensitivity
    q1 and specificity q0; m of the n runs drawn at random (without replacement) get human labels.
    Returns the counts every estimator needs, exactly as if the runs had been drawn one by one: the 2x2
    table of (Z, J) on the labelled runs and the judge pass count on all n runs."""
    cell = np.array([theta * q1, theta * (1 - q1), (1 - theta) * (1 - q0), (1 - theta) * q0])  # Z1J1 Z1J0 Z0J1 Z0J0
    tab_all = rng.multinomial(n, cell, size=R)
    # labelled subset: multivariate hypergeometric draw of m from the n runs' table
    tab_lab = np.array([rng.multivariate_hypergeometric(t, m) for t in tab_all])
    return tab_all, tab_lab


def estimators(tab_all, tab_lab, n, m):
    """Naive, Rogan-Gladen (Lee et al. interval), PPI difference and human-only Wilson intervals."""
    a, b, c, d = (tab_lab[:, i].astype(float) for i in range(4))   # Z1J1 Z1J0 Z0J1 Z0J0
    jp_all = (tab_all[:, 0] + tab_all[:, 2]) / n
    out = {}
    out["naive"] = wilson_interval(tab_all[:, 0] + tab_all[:, 2], n)
    m1, m0 = a + b, c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        q1h = np.where(m1 > 0, a / m1, 0.5)
        q0h = np.where(m0 > 0, d / m0, 0.5)
    out["rogan_gladen"] = rogan_gladen_interval(jp_all, q0h, q1h, n, m0, m1)
    dvals_mean = (-c + b) / m                    # mean of Z - J: +1 for Z1J0, -1 for Z0J1
    dsq = (b + c) / m
    d_var = (dsq - dvals_mean ** 2) * m / max(m - 1, 1)
    out["ppi"] = ppi_interval(jp_all, n, dvals_mean, d_var, m)
    out["human_only"] = wilson_interval(a + b, m)
    return out


def score(iv, theta):
    est, lo, hi = iv
    cover = (lo <= theta) & (theta <= hi)
    return {"coverage": float(np.mean(cover)), "miss_low": float(np.mean(hi < theta)),
            "miss_high": float(np.mean(lo > theta)), "width": float(np.mean(hi - lo)),
            "bias": float(np.nanmean(est) - theta)}


JUDGES = {"strong": (0.90, 0.95), "lenient": (0.70, 0.97), "weak": (0.75, 0.80)}   # (q0 specificity, q1 sensitivity)


def wilson_ci(k, n):
    _, lo, hi = wilson_interval(k, n)
    return {"lo": float(lo), "hi": float(hi)}


# ---------- round 1 ----------
def round1(rng):
    """Same agent: coverage and width of four intervals over judges, true pass rates and label budgets."""
    R = reps(2000)
    thetas = [0.2, 0.5, 0.8]
    budgets = [50, 100, 200, 400]
    res = {"n_runs": N_RUNS, "reps": R, "cells": {}, "judges": {k: {"q0": v[0], "q1": v[1]} for k, v in JUDGES.items()}}
    worst = {k: 1.0 for k in ("naive", "rogan_gladen", "ppi", "human_only")}
    for jname, (q0, q1) in JUDGES.items():
        for th in thetas:
            for m in budgets:
                ta, tl = simulate_counts(rng, R, th, q0, q1, N_RUNS, m)
                ests = estimators(ta, tl, N_RUNS, m)
                key = f"{jname}_t{int(th * 100)}_m{m}"
                res["cells"][key] = {k: score(v, th) for k, v in ests.items()}
                for k in worst:
                    worst[k] = min(worst[k], res["cells"][key][k]["coverage"])
    res["min_coverage"] = worst
    # per judge and budget: the lowest coverage over the three true pass rates (no pooling across rates)
    res["min_cov_by"] = {}
    res["width_ratio_ppi_over_rg"] = {}
    res["width_ratio_rg_over_human"] = {}
    for jname in JUDGES:
        for m in budgets:
            ks = [f"{jname}_t{int(t * 100)}_m{m}" for t in thetas]
            res["min_cov_by"][f"{jname}_m{m}"] = {e: min(res["cells"][k][e]["coverage"] for k in ks)
                                                   for e in ("naive", "rogan_gladen", "ppi", "human_only")}
            for k in ks:
                c = res["cells"][k]
                res["width_ratio_ppi_over_rg"][k] = c["ppi"]["width"] / c["rogan_gladen"]["width"]
                res["width_ratio_rg_over_human"][k] = c["rogan_gladen"]["width"] / c["human_only"]["width"]
    # derived counts over the 36 cells (added after the first full run; same draws, no number changed)
    cells = res["cells"].values()
    res["n_cells"] = len(res["cells"])
    res["cells_human_narrower_than_rg"] = sum(c["human_only"]["width"] < c["rogan_gladen"]["width"] for c in cells)
    res["cells_human_narrower_than_ppi"] = sum(c["human_only"]["width"] < c["ppi"]["width"] for c in cells)
    res["cells_ppi_narrower_than_rg"] = sum(c["ppi"]["width"] < c["rogan_gladen"]["width"] for c in cells)
    res["cells_rg_cov_ge_97"] = sum(c["rogan_gladen"]["coverage"] >= 0.97 for c in cells)
    res["cells_ppi_cov_below_93"] = sum(c["ppi"]["coverage"] < 0.93 for c in cells)
    res["max_coverage_rg"] = max(c["rogan_gladen"]["coverage"] for c in cells)
    res["max_coverage_naive"] = max(c["naive"]["coverage"] for c in cells)
    res["by_judge_human_narrower_than_ppi"] = {j: sum(res["cells"][k]["human_only"]["width"] < res["cells"][k]["ppi"]["width"]
                                                    for k in res["cells"] if k.startswith(j + "_")) for j in JUDGES}
    return res


def transfer_check(lab_a, lab_b, alpha=0.05):
    """Tool. Does the judge err on agent B's labelled runs as it did on agent A's? Two-proportion z-tests of
    sensitivity (on truly passing runs) and specificity (on truly failing runs), each at alpha / 2 (Bonferroni);
    flags when either rejects. lab_a, lab_b: arrays of 2x2 counts (Z1J1, Z1J0, Z0J1, Z0J0), vectorised over rows.
    A test with no runs of a kind on either side cannot reject."""
    zc = {0.025: 2.241402727604947, 0.05: 1.959963984540054}[alpha / 2] if alpha / 2 in (0.025, 0.05) else None
    if zc is None:
        raise ValueError("alpha must be 0.05 or 0.10")
    a, b = np.asarray(lab_a, float), np.asarray(lab_b, float)
    flags = np.zeros(a.shape[0], bool)
    for hit, miss in ((0, 1), (3, 2)):              # sensitivity: Z1J1 among Z1; specificity: Z0J0 among Z0
        na, nb = a[:, hit] + a[:, miss], b[:, hit] + b[:, miss]
        ok = (na > 0) & (nb > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pa, pb = a[:, hit] / na, b[:, hit] / nb
            pp = (a[:, hit] + b[:, hit]) / (na + nb)
            se = np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
            zz = np.where(ok & (se > 0), np.abs(pa - pb) / se, 0.0)
        flags |= zz > zc
    return flags


def round2(rng):
    """Calibration labelled on agent A, applied to agent B with no labels or with 50 fresh labels."""
    R = reps(2000)
    n, m_a, m_b = N_RUNS, 200, 50
    th_a, q0_a, q1_a = 0.6, 0.90, 0.95
    conds = {"same": (0.6, 0.90, 0.95), "label_shift": (0.3, 0.90, 0.95),
             "lenient_on_b": (0.3, 0.70, 0.95), "strict_on_b": (0.3, 0.90, 0.85)}
    res = {"reps": R, "n_runs": n, "m_a": m_a, "m_b": m_b, "agent_a": {"theta": th_a, "q0": q0_a, "q1": q1_a},
           "conditions": {k: {"theta_b": v[0], "q0_b": v[1], "q1_b": v[2]} for k, v in conds.items()}}
    for cname, (th_b, q0_b, q1_b) in conds.items():
        ta, la = simulate_counts(rng, R, th_a, q0_a, q1_a, n, m_a)
        tb, lb = simulate_counts(rng, R, th_b, q0_b, q1_b, n, m_b)
        a, b_, c, d = (la[:, i].astype(float) for i in range(4))
        pb_all = (tb[:, 0] + tb[:, 2]) / n
        pa_all = (ta[:, 0] + ta[:, 2]) / n
        m1, m0 = a + b_, c + d
        q1h = np.where(m1 > 0, a / np.maximum(m1, 1), 0.5)
        q0h = np.where(m0 > 0, d / np.maximum(m0, 1), 0.5)
        rg_t = rogan_gladen_interval(pb_all, q0h, q1h, n, m0, m1)
        dm = (b_ - c) / m_a
        dv = ((b_ + c) / m_a - dm ** 2) * m_a / (m_a - 1)
        ppi_t = ppi_interval(pb_all, n, dm, dv, m_a)
        own = estimators(tb, lb, n, m_b)              # agent B's own 50 labels
        flag = transfer_check(la, lb)
        # two-stage policy: transfer A's calibration unless the check flags, then use B's own 50 labels (PPI)
        two = tuple(np.where(flag, own["ppi"][i], rg_t[i]) for i in range(3))
        out = {"rg_transfer": score(rg_t, th_b), "ppi_transfer": score(ppi_t, th_b),
               "naive_b": score(own["naive"], th_b), "ppi_own50": score(own["ppi"], th_b),
               "rg_own50": score(own["rogan_gladen"], th_b), "human_own50": score(own["human_only"], th_b),
               "check_flag_rate": float(np.mean(flag)), "two_stage": score(two, th_b),
               "two_stage_cov_when_not_flagged": float(np.mean(((rg_t[1] <= th_b) & (th_b <= rg_t[2]))[~flag])) if (~flag).any() else None}
        k = int(flag.sum())
        out["check_flag_ci95"] = wilson_ci(k, R)
        res[cname] = out
    return res


def tuned_ppi_from_counts(tab_lab, j_unlab, n_unlab, z=Z95):
    """Tool. Power-tuned prediction-powered interval (PPI++ for a mean, Angelopoulos, Duchi and Zrnic) from
    counts: tab_lab holds the 2x2 counts (Z1J1, Z1J0, Z0J1, Z0J0) of the m labelled runs, j_unlab the judge
    pass count on the n_unlab runs without labels. estimate = mean_lab(Z) + lam * (mean_unlab(J) -
    mean_lab(J)), lam = cov(Z, J) / ((1 + m / n_unlab) var(J)) estimated from the data and clipped to
    [0, 1]; lam = 0 is human labels alone, lam = 1 is plain PPI. Wald interval. Returns (estimate, lo, hi, lam)."""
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


def round3(rng):
    """Own labels on each agent: does a power-tuned PPI interval keep coverage and never do much worse than
    human labels alone, over round 1's grid? Fresh draws; plain PPI and human-only on the same draws."""
    R = reps(2000)
    thetas = [0.2, 0.5, 0.8]
    budgets = [50, 100, 200, 400]
    res = {"reps": R, "n_runs": N_RUNS, "cells": {}}
    for jname, (q0, q1) in JUDGES.items():
        for th in thetas:
            for m in budgets:
                ta, tl = simulate_counts(rng, R, th, q0, q1, N_RUNS, m)
                ests = estimators(ta, tl, N_RUNS, m)
                j_unlab = (ta[:, 0] + ta[:, 2]) - (tl[:, 0] + tl[:, 2])
                tp = tuned_ppi_from_counts(tl, j_unlab, N_RUNS - m)
                cell = {"tuned_ppi": score(tp[:3], th), "ppi": score(ests["ppi"], th),
                        "human_only": score(ests["human_only"], th), "lam_mean": float(np.mean(tp[3]))}
                res["cells"][f"{jname}_t{int(th * 100)}_m{m}"] = cell
    cells = res["cells"].values()
    res["n_cells"] = len(res["cells"])
    res["min_cov"] = {e: min(c[e]["coverage"] for c in cells) for e in ("tuned_ppi", "ppi", "human_only")}
    res["cells_tuned_cov_below_93"] = sum(c["tuned_ppi"]["coverage"] < 0.93 for c in cells)
    res["cells_ppi_cov_below_93"] = sum(c["ppi"]["coverage"] < 0.93 for c in cells)
    res["cells_human_cov_below_93"] = sum(c["human_only"]["coverage"] < 0.93 for c in cells)
    res["cells_tuned_wider_than_human"] = sum(c["tuned_ppi"]["width"] > c["human_only"]["width"] for c in cells)
    res["cells_tuned_wider_than_ppi"] = sum(c["tuned_ppi"]["width"] > c["ppi"]["width"] for c in cells)
    res["max_ratio_tuned_over_human"] = max(c["tuned_ppi"]["width"] / c["human_only"]["width"] for c in cells)
    res["min_ratio_tuned_over_human"] = min(c["tuned_ppi"]["width"] / c["human_only"]["width"] for c in cells)
    res["max_ratio_tuned_over_ppi"] = max(c["tuned_ppi"]["width"] / c["ppi"]["width"] for c in cells)
    res["by_m_min_cov_tuned"] = {f"m{m}": min(res["cells"][k]["tuned_ppi"]["coverage"] for k in res["cells"] if k.endswith(f"_m{m}"))
                                 for m in budgets}
    res["by_m_min_cov_ppi"] = {f"m{m}": min(res["cells"][k]["ppi"]["coverage"] for k in res["cells"] if k.endswith(f"_m{m}"))
                               for m in budgets}
    res["by_m_min_cov_human"] = {f"m{m}": min(res["cells"][k]["human_only"]["coverage"] for k in res["cells"] if k.endswith(f"_m{m}"))
                                 for m in budgets}
    return res


def plan_labels(pilot_tab, target_width, z=Z95, cap=None):
    """Tool. Labels needed for a tuned PPI interval of total width target_width, from a pilot's 2x2 counts
    (Z1J1, Z1J0, Z0J1, Z0J0): m = ceil((2 z)^2 (var(Z) - cov(Z, J)^2 / var(J)) / w^2), the variance left
    after the judge's best linear help, ignoring the small term from the unlabelled runs. Vectorised; at
    least the pilot size, at most cap."""
    t = np.asarray(pilot_tab, float)
    a, b, c, d = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    m = a + b + c + d
    mz, mj = (a + b) / m, (a + c) / m
    vz = (mz - mz ** 2) * m / (m - 1)
    vj = (mj - mj ** 2) * m / (m - 1)
    cov = (a / m - mz * mj) * m / (m - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(vj > 0, vz - np.clip(cov, 0, None) ** 2 / vj, vz)
    resid = np.maximum(resid, 0.0)
    need = np.ceil((2 * z) ** 2 * resid / target_width ** 2)
    need = np.maximum(need, m)
    if cap is not None:
        need = np.minimum(need, cap)
    return need.astype(int)


def _labelled_paths(rng, R, theta, q0, q1, n, mmax):
    """R evaluations with runs in random labelling order: cumulative 2x2 counts after each of the first mmax
    labels, and each evaluation's judge pass count over all n runs."""
    z = rng.random((R, n)) < theta
    j = np.where(z, rng.random((R, n)) < q1, rng.random((R, n)) >= q0)
    jall = j.sum(1)
    zl, jl = z[:, :mmax], j[:, :mmax]                 # runs are exchangeable, so the first mmax are a random sample
    cells = np.stack([zl & jl, zl & ~jl, ~zl & jl, ~zl & ~jl], axis=2).astype(np.int32)
    return np.cumsum(cells, axis=1), jall


def round4(rng):
    """How many labels: a pilot-based plan versus labelling in batches and stopping when the interval is
    narrow enough, both with the tuned PPI interval, target total width 0.10."""
    R = reps(1000)
    n, w, pilot, step, mmax = N_RUNS, 0.10, 50, 25, 800
    thetas = [0.2, 0.5, 0.8]
    res = {"reps": R, "n_runs": n, "target_width": w, "pilot": pilot, "step": step, "cap": mmax, "cells": {}}
    checkpoints = np.arange(pilot, mmax + 1, step)
    for jname, (q0, q1) in JUDGES.items():
        for th in thetas:
            cum, jall = _labelled_paths(rng, R, th, q0, q1, n, mmax)
            idx = np.arange(R)
            # (a) plan from the pilot, then label exactly that many (capped)
            need = plan_labels(cum[:, pilot - 1, :], w, cap=mmax)
            tab = cum[idx, need - 1, :]
            ju = jall - (tab[:, 0] + tab[:, 2])
            e, lo, hi, _ = tuned_ppi_from_counts(tab, ju, n - need)
            plan_cov = (lo <= th) & (th <= hi)
            # (b) peek after every batch of 25 and stop at the first interval no wider than the target
            stop = np.full(R, mmax)
            covered_at_stop = np.zeros(R, bool)
            done = np.zeros(R, bool)
            ever_miss = np.zeros(R, bool)
            for mk in checkpoints:
                t = cum[:, mk - 1, :]
                ju_k = jall - (t[:, 0] + t[:, 2])
                _, lo_k, hi_k, _ = tuned_ppi_from_counts(t, ju_k, n - mk)
                cov_k = (lo_k <= th) & (th <= hi_k)
                ever_miss |= ~cov_k & ~done
                now = ~done & ((hi_k - lo_k) <= w)
                stop[now] = mk
                covered_at_stop[now] = cov_k[now]
                done |= now
                last = mk == checkpoints[-1]
                if last:
                    covered_at_stop[~done] = cov_k[~done]
            # (c) the same number of labels as each plan, chosen in advance, human labels alone
            hz = tab[:, 0] + tab[:, 1]
            _, hlo, hhi = wilson_interval(hz, need)
            res["cells"][f"{jname}_t{int(th * 100)}"] = {
                "plan_mean_labels": float(np.mean(need)), "plan_median_labels": float(np.median(need)),
                "plan_coverage": float(np.mean(plan_cov)), "plan_width": float(np.mean(hi - lo)),
                "plan_hit_target": float(np.mean((hi - lo) <= w)), "plan_capped": float(np.mean(need >= mmax)),
                "peek_mean_labels": float(np.mean(stop)), "peek_coverage": float(np.mean(covered_at_stop)),
                "peek_hit_target": float(np.mean(done)), "peek_ever_missed": float(np.mean(ever_miss)),
                "human_same_labels_coverage": float(np.mean((hlo <= th) & (th <= hhi))),
                "human_same_labels_width": float(np.mean(hhi - hlo)),
                "human_labels_for_target": float(np.ceil((2 * Z95) ** 2 * th * (1 - th) / w ** 2)),
                "plan_cov_ci95": wilson_ci(int(plan_cov.sum()), R),
                "peek_cov_ci95": wilson_ci(int(covered_at_stop.sum()), R)}
    cells = res["cells"].values()
    res["min_plan_coverage"] = min(c["plan_coverage"] for c in cells)
    res["min_peek_coverage"] = min(c["peek_coverage"] for c in cells)
    res["max_peek_coverage"] = max(c["peek_coverage"] for c in cells)
    res["min_plan_hit"] = min(c["plan_hit_target"] for c in cells)
    res["max_plan_hit"] = max(c["plan_hit_target"] for c in cells)
    return res


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
