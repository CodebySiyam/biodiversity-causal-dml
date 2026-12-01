"""Day 9: honest inference for monitoring panels where a few programs dominate.

All functions work on DML residuals: ry (outcome residual, length n) and RT (driver residuals, n x k).
Nuisance models are NOT refitted when programs are dropped (same approximation as influence-based methods).
"""
import numpy as np
import pandas as pd
from scipy import stats

UNIT_SIZE = {
    "temp_3y": (1.0, "per +1 °C"),
    "prec_3y": (100.0, "per +100 mm"),
    "cumloss_lag1": (0.10, "per +10 %-points forest loss"),
    "crop_3y": (0.10, "per +10 %-points cropland"),
}


def _labels(groups):
    return pd.Series(np.asarray(groups)).astype(str).to_numpy()


def eff_clusters(labels, weights=None):
    """Number of clusters, biggest cluster and its share, and effective number = 1 / sum(share^2)."""
    w = np.ones(len(labels)) if weights is None else np.asarray(weights, float)
    s = pd.Series(w).groupby(_labels(labels)).sum()
    s = s / s.sum()
    return dict(n=int(len(s)), biggest=str(s.idxmax()), biggest_share=float(s.max()),
                effective_n=float(1.0 / np.sum(s.values ** 2)))


def _meat(X, u, groups):
    S = pd.DataFrame(X * u[:, None]).groupby(_labels(groups)).sum().to_numpy()
    return S.T @ S, S.shape[0]


def cluster_vcov_safe(y, X, groups, groups2=None):
    """OLS with one- or two-way cluster-robust covariance.
    FIX vs realdata.cluster_vcov: if the two-way matrix is not positive semi-definite,
    fall back to the LARGER ONE-WAY matrix (never keep the invalid one)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    n, k = X.shape
    M1, G1 = _meat(X, u, groups)
    if groups2 is None:
        meat, G = M1, G1
    else:
        M2, G2 = _meat(X, u, groups2)
        inter = _labels(groups) + "|" + _labels(groups2)
        M12, _ = _meat(X, u, inter)
        meat, G = M1 + M2 - M12, min(G1, G2)
        if np.any(np.linalg.eigvalsh((meat + meat.T) / 2) < -1e-12):
            meat, G = (M1, G1) if np.trace(M1) >= np.trace(M2) else (M2, G2)
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = XtX_inv @ (c * meat) @ XtX_inv
    return b, V, float(stats.t.ppf(0.975, df=max(G - 1, 1)))


def program_stats(y, X, groups):
    """Per-program X'X and X'y, so any subset of programs can be refitted instantly."""
    lab = _labels(groups)
    labs, inv = np.unique(lab, return_inverse=True)
    k = X.shape[1]
    A = np.zeros((len(labs), k, k))
    c = np.zeros((len(labs), k))
    for j in range(len(labs)):
        m = inv == j
        A[j] = X[m].T @ X[m]
        c[j] = X[m].T @ y[m]
    return labs, A, c


def jk_from_stats(A, c, keep=None):
    """Cluster jackknife (CV3) using only the programs in `keep`.
    Returns b, V, crit, B (leave-one-out estimates), idx (program indices used)."""
    keep = np.ones(len(A), bool) if keep is None else keep
    idx = np.flatnonzero(keep)
    At, ct = A[idx].sum(0), c[idx].sum(0)
    b = np.linalg.lstsq(At, ct, rcond=None)[0]
    B = np.array([np.linalg.lstsq(At - A[j], ct - c[j], rcond=None)[0] for j in idx])
    G = len(idx)
    D = B - b
    V = (G - 1) / G * D.T @ D
    return b, V, float(stats.t.ppf(0.975, df=G - 1)), B, idx


def jackknife_vcov(y, X, groups):
    labs, A, c = program_stats(y, X, groups)
    b, V, crit, B, idx = jk_from_stats(A, c)
    return b, V, crit, B, labs[idx]


def effect_table(names, b, V, crit, method, dof):
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = pd.DataFrame(dict(method=method, driver=list(names), est=b, se=se, crit=crit))
    t["lo"], t["hi"] = t["est"] - crit * t["se"], t["est"] + crit * t["se"]
    t["p"] = 2 * stats.t.sf(np.abs(t["est"] / t["se"]), df=dof)
    t["clear"] = (t["lo"] > 0) | (t["hi"] < 0)
    return t


def add_natural_units(t, scales):
    """% richness per typical within-site change (pct_*) and per natural unit (unit_*)."""
    t = t.copy()
    for col in ["est", "lo", "hi"]:
        t[f"pct_{col}"] = 100 * (np.exp(t[col]) - 1)
        t[f"unit_{col}"] = [100 * (np.exp(v * UNIT_SIZE[d][0] / scales[d]) - 1) if d in UNIT_SIZE else np.nan
                            for d, v in zip(t["driver"], t[col])]
    t["per_unit"] = t["driver"].map(lambda d: UNIT_SIZE.get(d, (None, ""))[1])
    return t


def weight_dominance(RT, groups, names):
    """Share of each driver's identifying weight (sum of squared driver residuals) per program."""
    rows = []
    for k, n in enumerate(names):
        e = eff_clusters(groups, RT[:, k] ** 2)
        rows.append(dict(driver=n, **e))
    return pd.DataFrame(rows)


def drop_fragility(y, X, groups, names, max_drop=15):
    """Greedy program-drop fragility (an UPPER BOUND on the true minimum).
    n_flip_sign: programs dropped (toward the opposite sign) until the estimate changes sign.
    n_clear_opposite: ... until a CLEAR effect of the opposite sign appears.
    n_lose_clear: (clear effects only) programs dropped until the effect is no longer clear.
    n_clear_same: (unclear effects only) programs dropped away from zero until a CLEAR same-sign effect appears."""
    labs, A, c = program_stats(y, X, groups)
    out = []
    for k, name in enumerate(names):
        b, V, crit, B, idx = jk_from_stats(A, c)
        b0 = b[k]
        s0 = np.sign(b0) if b0 != 0 else 1.0
        res = dict(driver=name, est=b0, se=float(np.sqrt(V[k, k])),
                   clear_now=bool(abs(b0) > crit * np.sqrt(V[k, k])))
        for mode in (["toward"] if res["clear_now"] else ["toward", "away"]):
            keep = np.ones(len(labs), bool)
            Bk, idx_k = B, idx
            n_sign = n_clear = n_lose = None
            dropped = []
            for step in range(1, max_drop + 1):
                pick = np.argmin(s0 * Bk[:, k]) if mode == "toward" else np.argmax(s0 * Bk[:, k])
                j = idx_k[pick]
                keep[j] = False
                dropped.append(labs[j])
                bb, VV, cr, Bk, idx_k = jk_from_stats(A, c, keep)
                se = np.sqrt(max(VV[k, k], 0))
                clear = abs(bb[k]) > cr * se
                if mode == "toward" and n_sign is None and np.sign(bb[k]) == -s0:
                    n_sign = step
                if n_clear is None and clear and np.sign(bb[k]) == (-s0 if mode == "toward" else s0):
                    n_clear = step
                if res["clear_now"] and n_lose is None and not clear:
                    n_lose = step
                if (mode == "away" and n_clear) or (mode == "toward" and n_sign and n_clear):
                    break
            if mode == "toward":
                res.update(n_flip_sign=n_sign, n_clear_opposite=n_clear, n_lose_clear=n_lose,
                           dropped_toward=dropped[:(n_clear or max_drop)])
            else:
                res.update(n_clear_same=n_clear, dropped_away=dropped[:(n_clear or max_drop)])
        out.append(res)
    return pd.DataFrame(out)
