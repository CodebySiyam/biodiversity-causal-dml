"""
Real-data analysis with our method (M6) and the baselines.

Main ideas
- Drivers are scaled by their WITHIN-site-and-year SD (same as the benchmark), so effects are
  "change in log richness per one typical within-site change of the driver". Helpers convert
  them to natural units (per +1 C, per +100 mm, per +10 percentage points) and to % richness.
- For M6 we keep the cross-fitted residuals (averaged over repeated cross-fits). From the same
  residuals we get: main effects with full covariance, interaction marginal effects,
  heterogeneity (best linear projection on site traits), subgroup effects, lag curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.benchmark.dgp import demean_2way, zscore
from src.benchmark import estimators as est

ID_COLS = ["assemblageID", "PROGRAM", "cell", "YEAR", "LATITUDE", "LONGITUDE"]


# ================================================================ data
def build_real_df(panel: pd.DataFrame, realm: str, outcome: str, treat_raw: list, controls: list,
                  modifiers: list, extra_cols: list = (), interaction=("temp_3y", "cumloss_lag1"),
                  min_years: int = 5):
    """Analysis frame in the same format as the benchmark (columns y, scaled treatments, ...).
    Returns (df, scales) where scales[k] = within-site-and-year SD of driver k (natural units)."""
    keep = [c for c in extra_cols if c in panel.columns]
    p = (panel[panel["REALM"] == realm]
         .dropna(subset=[outcome] + treat_raw + controls + modifiers)
         .sort_values(["assemblageID", "YEAR"]).reset_index(drop=True))
    yrs = p.groupby("assemblageID")["YEAR"].transform("nunique")
    p = p[yrs >= min_years].reset_index(drop=True)
    site, year = p["assemblageID"].to_numpy(), p["YEAR"].to_numpy()
    T = p[treat_raw].to_numpy(float)
    s = demean_2way(T, site, year).std(axis=0)
    Tz = (T - T.mean(axis=0)) / s
    df = p[ID_COLS + controls + modifiers + keep].copy()
    df["y"] = p[outcome].to_numpy(float)
    for j, c in enumerate(treat_raw):
        df[c] = Tz[:, j]
    scales = dict(zip(treat_raw, map(float, s)))
    if interaction and all(c in treat_raw for c in interaction):
        a, b = interaction
        za, zb = zscore(df[a]), zscore(df[b])
        df["temp_x_loss"] = za * zb - (za * zb).mean()
        scales["_inter_sd_a"] = float(df[a].std())
        scales["_inter_sd_b"] = float(df[b].std())
        scales["_inter_mean_b"] = float(df[b].mean())
    return df, scales


# ================================================================ M6 residuals
def ours_design(df, treatments, controls, modifiers, ks=(5, 15, 40), interaction=("temp_3y", "cumloss_lag1")):
    """Within-site outcome, within-site treatments and nuisance features W of M6
    (same design as estimators.dml_ours)."""
    a = df["assemblageID"].to_numpy()
    y = df["y"].to_numpy(float)
    y = y - pd.Series(y).groupby(a).transform("mean").to_numpy()
    T = df[treatments].to_numpy(float) - est.site_means(df, treatments)
    parts = [df[controls + modifiers].to_numpy(float),
             est.site_means(df, controls + treatments), est.site_sds(df, controls),
             df[["YEAR", "LATITUDE", "LONGITUDE"]].to_numpy(float),
             df[controls].to_numpy(float) - est.site_means(df, controls)]
    shocks = df[["assemblageID", "cell", "YEAR", "LATITUDE", "LONGITUDE"]].copy()
    sh_cols = treatments + controls
    shocks[sh_cols] = df[sh_cols].to_numpy(float) - est.site_means(df, sh_cols)
    L = est.regional_context(shocks, sh_cols, ks)
    parts.append(L)
    if interaction and all(c in treatments for c in interaction):
        A, B = interaction
        ia, ib = sh_cols.index(A), sh_cols.index(B)
        mA, mB = est.site_means(df, [A])[:, 0], est.site_means(df, [B])[:, 0]
        nc = len(sh_cols)
        for j in range(len(ks)):
            parts.append((mB * L[:, j * nc + ia])[:, None])
            parts.append((mA * L[:, j * nc + ib])[:, None])
    return y, T, np.column_stack(parts)


def ours_residuals(df, treatments, controls, modifiers, ks=(5, 15, 40), n_rep_cf=5, seed=0,
                   n_jobs=-1, interaction=("temp_3y", "cumloss_lag1")):
    """Cross-fitted residuals of M6, averaged over n_rep_cf random fold splits. Returns (ry, RT)."""
    y, T, W = ours_design(df, treatments, controls, modifiers, ks, interaction)
    groups = df["PROGRAM"].to_numpy()
    R = np.zeros((len(y), 1 + T.shape[1]))
    for r in range(n_rep_cf):
        R += est._crossfit_residuals(np.column_stack([y, T]), W, groups, 5, seed + 1000 * r, n_jobs)
    R /= n_rep_cf
    return R[:, 0], R[:, 1:]


def placebo_shift(df, RT, treatments, controls, modifiers, n_perm=20, n_rep_cf=2, seed=0, n_jobs=-1,
                  interaction=("temp_3y", "cumloss_lag1")):
    """Safety check of the confidence intervals. In each round, every site's outcome series is
    shifted in time by a random number of steps (circular), which keeps each site's level and
    year-to-year memory but breaks any real link with the drivers. True effects are then zero.
    Returns one row per (round, driver) with the estimate and its standard error."""
    rng = np.random.default_rng(seed)
    _, _, W = ours_design(df, treatments, controls, modifiers, interaction=interaction)
    a = df["assemblageID"].to_numpy()
    groups, g2 = df["PROGRAM"].to_numpy(), est.spatial_blocks(df)
    y0 = df["y"].to_numpy(float)
    starts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    rows = []
    for r in range(n_perm):
        ys = y0.copy()
        for s0, s1 in zip(starts[:-1], starts[1:]):
            n = s1 - s0
            if n > 1:
                ys[s0:s1] = np.roll(y0[s0:s1], rng.integers(1, n))
        ys = ys - pd.Series(ys).groupby(a).transform("mean").to_numpy()
        ry = np.zeros(len(ys))
        for k in range(n_rep_cf):
            ry += est._crossfit_residuals(ys[:, None], W, groups, 5, seed + 7919 * (r + 1) + 1000 * k, n_jobs)[:, 0]
        ry /= n_rep_cf
        b, V, crit = cluster_vcov(ry, RT, groups, g2)
        se = np.sqrt(np.clip(np.diag(V), 0, None))
        for k, n in enumerate(treatments):
            rows.append(dict(round=r, driver=n, est=b[k], se=se[k], crit=crit))
    return pd.DataFrame(rows)


def placebo_summary(P):
    """False-positive rate (target 5%) and SE calibration factor (empirical SD / reported SE)."""
    g = P.groupby("driver")
    out = pd.DataFrame({
        "rounds": g.size(),
        "false_positive_rate": g.apply(lambda d: float(np.mean(np.abs(d["est"]) > d["crit"] * d["se"]))),
        "empirical_sd": g["est"].std(),
        "mean_reported_se": g["se"].mean(),
    })
    out["se_factor"] = out["empirical_sd"] / out["mean_reported_se"]
    return out.reset_index()


# ================================================================ final stage with full covariance
def cluster_vcov(ry, X, groups, groups2=None):
    """OLS of ry on X (no intercept) with two-way cluster-robust covariance. Returns (b, V, crit)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ ry
    u = ry - X @ b
    n, k = X.shape
    M1, G1 = est._meat(X, u, groups)
    if groups2 is None:
        G, meat = G1, M1
    else:
        M2, G2 = est._meat(X, u, groups2)
        inter = pd.Series(groups).astype(str).to_numpy() + "|" + pd.Series(groups2).astype(str).to_numpy()
        M12, _ = est._meat(X, u, inter)
        G, meat = min(G1, G2), M1 + M2 - M12
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = XtX_inv @ (c * meat) @ XtX_inv
    # if the two-way matrix is not positive semi-definite, fall back to the larger one-way matrix
    if np.any(np.linalg.eigvalsh((V + V.T) / 2) < -1e-12):
        V = XtX_inv @ (c * (M1 if np.trace(M1) >= np.trace(meat) else meat)) @ XtX_inv
    return b, V, float(stats.t.ppf(0.975, df=max(G - 1, 1)))


def effect_table(names, b, V, crit, method="M6_ours"):
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = pd.DataFrame({"method": method, "driver": names, "est": b, "se": se, "crit": crit})
    t["lo"], t["hi"] = t["est"] - crit * t["se"], t["est"] + crit * t["se"]
    t["p"] = 2 * (1 - stats.norm.cdf(np.abs(t["est"] / t["se"])))
    return t


def fit_main(df, ry, RT, treatments):
    g1 = df["PROGRAM"].to_numpy()
    g2 = est.spatial_blocks(df)
    b, V, crit = cluster_vcov(ry, RT, g1, g2)
    return effect_table(treatments, b, V, crit), V


def add_units(t, scales, units):
    """Add % richness per typical within-site change and effects per natural unit."""
    t = t.copy()
    for c in ["est", "lo", "hi"]:
        t[f"pct_{c}"] = 100 * (np.exp(t[c]) - 1)
    rows = []
    for _, r in t.iterrows():
        if r["driver"] in units:
            label, step = units[r["driver"]]
            f = step / scales[r["driver"]]
            rows.append(dict(per_unit=label, unit_est=100 * (np.exp(r["est"] * f) - 1),
                             unit_lo=100 * (np.exp(r["lo"] * f) - 1), unit_hi=100 * (np.exp(r["hi"] * f) - 1)))
        else:
            rows.append(dict(per_unit="", unit_est=np.nan, unit_lo=np.nan, unit_hi=np.nan))
    return pd.concat([t.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ================================================================ heterogeneity
def heterogeneity_blp(df, ry, RT, treatments, focus, modifiers):
    """Best linear projection of the effect of each focus driver on standardized site traits:
    effect_k(site) = b0 + sum_m b_m * z(modifier_m). Other treatments stay in the model."""
    g1, g2 = df["PROGRAM"].to_numpy(), est.spatial_blocks(df)
    cols, names = [RT], list(treatments)
    for f in focus:
        j = treatments.index(f)
        for m in modifiers:
            z = zscore(df[m].to_numpy(float))
            cols.append((RT[:, j] * z)[:, None])
            names.append(f"{f} x {m}")
    X = np.column_stack(cols)
    b, V, crit = cluster_vcov(ry, X, g1, g2)
    return effect_table(names, b, V, crit, "M6_BLP")


def subgroup_effects(df, ry, RT, treatments, focus, group_col, min_sites=50, min_programs=3):
    """Separate effect of each focus driver in each group (e.g. taxon, biome)."""
    out = []
    g1, g2 = df["PROGRAM"].to_numpy(), est.spatial_blocks(df)
    for g, idx in df.groupby(group_col).groups.items():
        d = df.loc[idx]
        if d["assemblageID"].nunique() < min_sites or d["PROGRAM"].nunique() < min_programs:
            continue
        ii = df.index.get_indexer(idx)
        b, V, crit = cluster_vcov(ry[ii], RT[ii], g1[ii], g2[ii])
        t = effect_table(treatments, b, V, crit, "M6_subgroup")
        t["group"], t["n_sites"], t["n_programs"] = g, d["assemblageID"].nunique(), d["PROGRAM"].nunique()
        out.append(t[t["driver"].isin(focus)])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def interaction_curve(tab, V, scales, names, df, loss_quantiles=(0.1, 0.25, 0.5, 0.75, 0.9)):
    """Effect of warming (per typical within-site change) at different forest-loss levels.
    d y / d temp = b_temp + b_inter * (loss_z - mean) / (sd_temp_z * sd_loss_z)."""
    it, ii = names.index("temp_3y"), names.index("temp_x_loss")
    b = tab.set_index("driver")["est"]
    crit = float(tab["crit"].iloc[0])
    loss_site = df.groupby("assemblageID")["cumloss_lag1"].mean()
    rows = []
    for q in loss_quantiles:
        lz = float(loss_site.quantile(q))
        w = (lz - scales["_inter_mean_b"]) / (scales["_inter_sd_a"] * scales["_inter_sd_b"])
        g = np.zeros(len(names)); g[it] = 1; g[ii] = w
        est_ = b["temp_3y"] + w * b["temp_x_loss"]
        se = float(np.sqrt(g @ V @ g))
        rows.append(dict(loss_quantile=q, warming_effect=est_, lo=est_ - crit * se, hi=est_ + crit * se))
    return pd.DataFrame(rows)


# ================================================================ lags
def add_driver_lags(df, drivers_long, cells_col="cell", lags=(1, 2, 3, 4)):
    """Annual temperature and annual forest-loss share at t-1 ... t-k for each row (natural units)."""
    d = drivers_long.sort_values(["cell", "YEAR"]).copy()
    g = d.groupby("cell")
    cols = []
    for v in ["temp", "loss"]:
        for k in lags:
            name = f"{v}_l{k}"
            d[name] = g[v].shift(k)
            cols.append(name)
    out = df.merge(d[["cell", "YEAR"] + cols], left_on=[cells_col, "YEAR"], right_on=["cell", "YEAR"], how="left")
    return out, cols


def cumulative(tab, V, names, prefix):
    """Cumulative effect after 1..K years (running sum of lag coefficients) with CI."""
    idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
    crit = float(tab["crit"].iloc[0])
    rows = []
    for j in range(1, len(idx) + 1):
        g = np.zeros(len(names)); g[idx[:j]] = 1
        e = float(g @ tab["est"].to_numpy()); se = float(np.sqrt(g @ V @ g))
        rows.append(dict(driver=prefix.rstrip("_l"), years=j, cumulative=e, lo=e - crit * se, hi=e + crit * se))
    return pd.DataFrame(rows)


# ================================================================ attribution
def attribution(df_raw, tab, scales, drivers, units_div=None):
    """Per site: change of each driver over the site's record (OLS slope x span, natural units),
    times the M6 effect -> attributed change in log richness. Also the observed richness change.
    Uncertainty: delta method (linear in the effect)."""
    rows = []
    b = tab.set_index("driver")
    for a, d in df_raw.groupby("assemblageID"):
        t = d["YEAR"].to_numpy(float)
        if t.std() == 0:
            continue
        span = t.max() - t.min()
        r = dict(assemblageID=a, span=span)
        tt = t - t.mean()
        for k in drivers + ["y_raw"]:
            slope = (tt * (d[k].to_numpy(float) - d[k].mean())).sum() / (tt ** 2).sum()
            r[f"d_{k}"] = slope * span
        rows.append(r)
    A = pd.DataFrame(rows)
    out = A[["assemblageID", "span"]].copy()
    out["observed"] = A["d_y_raw"]
    total = np.zeros(len(A))
    for k in drivers:
        coef = b.loc[k, "est"] / scales[k]                      # effect per natural unit
        out[f"attr_{k}"] = coef * A[f"d_{k}"]
        out[f"attr_{k}_se"] = np.abs(b.loc[k, "se"] / scales[k] * A[f"d_{k}"])
        out[f"d_{k}"] = A[f"d_{k}"]
        total += out[f"attr_{k}"]
    out["attr_total"] = total
    return out
