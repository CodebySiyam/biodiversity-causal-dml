"""
Estimators compared in the benchmark (and later used on real data).

All causal estimators fit a partially linear model with several treatments:
    y = sum_k theta_k * T_k + nuisance(W) + error
and return, for each treatment k: estimate, cluster-robust standard error, critical value.

  M1  two_step_change_score   slope of y over years vs slopes of drivers (what most ecology papers do)
  M2  twfe_ols                two-way fixed effects, linear controls
  M3  dml_pooled              DML, ignores panel structure
  M4  dml_within              DML on site/year-demeaned data (econometric panel DML)
  M5  dml_cre                 DML with correlated random effects (Mundlak site means)
  M6  dml_ours                OURS (see docstring of dml_ours)
  M7  predict_then_explain    best-predicting ML model + SHAP / finite differences
                              (what most environmental-AI papers do; not a causal method)
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats

from .dgp import demean_2way

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


# ================================================================ inference helpers
def _meat(X, u, groups):
    g = pd.factorize(pd.Series(groups))[0]
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, X * u[:, None])
    return S.T @ S, G


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray, groups2: np.ndarray | None = None):
    """OLS (no intercept) + cluster-robust SEs, one-way or two-way (Cameron-Gelbach-Miller).
    Returns (coef, se, critical value from t with G-1 df; G = smallest number of clusters)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    n, k = X.shape
    M1, G1 = _meat(X, u, groups)
    if groups2 is None:
        G = G1
        meat = M1
    else:
        M2, G2 = _meat(X, u, groups2)
        inter = pd.Series(groups).astype(str).to_numpy() + "|" + pd.Series(groups2).astype(str).to_numpy()
        M12, _ = _meat(X, u, inter)
        G = min(G1, G2)
        meat = M1 + M2 - M12
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = XtX_inv @ (c * meat) @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    crit = float(stats.t.ppf(0.975, df=max(G - 1, 1)))
    return b, se, crit


def spatial_blocks(df, n_blocks: int = 30, seed: int = 0) -> np.ndarray:
    """Spatial blocks for clustering: k-means on 3-D coordinates of the cells."""
    from sklearn.cluster import KMeans
    la, lo = np.radians(df["LATITUDE"].to_numpy()), np.radians(df["LONGITUDE"].to_numpy())
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    cells = pd.DataFrame(xyz, columns=list("xyz")).assign(cell=df["cell"].to_numpy()).groupby("cell").mean()
    km = KMeans(n_clusters=min(n_blocks, len(cells)), n_init=4, random_state=seed).fit(cells.to_numpy())
    return df["cell"].map(pd.Series(km.labels_, index=cells.index)).to_numpy()


def _out(names, b, se, method, crit=1.96, extra=None):
    out = {n: dict(method=method, est=float(bi), se=float(si), crit=float(crit))
           for n, bi, si in zip(names, b, se)}
    if extra:
        for n in out:
            out[n].update(extra.get(n, {}))
    return out


# ================================================================ M1 two-step change score
def two_step_change_score(df, treatments, controls, modifiers=None, **_):
    """Per assemblage: OLS slope over years of y and of each driver; then regress y-slope on driver slopes."""
    rows = []
    for a, d in df.groupby("assemblageID", sort=False):
        t = d["YEAR"].to_numpy(float)
        t = t - t.mean()
        denom = (t ** 2).sum()
        if denom == 0:
            continue
        vals = {c: (t * (d[c].to_numpy(float) - d[c].mean())).sum() / denom for c in ["y"] + treatments + controls}
        vals["PROGRAM"] = d["PROGRAM"].iloc[0]
        rows.append(vals)
    s = pd.DataFrame(rows)
    X = np.column_stack([np.ones(len(s))] + [s[c] for c in treatments + controls])
    b, se, crit = cluster_ols(s["y"].to_numpy(), X, s["PROGRAM"].to_numpy())
    k = len(treatments)
    return _out(treatments, b[1:k + 1], se[1:k + 1], "M1_change_score", crit)


# ================================================================ M2 two-way fixed effects
def twfe_ols(df, treatments, controls, modifiers=None, **_):
    site, year = df["assemblageID"].to_numpy(), df["YEAR"].to_numpy()
    Y = demean_2way(df["y"].to_numpy(float), site, year)
    X = demean_2way(df[treatments + controls].to_numpy(float), site, year)
    b, se, crit = cluster_ols(Y, X, df["PROGRAM"].to_numpy())
    k = len(treatments)
    return _out(treatments, b[:k], se[:k], "M2_twfe", crit)


# ================================================================ cross-fitting machinery
def balanced_group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Random fold id per row; whole groups (programs) stay together; folds balanced by row count."""
    rng = np.random.default_rng(seed)
    sizes = pd.Series(groups).value_counts()
    order = sizes.index.to_numpy()
    rng.shuffle(order)
    order = sorted(order, key=lambda g: -sizes[g])            # big groups first, random tie order
    load = np.zeros(n_folds)
    fold_of = {}
    for g in order:
        f = int(np.argmin(load + rng.random(n_folds) * 1e-9))
        fold_of[g] = f
        load[f] += sizes[g]
    return pd.Series(groups).map(fold_of).to_numpy()


def _crossfit_residuals(targets, W, groups, n_folds, seed, n_jobs):
    """Out-of-fold residuals of every target column given features W."""
    folds = balanced_group_folds(groups, n_folds, seed)
    res = np.zeros_like(targets, dtype=float)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        for j in range(targets.shape[1]):
            m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed + j, n_jobs=n_jobs)
            m.fit(W[tr], targets[tr, j])
            res[te, j] = targets[te, j] - m.predict(W[te])
    return res


def _dml(df, treatments, W, method, n_folds=5, seed=0, n_jobs=-1, y=None, T=None,
         space_cluster=False, n_rep_cf=1):
    """Cross-fitted partially linear DML with several treatments.
    n_rep_cf > 1: repeated cross-fitting with different random fold splits; median aggregation
    with split-variance correction (Chernozhukov et al. 2018)."""
    y = df["y"].to_numpy(float) if y is None else y
    T = df[treatments].to_numpy(float) if T is None else T
    groups = df["PROGRAM"].to_numpy()
    g2 = spatial_blocks(df) if space_cluster else None
    bs, ses = [], []
    for r in range(n_rep_cf):
        R = _crossfit_residuals(np.column_stack([y, T]), W, groups, n_folds, seed + 1000 * r, n_jobs)
        b, se, crit = cluster_ols(R[:, 0], R[:, 1:], groups, g2)
        bs.append(b); ses.append(se)
    bs, ses = np.array(bs), np.array(ses)
    b = np.median(bs, axis=0)
    se = np.sqrt(np.median(ses ** 2 + (bs - b) ** 2, axis=0))
    return _out(treatments, b, se, method, crit)


# ================================================================ feature builders
def site_means(df, cols):
    return df.groupby("assemblageID")[cols].transform("mean").to_numpy(float)


def site_sds(df, cols):
    return df.groupby("assemblageID")[cols].transform("std").fillna(0).to_numpy(float)


def regional_context(df, cols, ks=(5, 15, 40)):
    """Spatial lags: mean of each column over the k nearest OTHER cells in the same year
    (several k = several spatial scales). The own cell is left out."""
    from sklearn.neighbors import BallTree
    d = df[["cell", "YEAR", "LATITUDE", "LONGITUDE"] + cols].copy()
    cy = d.groupby(["cell", "YEAR"]).mean().reset_index()
    feats = np.full((len(cy), len(cols) * len(ks)), np.nan)
    for yr, g in cy.groupby("YEAR"):
        X = np.radians(g[["LATITUDE", "LONGITUDE"]].to_numpy())
        V = g[cols].to_numpy(float)
        kmax = min(max(ks) + 1, len(g))
        if kmax < 2:
            continue
        ind = BallTree(X, metric="haversine").query(X, k=kmax, return_distance=False)
        nb = ind[:, 1:]                                         # drop the cell itself
        for j, k in enumerate(ks):
            kk = min(k, nb.shape[1])
            feats[g.index, j * len(cols):(j + 1) * len(cols)] = V[nb[:, :kk]].mean(axis=1)
    cols_out = [f"{c}_nb{k}" for k in ks for c in cols]
    cy[cols_out] = feats
    out = d[["cell", "YEAR"]].merge(cy[["cell", "YEAR"] + cols_out], on=["cell", "YEAR"], how="left")
    return np.nan_to_num(out[cols_out].to_numpy(float))


# ================================================================ M3..M5
def dml_pooled(df, treatments, controls, modifiers, **kw):
    W = np.column_stack([df[controls + modifiers].to_numpy(float),
                         df[["LATITUDE", "LONGITUDE", "YEAR"]].to_numpy(float)])
    return _dml(df, treatments, W, "M3_dml_pooled", **kw)


def dml_within(df, treatments, controls, modifiers=None, **kw):
    site, year = df["assemblageID"].to_numpy(), df["YEAR"].to_numpy()
    y = demean_2way(df["y"].to_numpy(float), site, year)
    T = demean_2way(df[treatments].to_numpy(float), site, year)
    W = demean_2way(df[controls].to_numpy(float), site, year)
    return _dml(df, treatments, W, "M4_dml_within", y=y, T=T, **kw)


def dml_cre(df, treatments, controls, modifiers, **kw):
    W = np.column_stack([df[controls + modifiers].to_numpy(float),
                         site_means(df, controls + treatments),
                         df[["YEAR"]].to_numpy(float)])
    return _dml(df, treatments, W, "M5_dml_cre", **kw)


# ================================================================ M6 OURS
def dml_ours(df, treatments, controls, modifiers, ks=(5, 15, 40),
             use_dev=True, use_lags=True, use_inter_ctx=True,
             space_cluster=True, n_rep_cf=3, method="M6_ours", interaction=("temp_3y", "cumloss_lag1"),
             **kw):
    """OURS. Compared with econometric panel DML:
    (1) outcome and treatments demeaned WITHIN SITE exactly (site effects dominate ecological panels);
    (2) nuisance features in LEVELS + site mean, site SD and within-site deviation of controls
        ('distributional Mundlak'), so nonlinear confounding stays learnable;
    (3) spatial lags of driver shocks (k nearest other cells, same year) for regional confounding,
        plus interaction-aware context: own site-mean of one driver x regional shock of the other;
    (4) inference: repeated cross-fitting + two-way clustering (program x space) + t(G-1) critical value.
    Flags switch each component on/off for the ablation study."""
    a = df["assemblageID"].to_numpy()
    y = df["y"].to_numpy(float)
    y = y - pd.Series(y).groupby(a).transform("mean").to_numpy()
    T = df[treatments].to_numpy(float) - site_means(df, treatments)

    parts = [df[controls + modifiers].to_numpy(float),
             site_means(df, controls + treatments), site_sds(df, controls),
             df[["YEAR", "LATITUDE", "LONGITUDE"]].to_numpy(float)]
    if use_dev:
        parts.append(df[controls].to_numpy(float) - site_means(df, controls))
    if use_lags:
        shocks = df[["assemblageID", "cell", "YEAR", "LATITUDE", "LONGITUDE"]].copy()
        sh_cols = treatments + controls
        shocks[sh_cols] = df[sh_cols].to_numpy(float) - site_means(df, sh_cols)
        L = regional_context(shocks, sh_cols, ks)
        parts.append(L)
        if use_inter_ctx and all(c in treatments for c in interaction):
            A, B = interaction
            ia, ib = sh_cols.index(A), sh_cols.index(B)
            mA, mB = site_means(df, [A])[:, 0], site_means(df, [B])[:, 0]
            nc = len(sh_cols)
            for j in range(len(ks)):
                parts.append((mB * L[:, j * nc + ia])[:, None])     # own level of B x regional shock of A
                parts.append((mA * L[:, j * nc + ib])[:, None])     # own level of A x regional shock of B
    W = np.column_stack(parts)
    return _dml(df, treatments, W, method, y=y, T=T, space_cluster=space_cluster, n_rep_cf=n_rep_cf, **kw)


# ================================================================ M7 predict-then-explain (not causal)
M7_FEATURE_SETS = {
    "M7a_predict_drivers": ["drivers", "year"],
    "M7b_predict_+controls": ["drivers", "year", "controls"],
    "M7c_predict_+location": ["drivers", "year", "controls", "location"],
    "M7d_predict_+site_means": ["drivers", "year", "controls", "location", "site_means"],
}


def predict_then_explain(df, treatments, controls, modifiers, feature_set="M7c_predict_+location",
                         n_folds=5, seed=0, n_jobs=-1, delta=0.5, **_):
    """Typical environmental-AI workflow: fit the most accurate model of y, then read driver effects
    from it. Effects = average finite difference f(T_k + delta) - f(T_k - delta) per unit of T_k;
    importance = mean |SHAP| (LightGBM's built-in TreeSHAP). Also reports out-of-fold R^2.
    The product term is NOT given as a feature (trees learn interactions themselves)."""
    main = [t for t in treatments if t != "temp_x_loss"]
    blocks = {"drivers": df[main].to_numpy(float),
              "year": df[["YEAR"]].to_numpy(float),
              "controls": df[controls + modifiers].to_numpy(float),
              "location": df[["LATITUDE", "LONGITUDE"]].to_numpy(float),
              "site_means": site_means(df, controls + main)}
    X = np.column_stack([blocks[b] for b in M7_FEATURE_SETS[feature_set]])
    y = df["y"].to_numpy(float)
    folds = balanced_group_folds(df["PROGRAM"].to_numpy(), n_folds, seed)
    pred = np.zeros(len(y))
    fd = np.zeros((len(y), len(main)))
    shap_abs = np.zeros((len(y), len(main)))
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed, n_jobs=n_jobs).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        contrib = m.predict(X[te], pred_contrib=True)
        shap_abs[te] = np.abs(contrib[:, :len(main)])
        for k in range(len(main)):
            up, dn = X[te].copy(), X[te].copy()
            up[:, k] += delta
            dn[:, k] -= delta
            fd[te, k] = (m.predict(up) - m.predict(dn)) / (2 * delta)
    r2 = 1 - np.mean((y - pred) ** 2) / np.var(y)
    est = fd.mean(axis=0)
    # rough SE of the average finite difference (clustered by program); ignores model uncertainty
    se = [cluster_ols(fd[:, k], np.ones((len(y), 1)), df["PROGRAM"].to_numpy())[1][0] for k in range(len(main))]
    extra = {k: dict(r2=float(r2), shap=float(shap_abs[:, i].mean())) for i, k in enumerate(main)}
    return _out(main, est, se, feature_set, 1.96, extra)


# ================================================================ registry
METHODS = {
    "M1_change_score": two_step_change_score,
    "M2_twfe": twfe_ols,
    "M3_dml_pooled": dml_pooled,
    "M4_dml_within": dml_within,
    "M5_dml_cre": dml_cre,
    "M6_ours": dml_ours,
}
PREDICT_METHODS = {name: partial(predict_then_explain, feature_set=name) for name in M7_FEATURE_SETS}

# ablation: switch off one component of OURS at a time
ABLATIONS = {
    "M6_full": dml_ours,
    "M6_no_dev": partial(dml_ours, use_dev=False, method="M6_no_dev"),
    "M6_no_spatial_lags": partial(dml_ours, use_lags=False, method="M6_no_spatial_lags"),
    "M6_no_inter_ctx": partial(dml_ours, use_inter_ctx=False, method="M6_no_inter_ctx"),
    "M6_one_way_cluster": partial(dml_ours, space_cluster=False, method="M6_one_way_cluster"),
    "M6_single_crossfit": partial(dml_ours, n_rep_cf=1, method="M6_single_crossfit"),
}
