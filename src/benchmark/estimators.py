"""
Six estimators compared in the benchmark (and later used on real data).

All estimate a partially linear model with several treatments:
    y = sum_k theta_k * T_k + nuisance(W) + error
and return, for each treatment k: estimate and cluster-robust standard error.

  M1  two_step_change_score   slope of y over years vs slopes of drivers (what most ecology papers do)
  M2  twfe_ols                two-way fixed effects, linear controls
  M3  dml_pooled              DML, ignores panel structure
  M4  dml_within              DML on site/year-demeaned data (econometric panel DML)
  M5  dml_cre                 DML with correlated random effects (Mundlak site means)
  M6  dml_cre_spatial         OURS: within-site targets + distributional Mundlak features
                              + spatial lags of driver shocks + program x space clustered inference
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .dgp import demean_2way

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


# ---------------------------------------------------------------- inference helpers
def _meat(X, u, groups):
    g = pd.factorize(pd.Series(groups))[0]
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, X * u[:, None])
    return S.T @ S, G


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray, groups2: np.ndarray | None = None):
    """OLS without intercept + cluster-robust standard errors.
    One-way (groups) or two-way (groups and groups2, Cameron-Gelbach-Miller)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    n, k = X.shape
    M1, G1 = _meat(X, u, groups)
    if groups2 is None:
        c = G1 / max(G1 - 1, 1) * (n - 1) / max(n - k, 1)
        meat = c * M1
    else:
        M2, G2 = _meat(X, u, groups2)
        inter = pd.Series(groups).astype(str).to_numpy() + "|" + pd.Series(groups2).astype(str).to_numpy()
        M12, _ = _meat(X, u, inter)
        G = min(G1, G2)
        c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
        meat = c * (M1 + M2 - M12)
    V = XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.clip(np.diag(V), 0, None))


def spatial_blocks(df, n_blocks: int = 30, seed: int = 0) -> np.ndarray:
    """Spatial blocks for clustering: k-means on 3-D coordinates of the cells."""
    from sklearn.cluster import KMeans
    la, lo = np.radians(df["LATITUDE"].to_numpy()), np.radians(df["LONGITUDE"].to_numpy())
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    cells = pd.DataFrame(xyz, columns=list("xyz")).assign(cell=df["cell"].to_numpy()).groupby("cell").mean()
    km = KMeans(n_clusters=min(n_blocks, len(cells)), n_init=4, random_state=seed).fit(cells.to_numpy())
    return df["cell"].map(pd.Series(km.labels_, index=cells.index)).to_numpy()


def _out(names, b, se, method):
    return {n: dict(method=method, est=float(bi), se=float(si)) for n, bi, si in zip(names, b, se)}


# ---------------------------------------------------------------- M1 two-step change score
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
    b, se = cluster_ols(s["y"].to_numpy(), X, s["PROGRAM"].to_numpy())
    return _out(treatments, b[1:len(treatments) + 1], se[1:len(treatments) + 1], "M1_change_score")


# ---------------------------------------------------------------- M2 two-way fixed effects
def twfe_ols(df, treatments, controls, modifiers=None, **_):
    site, year = df["assemblageID"].to_numpy(), df["YEAR"].to_numpy()
    Y = demean_2way(df["y"].to_numpy(float), site, year)
    X = demean_2way(df[treatments + controls].to_numpy(float), site, year)
    b, se = cluster_ols(Y, X, df["PROGRAM"].to_numpy())
    k = len(treatments)
    return _out(treatments, b[:k], se[:k], "M2_twfe")


# ---------------------------------------------------------------- generic cross-fitted DML
def _crossfit_residuals(targets: np.ndarray, W: np.ndarray, groups: np.ndarray,
                        n_folds: int, seed: int, n_jobs: int) -> np.ndarray:
    """Out-of-fold residuals of every target column given features W (folds grouped by PROGRAM)."""
    res = np.zeros_like(targets, dtype=float)
    gkf = GroupKFold(n_splits=n_folds)
    for tr, te in gkf.split(W, groups=groups):
        for j in range(targets.shape[1]):
            m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed + j, n_jobs=n_jobs)
            m.fit(W[tr], targets[tr, j])
            res[te, j] = targets[te, j] - m.predict(W[te])
    return res


def _dml(df, treatments, W, method, n_folds=5, seed=0, n_jobs=-1, y=None, T=None, space_cluster=False):
    y = df["y"].to_numpy(float) if y is None else y
    T = df[treatments].to_numpy(float) if T is None else T
    groups = df["PROGRAM"].to_numpy()
    R = _crossfit_residuals(np.column_stack([y, T]), W, groups, n_folds, seed, n_jobs)
    g2 = spatial_blocks(df) if space_cluster else None
    b, se = cluster_ols(R[:, 0], R[:, 1:], groups, g2)
    return _out(treatments, b, se, method)


# ---------------------------------------------------------------- feature builders
def site_means(df, cols):
    return df.groupby("assemblageID")[cols].transform("mean").to_numpy(float)


def regional_context(df, cols, ks=(5, 15, 40)):
    """Spatial lags: for each row, the mean of each column over the k nearest OTHER cells in the
    same year (several k = several spatial scales). Leaves the own cell out, so the local change
    itself is never used. Generic spatial-econometrics device, no tuning to a kernel or radius."""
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


# ---------------------------------------------------------------- M3..M6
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


def _cre_features(df, treatments, controls, modifiers):
    return np.column_stack([df[controls + modifiers].to_numpy(float),
                            site_means(df, controls + treatments),
                            df[["YEAR"]].to_numpy(float)])


def dml_cre(df, treatments, controls, modifiers, **kw):
    W = _cre_features(df, treatments, controls, modifiers)
    return _dml(df, treatments, W, "M5_dml_cre", **kw)


def site_sds(df, cols):
    return df.groupby("assemblageID")[cols].transform("std").fillna(0).to_numpy(float)


def dml_cre_spatial(df, treatments, controls, modifiers, ks=(5, 15, 40), **kw):
    """OURS. Three changes compared with econometric panel DML:
    (1) outcome and treatments are demeaned WITHIN SITE (removes site effects exactly, which
        dominate ecological panels: ~97% of variance is between sites);
    (2) nuisance features stay in LEVELS + site mean and site SD of controls and treatments
        ('distributional Mundlak'), so nonlinear confounding is still learnable;
    (3) location + spatial lags of driver SHOCKS (mean of k nearest other cells, same year),
        to absorb smooth regional confounding."""
    a = df["assemblageID"]
    y = df["y"].to_numpy(float)
    y = y - pd.Series(y).groupby(a.to_numpy()).transform("mean").to_numpy()
    T = df[treatments].to_numpy(float) - site_means(df, treatments)
    shocks = df[["assemblageID", "cell", "YEAR", "LATITUDE", "LONGITUDE"]].copy()
    sh_cols = treatments + controls
    shocks[sh_cols] = df[sh_cols].to_numpy(float) - site_means(df, sh_cols)
    W = np.column_stack([df[controls + modifiers].to_numpy(float),
                         site_means(df, controls + treatments), site_sds(df, controls),
                         df[["YEAR", "LATITUDE", "LONGITUDE"]].to_numpy(float),
                         regional_context(shocks, sh_cols, ks)])
    kw.setdefault("space_cluster", True)          # (4) two-way clustered inference: program x space
    return _dml(df, treatments, W, "M6_ours", y=y, T=T, **kw)


METHODS = {
    "M1_change_score": two_step_change_score,
    "M2_twfe": twfe_ols,
    "M3_dml_pooled": dml_pooled,
    "M4_dml_within": dml_within,
    "M5_dml_cre": dml_cre,
    "M6_ours": dml_cre_spatial,
}
