"""
Semi-synthetic benchmark for causal attribution of biodiversity change.

Idea: keep everything real (sites, years, gaps, programs, locations, driver values),
but replace the biodiversity outcome with a simulated one whose true effects we know.

Outcome model (log-richness scale):
    y_it = mu + alpha_i + lambda_t
           + sum_k tau_k * Tz_itk                     (true driver effects)
           + gamma * Tz_temp * Tz_loss                (true interaction)
           + h * zb_i * Tz_temp                       (true heterogeneity, only in 'het' scenarios)
           + kS * S_it                                (spatial confounder, unobserved, smooth in space)
           + kX * g(X_it)                             (observed confounder, nonlinear effect)
           + eps_it                                   (AR(1) noise)
    alpha_i = site effect; can depend NONLINEARLY on the site's average drivers (site confounding)

Tz = driver centred at its panel mean and divided by its WITHIN-site-and-year SD,
so all effects are "change in log richness per 1 typical within-site change of the driver".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

TREATMENTS = ["temp_3y", "prec_3y", "cumloss_lag1", "crop_3y"]
CONTROLS = ["logpop_lag1", "urban_3y"]
MODIFIERS = ["base_temp", "base_prec", "treecover2000", "base_crop"]
EARTH_R_KM = 6371.0


# ---------------------------------------------------------------- helpers
def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


def demean_2way(x, site, year, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Remove site means and year means (alternating projections; works for unbalanced panels)."""
    x = np.asarray(x, float).copy()
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    s = pd.factorize(pd.Series(site))[0]
    t = pd.factorize(pd.Series(year))[0]
    ns, nt = s.max() + 1, t.max() + 1
    cs, ct = np.bincount(s, minlength=ns), np.bincount(t, minlength=nt)
    for _ in range(iters):
        old = x.copy()
        for j in range(x.shape[1]):
            x[:, j] -= (np.bincount(s, x[:, j], ns) / cs)[s]
            x[:, j] -= (np.bincount(t, x[:, j], nt) / ct)[t]
        if np.max(np.abs(x - old)) < tol:
            break
    return x[:, 0] if squeeze else x


def ar1_noise(site_codes: np.ndarray, years: np.ndarray, rho: float, sd: float,
              rng: np.random.Generator) -> np.ndarray:
    """AR(1) noise inside each site; gaps of g years use rho**g. Rows must be sorted by site, year."""
    n = len(years)
    e = np.empty(n)
    z = rng.standard_normal(n)
    for i in range(n):
        if i > 0 and site_codes[i] == site_codes[i - 1]:
            r = rho ** (years[i] - years[i - 1])
            e[i] = r * e[i - 1] + np.sqrt(1 - r * r) * sd * z[i]
        else:
            e[i] = sd * z[i]
    return e


def within_ar1(x_within: np.ndarray, site_codes: np.ndarray, years: np.ndarray) -> float:
    """Correlation of within-site deviations between consecutive years."""
    same = (site_codes[1:] == site_codes[:-1]) & (np.diff(years) == 1)
    return float(np.corrcoef(x_within[1:][same], x_within[:-1][same])[0, 1])


# ---------------------------------------------------------------- preparation (done once)
def prepare(panel: pd.DataFrame, outcome: str = "log_richness",
            radius_km: float = 300.0, bandwidth_km: float = 150.0, seed: int = 0) -> dict:
    """Fixed parts of the benchmark that do not change between repeats."""
    rng = np.random.default_rng(seed)
    p = (panel.dropna(subset=[outcome] + TREATMENTS + CONTROLS + MODIFIERS)
              .sort_values(["assemblageID", "YEAR"]).reset_index(drop=True))
    site = pd.factorize(p["assemblageID"])[0]
    year = p["YEAR"].to_numpy()

    # 1) scale drivers by their within-site-and-year SD
    T = p[TREATMENTS].to_numpy(float)
    Tw = demean_2way(T, site, year)
    s_within = Tw.std(axis=0)
    Tz = (T - T.mean(axis=0)) / s_within
    Tz_w = Tw / s_within

    # 2) calibration numbers from the REAL outcome
    y = p[outcome].to_numpy(float)
    y_site_dm = y - pd.Series(y).groupby(site).transform("mean").to_numpy()
    y_w = demean_2way(y, site, year)
    calib = dict(
        mean=float(y.mean()),
        total_sd=float(y.std()),
        between_sd=float(pd.Series(y).groupby(site).mean().std()),
        within_sd=float(y_w.std()),
        year_sd=float(pd.Series(y_site_dm).groupby(year).mean().std()),
        ar1=within_ar1(y_w, site, year),
    )
    calib["within_share"] = calib["within_sd"] ** 2 / calib["total_sd"] ** 2
    # noise AR(1) value that reproduces the REAL year-to-year correlation AFTER site/year demeaning
    grid = np.round(np.arange(-0.4, 0.91, 0.1), 2)
    got = [within_ar1(demean_2way(ar1_noise(site, year, r, 1.0, rng), site, year), site, year) for r in grid]
    calib["noise_rho"] = float(np.interp(calib["ar1"], got, grid)) if np.all(np.diff(got) > 0) \
        else float(grid[np.argmin(np.abs(np.array(got) - calib["ar1"]))])

    # 3) spatial confounder S: smooth regional average of OTHER cells' driver shocks
    #    (temperature + forest-loss within-deviations), separately for each year
    shock = zscore(Tz_w[:, 0]) + zscore(Tz_w[:, 2])
    cy = (pd.DataFrame({"cell": p["cell"], "YEAR": year, "lat": p["LATITUDE"],
                        "lon": p["LONGITUDE"], "shock": shock})
            .groupby(["cell", "YEAR"]).agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                           shock=("shock", "mean")).reset_index())
    cy["S"] = 0.0
    for yr, d in cy.groupby("YEAR"):
        X = np.radians(d[["lat", "lon"]].to_numpy())
        tree = BallTree(X, metric="haversine")
        ind, dist = tree.query_radius(X, r=radius_km / EARTH_R_KM, return_distance=True)
        vals = d["shock"].to_numpy()
        out = np.zeros(len(d))
        for i, (ii, dd) in enumerate(zip(ind, dist)):
            keep = dd > 1e-9                                   # exclude the cell itself
            if keep.any():
                w = np.exp(-0.5 * (dd[keep] * EARTH_R_KM / bandwidth_km) ** 2)
                out[i] = np.sum(w * vals[ii[keep]]) / np.sum(w)
        cy.loc[d.index, "S"] = out
    S = p[["cell", "YEAR"]].merge(cy[["cell", "YEAR", "S"]], on=["cell", "YEAR"], how="left")["S"].to_numpy()
    S = zscore(demean_2way(S, site, year))                    # pure within-site regional shock

    # 4) observed confounder X: linked to temperature and forest-loss shocks + its own AR noise
    eta = ar1_noise(site, year, rho=0.5, sd=1.0, rng=rng)
    X = 0.5 * zscore(Tz_w[:, 0]) + 0.5 * zscore(Tz_w[:, 2]) + 0.8 * eta
    X = zscore(X + 0.7 * rng.standard_normal(site.max() + 1)[site])   # plus a site-level part
    gX = np.sin(1.5 * X) + 0.3 * (X ** 2 - 1)                          # nonlinear effect
    gX = zscore(gX)                                                    # sd 1 (site part is absorbed by site effects)

    # 5) site-level quantities
    n_sites = site.max() + 1
    Tbar = np.column_stack([pd.Series(Tz[:, k]).groupby(site).mean().to_numpy()
                            for k in range(len(TREATMENTS))])
    Xbar = pd.Series(X).groupby(site).mean().to_numpy()
    mods = p.groupby(site)[MODIFIERS].first().to_numpy(float)
    zt, zl, zc, zx = (zscore(Tbar[:, 0]), zscore(Tbar[:, 2]), zscore(Tbar[:, 3]), zscore(Xbar))
    f_site = zscore(zt + 0.5 * zt ** 2 + 0.8 * np.tanh(2 * zl) + zl     # monotone + nonlinear parts
                    + 0.5 * zc * zx + 0.3 * zscore(mods[:, 2]) ** 2)
    zb_temp = zscore(mods[:, 0])                               # baseline temperature (for heterogeneity)

    inter = zscore(Tz[:, 0]) * zscore(Tz[:, 2])                # centred temp x loss product
    inter = inter - inter.mean()

    return dict(panel=p, site=site, year=year, Tz=Tz, Tz_w=Tz_w, s_within=s_within,
                calib=calib, S=S, X=X, gX=gX, inter=inter, f_site=f_site,
                zb_temp=zb_temp, n_sites=n_sites)


# ---------------------------------------------------------------- one simulated dataset
def simulate(prep: dict, scenario: dict, effects: dict, seed: int):
    """Return (data frame for estimation, truth dict)."""
    rng = np.random.default_rng(seed)
    c = prep["calib"]
    site, year = prep["site"], prep["year"]
    sw = c["within_sd"]
    Tz = prep["Tz"]

    eff = {k: (0.0 if scenario.get("null") else v) for k, v in effects.items()}
    tau = np.array([eff[k] for k in TREATMENTS]) * sw
    gamma = eff["temp_x_loss"] * sw * scenario.get("interaction", 1.0)
    h = eff["het_temp"] * sw * scenario.get("het", 0.0)

    signal = Tz @ tau + gamma * prep["inter"] + h * prep["zb_temp"][site] * Tz[:, 0]
    conf = scenario.get("kS", 0.0) * sw * prep["S"] + scenario.get("kX", 0.0) * sw * prep["gX"]
    for name, k in scenario.get("extra", {}).items():          # extra confounders, e.g. C_trend
        conf = conf + k * sw * prep[name]

    # noise fills the rest so the WITHIN-site variance matches the real data (x noise multiplier)
    sys_w = demean_2way(signal + conf, site, year)
    target_var = sw ** 2 * scenario.get("noise", 1.0)
    eps_var = max(target_var - sys_w.var(), 0.2 * sw ** 2)
    eps = ar1_noise(site, year, c["noise_rho"], np.sqrt(eps_var), rng)

    # site effects: random part + (optionally) nonlinear function of the site's average drivers
    kA = scenario.get("kA", 0.0)
    alpha = c["between_sd"] * (np.sqrt(1 - kA ** 2) * rng.standard_normal(prep["n_sites"])
                               + kA * prep["f_site"])
    years_u = np.unique(year)
    lam = dict(zip(years_u, rng.normal(0, c["year_sd"], len(years_u))))

    y = c["mean"] + alpha[site] + np.vectorize(lam.get)(year) + signal + conf + eps

    p = prep["panel"]
    df = pd.DataFrame({"assemblageID": p["assemblageID"], "PROGRAM": p["PROGRAM"], "cell": p["cell"],
                       "YEAR": year, "LATITUDE": p["LATITUDE"], "LONGITUDE": p["LONGITUDE"], "y": y})
    for k, name in enumerate(TREATMENTS):
        df[name] = Tz[:, k]
    df["temp_x_loss"] = prep["inter"]
    df["X_obs"] = prep["X"]                       # observed confounder (methods may use it)
    for col in CONTROLS + MODIFIERS:
        df[col] = p[col].to_numpy()

    truth = {k: float(v) for k, v in zip(TREATMENTS, tau)}
    truth["temp_x_loss"] = float(gamma)
    truth["het_temp_slope"] = float(h)
    return df, truth


SCENARIOS = {
    "S0_clean":        dict(),
    "S1_site":         dict(kA=0.8),
    "S2_site_nonlinX": dict(kA=0.8, kX=0.3),
    "S3_spatial":      dict(kS=0.3),
    "S4_all":          dict(kA=0.8, kX=0.3, kS=0.3),
    "S5_all_null":     dict(kA=0.8, kX=0.3, kS=0.3, null=True),
    "S6_all_het":      dict(kA=0.8, kX=0.3, kS=0.3, het=1.0),
    "S7_all_lownoise": dict(kA=0.8, kX=0.3, kS=0.3, noise=0.5),
    "S8_trend":        dict(kA=0.8, kX=0.3, extra={"C_trend": 0.3}),
}

EFFECTS = {             # in units of the real within-site SD of the outcome, per 1 within-SD of driver
    "temp_3y": -0.15,
    "prec_3y": 0.08,
    "cumloss_lag1": -0.12,
    "crop_3y": -0.06,
    "temp_x_loss": -0.06,
    "het_temp": 0.06,
}
