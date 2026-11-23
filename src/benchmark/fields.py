"""
Make the spatial confounder of the benchmark harder and fairer.

The Day-4 spatial confounder S is built only from neighbours' driver shocks.
Here we mix in an INDEPENDENT smooth random field (new pattern every year),
which no method can see. So regional driver averages can only partly
explain S, and the benchmark is not tailored to any method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dgp import demean_2way, zscore

EARTH_R_KM = 6371.0


def random_field(lat, lon, lengthscale_km: float, rng: np.random.Generator, n_features: int = 300):
    """Smooth Gaussian random field on the sphere (random Fourier features)."""
    la, lo = np.radians(lat), np.radians(lon)
    u = EARTH_R_KM * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    w = rng.normal(0, 1 / lengthscale_km, size=(n_features, 3))
    b = rng.uniform(0, 2 * np.pi, n_features)
    a = rng.standard_normal(n_features)
    return np.sqrt(2 / n_features) * np.cos(u @ w.T + b) @ a


def mix_random_field(prep: dict, share: float = 0.5, lengthscale_km: float = 300.0, seed: int = 7) -> dict:
    """Replace prep['S'] with: sqrt(1-share)*S_driver_based + sqrt(share)*S_random (both within-site, sd 1)."""
    rng = np.random.default_rng(seed)
    p, site, year = prep["panel"], prep["site"], prep["year"]
    cells = p[["cell", "YEAR", "LATITUDE", "LONGITUDE"]].groupby(["cell", "YEAR"]).mean().reset_index()
    cells["R"] = 0.0
    for yr, d in cells.groupby("YEAR"):                       # new random pattern every year
        cells.loc[d.index, "R"] = random_field(d["LATITUDE"].to_numpy(), d["LONGITUDE"].to_numpy(),
                                               lengthscale_km, rng)
    R = p[["cell", "YEAR"]].merge(cells[["cell", "YEAR", "R"]], on=["cell", "YEAR"], how="left")["R"].to_numpy()
    R = zscore(demean_2way(R, site, year))
    prep = dict(prep)
    prep["S_driver_part"] = prep["S"]
    prep["S"] = zscore(demean_2way(np.sqrt(1 - share) * prep["S"] + np.sqrt(share) * R, site, year))
    return prep


def add_trend_confounder(prep: dict, share_random: float = 0.5, radius_km: float = 300.0,
                         bandwidth_km: float = 150.0, lengthscale_km: float = 400.0, seed: int = 11) -> dict:
    """Trending regional confounder C_trend (scenario S8), e.g. regional farming intensification.
    Each cell gets a regional SLOPE = mix of (a) the smoothed driver trends of OTHER nearby cells and
    (b) an independent smooth random field; C_trend = slope x (year - mean year), then within-site/year."""
    from sklearn.neighbors import BallTree
    rng = np.random.default_rng(seed)
    p, site, year = prep["panel"], prep["site"], prep["year"]
    shock = zscore(prep["Tz_w"][:, 0]) + zscore(prep["Tz_w"][:, 2])
    tc = year - year.mean()
    d = pd.DataFrame({"site": site, "cell": p["cell"].to_numpy(), "t": tc, "v": shock})
    site_slope = d.groupby("site").apply(lambda g: np.polyfit(g["t"], g["v"], 1)[0] if g["t"].nunique() > 1 else 0.0)
    d["slope"] = d["site"].map(site_slope)
    cells = (d.groupby("cell")["slope"].mean().to_frame()
               .join(p.groupby("cell")[["LATITUDE", "LONGITUDE"]].mean()))
    X = np.radians(cells[["LATITUDE", "LONGITUDE"]].to_numpy())
    ind, dist = BallTree(X, metric="haversine").query_radius(X, r=radius_km / EARTH_R_KM, return_distance=True)
    vals = cells["slope"].to_numpy(); sm = np.zeros(len(cells))
    for i, (ii, dd) in enumerate(zip(ind, dist)):
        keep = dd > 1e-9
        if keep.any():
            w = np.exp(-0.5 * (dd[keep] * EARTH_R_KM / bandwidth_km) ** 2)
            sm[i] = np.sum(w * vals[ii[keep]]) / np.sum(w)
    rnd = random_field(cells["LATITUDE"].to_numpy(), cells["LONGITUDE"].to_numpy(), lengthscale_km, rng)
    slope = np.sqrt(1 - share_random) * zscore(sm) + np.sqrt(share_random) * zscore(rnd)
    C = pd.Series(slope, index=cells.index).reindex(p["cell"]).to_numpy() * tc
    prep = dict(prep)
    prep["C_trend"] = zscore(demean_2way(C, site, year))
    return prep
