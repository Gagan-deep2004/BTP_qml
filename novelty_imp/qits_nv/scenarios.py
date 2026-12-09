"""Demand scenarios beyond the base paper's uniform, constant-rate Poisson traffic.

Every scenario keeps the base dataset's mean arrival rate λ for each density level, so the
total number of vehicles is comparable; only *when* and *where* they travel changes.

profile  flat : Poisson(λ) arrivals every second (as in the base paper)
         peak : Poisson(λ·f(t)), f = low -> ramp -> high -> ramp -> low over the run, mean(f) = 1
od       uniform     : random origin/destination at least `min_hops` apart (as in the base paper)
         directional : a `share` of trips start in the west band of `band_cols` columns and end
                       in the east band (a commuter corridor); the rest are uniform
"""
import numpy as np
import pandas as pd

from qits.traffic.demand import generate_demand

SCENARIO_IDS = {"uniform": 0, "peak": 1, "directional": 2, "rush": 3}


def peak_profile(duration_s, low=0.7, high=1.3):
    """λ multiplier per second: low for the first and last sixth, high for the middle third,
    linear ramps in between. Symmetric, so the mean is (low + high) / 2."""
    t = (np.arange(duration_s) + 0.5) / duration_s
    return np.interp(t, [0, 1 / 6, 1 / 3, 2 / 3, 5 / 6, 1], [low, low, high, high, low, low])


def _uniform_od(rng, grid, n, min_hops):
    origin = rng.integers(0, grid.n_nodes, n)
    dest = rng.integers(0, grid.n_nodes, n)
    bad = np.array([grid.manhattan(o, d) < min_hops for o, d in zip(origin, dest)], dtype=bool)
    while bad.any():
        origin[bad] = rng.integers(0, grid.n_nodes, bad.sum())
        dest[bad] = rng.integers(0, grid.n_nodes, bad.sum())
        bad = np.array([grid.manhattan(o, d) < min_hops for o, d in zip(origin, dest)], dtype=bool)
    return origin, dest


def generate_scenario(grid, lam, duration_s, seed, min_hops, spec, name):
    """Demand DataFrame (veh_id, t_depart, origin, dest) for one scenario, density and seed."""
    if spec["profile"] == "flat" and spec["od"] == "uniform":
        return generate_demand(grid, lam, duration_s, seed, min_hops)   # identical to the base data

    rng = np.random.default_rng([seed, SCENARIO_IDS[name]])
    if spec["profile"] == "peak":
        rate = lam * peak_profile(duration_s, spec["low"], spec["high"])
    else:
        rate = np.full(duration_s, lam)
    counts = rng.poisson(rate)
    t_depart = np.repeat(np.arange(duration_s), counts)
    n = len(t_depart)

    origin, dest = _uniform_od(rng, grid, n, min_hops)
    if spec["od"] == "directional":
        cols = np.arange(grid.n_nodes) % grid.cols
        west = np.flatnonzero(cols < spec["band_cols"])
        east = np.flatnonzero(cols >= grid.cols - spec["band_cols"])
        directed = rng.random(n) < spec["share"]
        k = directed.sum()
        origin[directed] = rng.choice(west, k)
        dest[directed] = rng.choice(east, k)

    return pd.DataFrame({"veh_id": np.arange(n), "t_depart": t_depart,
                         "origin": origin, "dest": dest})
