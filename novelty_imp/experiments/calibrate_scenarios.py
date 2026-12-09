"""Calibrate λ_max for each non-uniform OD pattern, exactly as the base calibrated uniform demand
(experiments/calibrate_density.py): rule-based control, flat Poisson demand, seeds 42-44; λ is
stable if vehicles-in-network stops growing (slope over the second half < 0.1 veh/s); λ_max is the
last λ before the first unstable one. Writes capacity.<pattern> to novelty_imp/configs/calibration.yaml.

    python -m novelty_imp.experiments.calibrate_scenarios
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.calibrate_density import growth_slope
from novelty_imp.qits_nv.config import NV_ROOT, load_config, save_calibration
from novelty_imp.qits_nv.scenarios import generate_scenario
from qits.agents.rule_based import RuleBasedController
from qits.traffic.grid import Grid
from qits.traffic.simulator import TrafficSimulator


def run_one(job):
    pattern, lam, seed, slope_tol = job
    cfg = load_config()
    spec = {**cfg["scenarios"][pattern], "profile": "flat"}      # capacity of the OD pattern itself
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_scenario(g, lam, cfg["simulation"]["duration_s"], seed,
                               cfg["demand"]["min_hops"], spec, pattern)
    res = TrafficSimulator(cfg, demand, RuleBasedController.from_config(cfg), seed).run()
    slope = growth_slope(res["steps"])
    return {"pattern": pattern, "lambda": lam, "seed": seed, "slope_veh_per_s": slope,
            "stable": slope < slope_tol, "completion_rate": res["summary"]["completion_rate"],
            "avg_delay_s": res["summary"]["avg_delay_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=["directional"])
    ap.add_argument("--lams", type=float, nargs="+", default=list(np.arange(1.0, 7.01, 0.25)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--slope-tol", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"

    jobs = [(p, float(l), s, args.slope_tol) for p in args.patterns for l in args.lams for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(run_one, jobs)))
    out = NV_ROOT / "results" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scenario_calibration.csv", index=False)

    found = {}
    for p, d in df.groupby("pattern"):
        by = d.groupby("lambda").agg(all_stable=("stable", "all"), slope=("slope_veh_per_s", "mean"),
                                     delay=("avg_delay_s", "mean"), done=("completion_rate", "mean"))
        print(f"\n{p}\n{by.round(3).to_string()}")
        first_bad = by.index[~by.all_stable].min() if (~by.all_stable).any() else np.inf
        ok = by.index[by.index < first_bad]
        found[p] = float(ok.max()) if len(ok) else float(by.index.min())
        print(f"λ_max[{p}] = {found[p]}")
    save_calibration({"capacity": found})


if __name__ == "__main__":
    main()
