"""Tune max-pressure's minimum green time on tuning seeds outside the test set (42-71).

Grid search over min_green; objective = mean all-vehicle delay (avg_delay_all_s) over the uniform
and directional OD patterns (flat profile) at the three density levels. The DQN baselines were
trained and Q-ITS pre-trained on seeds outside the test set too, so all methods are tuned alike.

    python -m novelty_imp.experiments.tune_max_pressure
Writes max_pressure.min_green_s to novelty_imp/configs/calibration.yaml.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from novelty_imp.qits_nv.config import NV_ROOT, load_config, save_calibration, scenario_lambdas
from novelty_imp.qits_nv.max_pressure import MaxPressureController
from novelty_imp.qits_nv.metrics import gridlock_safe_summary
from novelty_imp.qits_nv.scenarios import generate_scenario
from qits.traffic.grid import Grid
from qits.traffic.simulator import TrafficSimulator


def run_one(job):
    min_green, pattern, density, seed = job
    cfg = load_config()
    spec = {**cfg["scenarios"][pattern], "profile": "flat"}
    lam = scenario_lambdas(cfg, pattern)[density]
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_scenario(g, lam, cfg["simulation"]["duration_s"], seed,
                               cfg["demand"]["min_hops"], spec, pattern)
    ctl = MaxPressureController(cfg["max_pressure"]["decision_s"], "device", min_green)
    sim = TrafficSimulator(cfg, demand, ctl, seed)
    res = sim.run()
    return {"min_green": min_green, "pattern": pattern, "density": density, "seed": seed,
            "avg_delay_s": res["summary"]["avg_delay_s"], **gridlock_safe_summary(sim, res),
            "completion_rate": res["summary"]["completion_rate"], "switches": ctl.n_switch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-greens", type=int, nargs="+", default=[5, 10, 15, 20, 25, 30, 40])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    assert not set(args.seeds) & set(range(42, 72)), "tuning seeds must be outside the test set"

    cfg = load_config()
    densities = list(cfg["demand"]["density_levels"])
    jobs = [(m, p, d, s) for m in args.min_greens for p in ("uniform", "directional")
            for d in densities for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(run_one, jobs)))
    out = NV_ROOT / "results" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "max_pressure_tuning.csv", index=False)

    table = df.pivot_table(index="min_green", columns=["pattern", "density"], values="avg_delay_all_s")
    table["objective"] = table.mean(axis=1)
    pd.set_option("display.width", 250)
    print(table.round(2).to_string())
    best = int(table["objective"].idxmin())
    print(f"\nbest min_green = {best} s")
    save_calibration({"max_pressure": {"min_green_s": best}})


if __name__ == "__main__":
    main()
