"""Evaluate controllers on every demand scenario with the base protocol (same seeds, 1800 s).

    python -m novelty_imp.experiments.run_eval --seeds 30
    python -m novelty_imp.experiments.run_eval --scenarios uniform --controllers max_pressure
    python -m novelty_imp.experiments.run_eval --controllers qits --workers 6
Output: novelty_imp/results/eval/summary.csv (one row per scenario x controller x density x seed;
        merged with earlier rows, newest wins) and runs/{scenario}/{controller}/..._delay.csv
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from novelty_imp.qits_nv.config import NV_ROOT, load_config
from novelty_imp.qits_nv.data import load_scenario_demand
from novelty_imp.qits_nv.metrics import gridlock_safe_summary
from novelty_imp.qits_nv.registry import DEFAULT, is_known, make_controller
from qits.config import density_lambdas
from qits.traffic.simulator import TrafficSimulator

OUT = NV_ROOT / "results" / "eval"
KEY = ["scenario", "controller", "density", "seed"]


def run_one(job):
    scenario, name, density, seed = job
    cfg = load_config()
    ctl = make_controller(name, cfg, seed)
    tic = time.perf_counter()
    sim = TrafficSimulator(cfg, load_scenario_demand(scenario, density, seed), ctl, seed)
    res = sim.run()
    run_dir = OUT / "runs" / scenario / name
    run_dir.mkdir(parents=True, exist_ok=True)
    trips = res["trips"].assign(minute=res["trips"].t_arrive // 60)
    trips.groupby("minute").delay.mean().reset_index().to_csv(
        run_dir / f"{density}_seed{seed}_delay.csv", index=False)
    extra = ctl.summary() if hasattr(ctl, "summary") else {}
    return {"scenario": scenario, "density": density, "seed": seed, **res["summary"],
            **gridlock_safe_summary(sim, res), **extra,
            "controller": name, "wall_s": time.perf_counter() - tic}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(cfg["scenarios"]))
    ap.add_argument("--controllers", nargs="+", default=DEFAULT,
                    help="registry names; v2 policies take the training seed, e.g. pq2_signals@3000")
    ap.add_argument("--densities", nargs="+", default=list(density_lambdas(cfg)))
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds from base_seed")
    ap.add_argument("--workers", type=int, default=6, help="6 fits in 16 GB RAM with qits")
    args = ap.parse_args()
    unknown = [c for c in args.controllers if not is_known(c)]
    if unknown:
        ap.error(f"unknown controllers: {unknown}")
    os.environ["OMP_NUM_THREADS"] = "1"

    base = cfg["simulation"]["base_seed"]
    jobs = [(sc, c, d, s) for sc in args.scenarios for c in args.controllers
            for d in args.densities for s in range(base, base + args.seeds)]
    print(f"{len(jobs)} runs on {args.workers} workers")
    tic = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    print(f"done in {(time.perf_counter() - tic) / 60:.1f} min")

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "summary.csv"
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates(KEY, keep="last")
    df.to_csv(out, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    cur = df.merge(pd.DataFrame(jobs, columns=KEY), on=KEY)
    for metric in ("avg_delay_all_s", "completion_rate"):
        print(f"\n{metric}")
        print(cur.pivot_table(index=["scenario", "controller"], columns="density", values=metric)
                 .reindex(columns=args.densities).round(3))


if __name__ == "__main__":
    main()
