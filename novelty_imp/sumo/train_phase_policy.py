"""Train PQ-ITS v2 (quantum circuit or classical twin) on SUMO: the procedure of
novelty_imp/experiments/train_phase_policy.py (v2 features, max green, warm start by imitating
max-pressure, episodic SPSA with Spall gains and common random numbers, best-on-validation θ),
with every episode run closed-loop in SUMO (sumo_imp.SumoSimulator).

Budget on 25 x 25 (a SUMO episode takes 10-20 min there): 60 SPSA iterations of 600 s episodes by
default (the 5 x 5 novelty training used 100 x 1200 s); quantum and classical get the same budget.

Demand: fresh randomTrips trips at the --demand density levels (default closed_loop), seeds outside
the test seeds 42-71: training <seed>+, imitation 3500+, validation 3900+. Objective per episode =
all-vehicle delay / rule-based all-vehicle delay at that density in the SUMO evaluation (so the three
levels weigh equally); run sumo_imp's run_eval for rule_based first. Training uses the exact circuit;
noise and shots apply at test time.

    python -m novelty_imp.sumo.train_phase_policy --kind quantum --seed 3000 --base-port 20000
    python -m novelty_imp.sumo.train_phase_policy --rows 5 --iters 3 --episode-s 300 --workers 6   # test
Every episode uses its own TraCI port (base_port + counter); runs that train at the same time need
--base-port values at least 1000 apart. Keep ports below 32768 (Linux uses the ports above for
outgoing connections).
Output: novelty_imp/results/sumo/<R>x<C>/theta_{kind}_v2_s<seed><suffix>.npy, train_..._s<seed><suffix>.csv
"""
import argparse
import itertools
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import novelty_imp.sumo  # noqa: F401  (paths)
import numpy as np
import pandas as pd

from common import GridMap  # noqa: E402
from generate_demand import make_trips, trips_to_frame  # noqa: E402
from novelty_imp.experiments.train_phase_policy import (PressureRule, _controller,  # noqa: E402
                                                        imitate_max_pressure, make_policy)
from novelty_imp.sumo.controllers import phase_dir, theta_path, with_novelty  # noqa: E402
from sumo_imp.config import DEMANDS, Demand, load_config, results_dir  # noqa: E402
from sumo_imp.simulator import SumoSimulator  # noqa: E402

DENSITIES = ["low", "medium", "high"]


def _episode(rows, demand_name, density, seed, episode_s, ctl, port):
    cfg, scfg = load_config(rows)
    cfg = with_novelty(cfg)
    gmap = GridMap(scfg)
    lam = Demand(scfg, demand_name).lambdas()[density]
    with tempfile.TemporaryDirectory() as tmp:
        demand = trips_to_frame(gmap, make_trips(scfg, lam, seed, Path(tmp) / "trips.xml"))
    if callable(ctl):
        ctl = ctl(cfg)
    sim = SumoSimulator(cfg, scfg, demand, ctl, seed, port=port, gmap=gmap, duration=episode_s)
    return sim.run()["summary"], ctl


def run_episode(job):
    kind, theta, density, seed, episode_s, rows, demand_name, ref, port = job
    summary, _ = _episode(rows, demand_name, density, seed, episode_s,
                          lambda cfg: _controller(cfg, make_policy(kind), theta, "v2", True, rng_seed=seed), port)
    return summary["avg_delay_all_s"] / ref[density]


def collect_states(job):
    density, seed, episode_s, rows, demand_name, port = job

    def make(cfg):
        ctl = _controller(cfg, PressureRule(), np.zeros(1), "v2", True)
        ctl.record = []
        return ctl
    _, ctl = _episode(rows, demand_name, density, seed, episode_s, make, port)
    return np.concatenate(ctl.record)


def reference_delays(scfg, demand):
    path = results_dir(scfg) / f"eval{demand.suffix}" / "summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; first run: python -m sumo_imp.experiments.run_eval "
                                f"--demand {demand.name} --controllers rule_based")
    df = pd.read_csv(path)
    rb = df[df.controller == "rule_based"].groupby("density").avg_delay_all_s.mean()
    missing = set(DENSITIES) - set(rb.index)
    if missing:
        raise RuntimeError(f"no rule_based results for {sorted(missing)} in {path}")
    return {d: float(rb[d]) for d in DENSITIES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["quantum", "classical"], default="quantum")
    ap.add_argument("--rows", type=int)
    ap.add_argument("--demand", default="closed_loop", choices=DEMANDS)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--episode-s", type=int, default=600)
    ap.add_argument("--c", type=float, default=0.15, help="SPSA perturbation size")
    ap.add_argument("--first-step", type=float, default=0.05, help="size of the first update per parameter")
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--base-port", type=int, default=20000)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    _, scfg = load_config(args.rows)
    rows = scfg["network"]["rows"]
    dem = Demand(scfg, args.demand)
    ref = reference_delays(scfg, dem)
    tag = f"{args.kind}_v2_s{args.seed}{dem.suffix}"
    out = phase_dir(scfg)
    out.mkdir(parents=True, exist_ok=True)
    port = itertools.count(args.base_port)
    print(f"[{tag}] demand {args.demand} {dem.lambdas()}, reference (rule-based) delay {ref}", flush=True)
    print(f"[{tag}] SPSA: iters {args.iters}, episode {args.episode_s} s, c {args.c}, first step {args.first_step}, "
          f"validation every {args.val_every}", flush=True)

    rng = np.random.default_rng(args.seed)
    policy = make_policy(args.kind)
    theta = policy.init_params(rng)
    A, alpha, gamma = 10, 0.602, 0.101
    a = None
    val_seeds = [3900 + i for i in range(len(DENSITIES))]

    def job(th, d, s):
        return (args.kind, th, d, s, args.episode_s, rows, args.demand, ref, next(port))

    def validate(ex, th):
        return float(np.mean(list(ex.map(run_episode, [job(th, d, s) for d, s in zip(DENSITIES, val_seeds)]))))

    log, tic = [], time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        im_jobs = [(d, 3500 + i, args.episode_s, rows, args.demand, next(port)) for i in range(2) for d in DENSITIES]
        X = np.concatenate(list(ex.map(collect_states, im_jobs)))
        X = X[np.random.default_rng(0).choice(len(X), min(len(X), 4000), replace=False)]
        theta, fit, agree = imitate_max_pressure(policy, theta, X)
        print(f"[{tag}] warm start: imitated max-pressure on {len(X)} states, cross-entropy {fit:.3f}, "
              f"agreement {100 * agree:.1f} % ({(time.perf_counter() - tic) / 60:.1f} min)", flush=True)
        best_val, best_theta = validate(ex, theta), theta.copy()
        print(f"[{tag}] {policy.n_params} params, initial validation J = {best_val:.4f}", flush=True)
        for k in range(args.iters):
            ck = args.c / (k + 1) ** gamma
            delta = rng.choice([-1.0, 1.0], size=theta.shape)
            seeds = [args.seed + 3 * k + i for i in range(len(DENSITIES))]
            jobs = [job(theta + ck * delta, d, s) for d, s in zip(DENSITIES, seeds)] + \
                   [job(theta - ck * delta, d, s) for d, s in zip(DENSITIES, seeds)]
            J = np.array(list(ex.map(run_episode, jobs)))
            j_plus, j_minus = J[:3].mean(), J[3:].mean()
            ghat = (j_plus - j_minus) / (2 * ck) * delta
            if a is None:
                a = args.first_step * (A + 1) ** alpha / max(np.abs(ghat).mean(), 1e-6)
            theta = theta - a / (k + 1 + A) ** alpha * ghat
            row = {"iter": k + 1, "J_plus": j_plus, "J_minus": j_minus, "J_mean": (j_plus + j_minus) / 2,
                   "step": float(np.abs(a / (k + 1 + A) ** alpha * ghat).mean())}
            if (k + 1) % args.val_every == 0 or k + 1 == args.iters:
                v = validate(ex, theta)
                row["val_J"] = v
                if v < best_val:
                    best_val, best_theta = v, theta.copy()
                print(f"[{tag}] iter {k + 1:4d}  J={row['J_mean']:.4f}  val={v:.4f}  best={best_val:.4f}  "
                      f"({(time.perf_counter() - tic) / 60:.1f} min)", flush=True)
                np.save(theta_path(scfg, args.kind, args.seed, dem.suffix), best_theta)   # checkpoint
            log.append(row)
            pd.DataFrame(log).to_csv(out / f"train_{tag}.csv", index=False)

    np.save(theta_path(scfg, args.kind, args.seed, dem.suffix), best_theta)
    print(f"[{tag}] best validation J = {best_val:.4f} -> {theta_path(scfg, args.kind, args.seed, dem.suffix)}")


if __name__ == "__main__":
    main()
