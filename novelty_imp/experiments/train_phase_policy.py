"""Train the PQ-ITS phase policy (quantum circuit or its classical twin) with episodic SPSA.

Mirrors the DQN baseline's training (experiments/train_dqn.py): uniform Poisson demand, seeds
outside the test set (here 3000+; DQN uses 2000+), all three density levels, uniform
shortest-path routing. One parameter vector is shared by all intersections.

Each SPSA iteration evaluates θ+cΔ and θ-cΔ on the same three demands (one per density, common
random numbers), i.e. 6 episodes, run in parallel. Objective = mean over densities of
all-vehicle delay / reference delay (rule-based on the uniform test results), so the three
levels weigh equally. Gains follow Spall: a_k = a / (k + 1 + A)^0.602, c_k = c / (k + 1)^0.101,
with a set from the first gradient so the first step moves each parameter by about `first_step`.
Every `val_every` iterations θ is scored on validation demand (seeds 3900+); the best is kept.
Training uses the exact circuit; noise and shots are applied only at test time.

v2 options (added after v1 gridlocked at high demand and trained unstably):
  --features v2    spillback-aware inputs (see phase_controller.py)
  --max-green      safety limit, forced switch after cfg.max_pressure.max_green_s of green
  --warm-start     before SPSA, fit the policy to imitate max-pressure ("switch when the red
                   phase has more pressure", i.e. label = x0 > 0) on states visited by
                   max-pressure on imitation seeds 3500+; both models get the same data and
                   the same optimiser, so neither starts from a lucky or unlucky random point.

    python -m novelty_imp.experiments.train_phase_policy --kind quantum                       (v1)
    python -m novelty_imp.experiments.train_phase_policy --kind quantum --features v2 --max-green \
        --warm-start --episode-s 1200 --first-step 0.05 --seed 3000
Output: novelty_imp/results/phase/theta_{tag}.npy, train_{tag}.csv
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from novelty_imp.qits_nv.config import NV_ROOT, load_config
from novelty_imp.qits_nv.metrics import gridlock_safe_summary
from novelty_imp.qits_nv.phase_controller import PhaseFeatures, PhasePolicyController
from novelty_imp.qits_nv.reupload import ClassicalTwin, ReuploadCircuit
from qits.config import density_lambdas
from qits.traffic.demand import generate_demand
from qits.traffic.grid import Grid
from qits.traffic.simulator import TrafficSimulator

OUT = NV_ROOT / "results" / "phase"
REF_DELAY = {"low": 25.64, "medium": 27.28, "high": 30.87}   # rule-based, uniform, all-vehicle delay
DENSITIES = ["low", "medium", "high"]


def make_policy(kind, layers=3, reupload=True, backend="exact", shots=1024, noise=None, seed=None):
    if kind == "classical":
        return ClassicalTwin()
    return ReuploadCircuit(4, layers, backend, shots, noise, seed, reupload=reupload)


class PressureRule:
    """Max-pressure as a phase policy: switch when the red phase has more pressure (x0 > 0)."""
    is_quantum = False

    def p_switch(self, x, theta):
        return (np.atleast_2d(x)[:, 0] > 0).astype(float)


def _controller(cfg, policy, theta, features, max_green, stochastic=False, rng_seed=0):
    mp = cfg["max_pressure"]
    return PhasePolicyController(policy, theta, mp["decision_s"], mp["min_green_s"],
                                 features=PhaseFeatures(features),
                                 max_green=mp["max_green_s"] if max_green else None,
                                 stochastic=stochastic, rng_seed=rng_seed)


def run_episode(job):
    kind, layers, reupload, features, max_green, stochastic, theta, density, seed, episode_s = job
    cfg = load_config()
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_demand(g, density_lambdas(cfg)[density], episode_s, seed, cfg["demand"]["min_hops"])
    ctl = _controller(cfg, make_policy(kind, layers, reupload), theta, features, max_green,
                      stochastic, rng_seed=seed)        # same seed for θ+ and θ-: common random numbers
    sim = TrafficSimulator(cfg, demand, ctl, seed)
    res = sim.run(episode_s)
    return gridlock_safe_summary(sim, res)["avg_delay_all_s"] / REF_DELAY[density]


def collect_states(job):
    """States (policy inputs) visited while max-pressure controls one imitation episode."""
    features, max_green, density, seed, episode_s = job
    cfg = load_config()
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_demand(g, density_lambdas(cfg)[density], episode_s, seed, cfg["demand"]["min_hops"])
    ctl = _controller(cfg, PressureRule(), np.zeros(1), features, max_green)
    ctl.record = []
    TrafficSimulator(cfg, demand, ctl, seed).run(episode_s)
    return np.concatenate(ctl.record)


def imitate_max_pressure(policy, theta0, X, l2=1e-3):
    """Fit p_switch(x) to the max-pressure decision (x0 > 0) by minimising cross-entropy."""
    y = (X[:, 0] > 0).astype(float)

    def loss(th):
        p = np.clip(policy.p_switch(X, th), 1e-4, 1 - 1e-4)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean() + l2 * np.sum((th - theta0) ** 2))

    res = minimize(loss, theta0, method="L-BFGS-B", options={"maxiter": 1000})
    agree = float(((policy.p_switch(X, res.x) > 0.5) == (y > 0.5)).mean())
    return res.x, res.fun, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["quantum", "classical"], default="quantum")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--no-reupload", action="store_true", help="ablation: load inputs in layer 1 only")
    ap.add_argument("--features", choices=["v1", "v2"], default="v1")
    ap.add_argument("--max-green", action="store_true")
    ap.add_argument("--warm-start", action="store_true")
    ap.add_argument("--stochastic-train", action="store_true",
                    help="sample switch decisions during SPSA episodes (validation stays deterministic)")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--episode-s", type=int, default=600)
    ap.add_argument("--c", type=float, default=0.15, help="SPSA perturbation size")
    ap.add_argument("--first-step", type=float, default=0.1, help="size of the first update per parameter")
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    tag = args.tag or (args.kind + ("_noreupload" if args.no_reupload else ""))
    reupload = not args.no_reupload

    rng = np.random.default_rng(args.seed)
    policy = make_policy(args.kind, args.layers, reupload)
    theta = policy.init_params(rng)
    A, alpha, gamma = 10, 0.602, 0.101
    a = None
    val_seeds = [3900 + i for i in range(len(DENSITIES))]
    OUT.mkdir(parents=True, exist_ok=True)

    def job(th, d, s, stochastic=args.stochastic_train):
        return (args.kind, args.layers, reupload, args.features, args.max_green, stochastic, th, d, s,
                args.episode_s)

    def validate(ex, th):
        jobs = [job(th, d, s, stochastic=False) for d, s in zip(DENSITIES, val_seeds)]
        return float(np.mean(list(ex.map(run_episode, jobs))))

    log, tic = [], time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        if args.warm_start:
            im_jobs = [(args.features, args.max_green, d, 3500 + i, args.episode_s)
                       for i in range(2) for d in DENSITIES]
            X = np.concatenate(list(ex.map(collect_states, im_jobs)))
            X = X[np.random.default_rng(0).choice(len(X), min(len(X), 4000), replace=False)]
            theta, fit, agree = imitate_max_pressure(policy, theta, X)
            print(f"[{tag}] warm start: imitated max-pressure on {len(X)} states, "
                  f"cross-entropy {fit:.3f}, agreement {100 * agree:.1f} %", flush=True)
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
            log.append(row)

    np.save(OUT / f"theta_{tag}.npy", best_theta)
    pd.DataFrame(log).to_csv(OUT / f"train_{tag}.csv", index=False)
    print(f"[{tag}] best validation J = {best_val:.4f} -> {OUT / f'theta_{tag}.npy'}")


if __name__ == "__main__":
    main()
