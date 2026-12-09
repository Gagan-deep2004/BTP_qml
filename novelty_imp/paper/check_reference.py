"""B1: is the SPSA objective's scaling free of test-set information?

novelty_imp/sumo/train_phase_policy.py normalises each density's delay by the rule-based delay measured on
the TEST seeds (42-71): J = mean_d D(theta; d) / D_RB(d). This script measures the same rule-based delay on
the VALIDATION seeds used during training (3900-3902, never used for testing) with the test-run length
(1800 s), and compares the two sets of constants, including the relative weight each density gets in J.

    python -m novelty_imp.paper.check_reference [--workers 9] [--base-port 27000]
Output: novelty_imp/paper/tables/reference_check.{csv,md}
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import novelty_imp.sumo  # noqa: F401  (paths)
import pandas as pd

OUT = Path(__file__).resolve().parent / "tables"
DENSITIES = ["low", "medium", "high"]
VAL_SEEDS = [3900, 3901, 3902]


def run(job):
    density, seed, port = job
    from novelty_imp.sumo.train_phase_policy import _episode
    from sumo_imp.config import load_config
    from sumo_imp.controllers import make_controller
    cfg, scfg = load_config(None)
    ctl = make_controller("rule_based", cfg, scfg, seed)
    summary, _ = _episode(scfg["network"]["rows"], "closed_loop", density, seed,
                          scfg["simulation"]["duration_s"], ctl, port)
    return {"density": density, "seed": seed, "avg_delay_all_s": summary["avg_delay_all_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--base-port", type=int, default=27000)
    args = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    from novelty_imp.sumo.train_phase_policy import reference_delays
    from sumo_imp.config import Demand, load_config
    _, scfg = load_config(None)
    test_ref = reference_delays(scfg, Demand(scfg, "closed_loop"))

    jobs = [(d, s, args.base_port + i) for i, (d, s) in enumerate((d, s) for d in DENSITIES for s in VAL_SEEDS)]
    with ProcessPoolExecutor(args.workers) as ex:
        runs = pd.DataFrame(list(ex.map(run, jobs)))
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "reference_check.csv", index=False)

    val = runs.groupby("density").avg_delay_all_s.mean()
    rows = []
    tw = {d: 1 / test_ref[d] for d in DENSITIES}
    vw = {d: 1 / val[d] for d in DENSITIES}
    for d in DENSITIES:                        # weight of each density in J, normalised to sum to 1
        rows.append({"density": d, "test seeds 42-71 (s)": round(test_ref[d], 1),
                     "validation seeds 3900-3902 (s)": round(val[d], 1),
                     "difference (%)": round(100 * (val[d] / test_ref[d] - 1), 2),
                     "weight in J, test": round(tw[d] / sum(tw.values()), 4),
                     "weight in J, validation": round(vw[d] / sum(vw.values()), 4)})
    res = pd.DataFrame(rows)
    from sumo_imp.experiments.report import md
    text = ("# B1: rule-based reference delay, test seeds vs validation seeds\n\n"
            "Rule-based all-vehicle delay (1800 s runs). The SPSA objective divides each density's delay by this "
            "constant; the weights are the resulting share of each density in J.\n\n" + md(res))
    (OUT / "reference_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
