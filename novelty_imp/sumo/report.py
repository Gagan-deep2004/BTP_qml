"""Novelty results on SUMO, next to the base-paper controllers (same table layout as
novelty_imp/experiments/report_v2.py).

    python -m novelty_imp.sumo.report [--rows 5] [--demand dataset]
Delay = all-vehicle delay (unfinished vehicles counted with their delay so far). Learned models: mean
over their training seeds of the test-seed average [min-max across training seeds]. In brackets:
teleports per run (SUMO resolves gridlock by teleporting stuck vehicles). Quantum vs classical twin:
paired t-test over test seeds, each seed's delay averaged over the trained copies.
Output: sumo_imp/results/<R>x<C>/eval[_closed_loop]/novelty_report.md
"""
import argparse

import novelty_imp.sumo  # noqa: F401  (paths)
import pandas as pd
from scipy import stats

from sumo_imp.config import DEMANDS, Demand, load_config, results_dir  # noqa: E402
from sumo_imp.experiments.report import md  # noqa: E402

DENSITIES = ["low", "medium", "high"]
BASELINES = {"fixed_time": "Fixed-time", "rule_based": "Rule-based", "qits": "Base Q-ITS",
             "max_pressure": "Max-pressure", "max_pressure_mg": "Max-pressure + max green", "dqn": "DQN (phase)"}
MODELS = {"pq2_signals": "PQ-ITS v2 (quantum)", "twin2_signals": "Classical twin v2",
          "pq2_exact_signals": "PQ-ITS v2 (no noise)"}
METRIC = "avg_delay_all_s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int)
    ap.add_argument("--demand", default="closed_loop", choices=DEMANDS)
    args = ap.parse_args()
    _, scfg = load_config(args.rows)
    dem = Demand(scfg, args.demand)
    out = results_dir(scfg) / f"eval{dem.suffix}"
    df = pd.read_csv(out / "summary.csv")
    df["model"] = df.controller.str.split("@").str[0]

    rows, sig = [], []
    for d in DENSITIES:
        cell = df[df.density == d]
        row = {"density": d}
        for c, label in BASELINES.items():
            x = cell[cell.controller == c]
            row[label] = f"{x[METRIC].mean():.1f} ({x.teleports.mean():.0f})" if len(x) else "-"
        per_seed = {}
        for m, label in MODELS.items():
            x = cell[cell.model == m]
            if not len(x):
                continue
            by_train = x.groupby("controller")[METRIC].mean()
            row[label] = (f"{by_train.mean():.1f} [{by_train.min():.1f}-{by_train.max():.1f}] "
                          f"({x.teleports.mean():.0f})")
            per_seed[m] = x.groupby("seed")[METRIC].mean()
        rows.append(row)
        if "pq2_signals" in per_seed and "twin2_signals" in per_seed:
            a, b = per_seed["pq2_signals"], per_seed["twin2_signals"]
            common = a.index.intersection(b.index)
            if len(common) > 1:
                _, p = stats.ttest_rel(a[common], b[common])
                sig.append({"density": d, "quantum": round(a[common].mean(), 1),
                            "classical": round(b[common].mean(), 1),
                            "diff %": round(100 * (a[common].mean() / b[common].mean() - 1), 1), "p": f"{p:.1e}"})

    text = (f"# Novelty on SUMO ({scfg['network']['rows']} x {scfg['network']['cols']}, demand {args.demand}, "
            f"lambda {dem.lambdas()} veh/s)\n\nAll-vehicle delay (s), mean over test seeds; (teleports per run). "
            "Learned models: mean over training seeds [min-max across training seeds].\n\n" + md(pd.DataFrame(rows)))
    if sig:
        text += "\nQuantum vs classical twin, paired over test seeds (diff % > 0: quantum slower):\n\n" + md(pd.DataFrame(sig))
    (out / "novelty_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
