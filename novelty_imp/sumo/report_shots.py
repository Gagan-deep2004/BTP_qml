"""Adaptive shots vs fixed shots for PQ-ITS v2 on SUMO.

    python -m novelty_imp.sumo.report_shots [--train-seeds 8000] [--rows 5] [--demand dataset]
Compares, per trained model and density, on the test seeds that every shot setting has run:
    pq2_signals@<s>            fixed cfg.pq_its.shots (1024)
    pq2_shots<N>_signals@<s>   fixed N shots
    pq2_adaptive_signals@<s>   adaptive shots (stop once the side of 0.5 is clear)
Columns: all-vehicle delay (s), its change vs 1024 shots (paired t-test over seeds), shots per
decision, share of decisions that stopped early, share whose decision differs from infinitely many
shots (wrong side of 0.5), and modelled QPU time per decision (shots x shot time, Eq. 6).
Output: sumo_imp/results/<R>x<C>/eval[_closed_loop]/shots_report.md
"""
import argparse
import re

import novelty_imp.sumo  # noqa: F401  (paths)
import pandas as pd
from scipy import stats

from sumo_imp.config import DEMANDS, Demand, load_config, results_dir  # noqa: E402
from sumo_imp.experiments.report import md  # noqa: E402

DENSITIES = ["low", "medium", "high"]
METRIC = "avg_delay_all_s"


def setting(model):
    if model == "pq2_signals":
        return "fixed 1024", 1024
    if model == "pq2_adaptive_signals":
        return "adaptive", 0
    m = re.fullmatch(r"pq2_shots(\d+)_signals", model)
    return (f"fixed {m.group(1)}", int(m.group(1))) if m else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int)
    ap.add_argument("--demand", default="closed_loop", choices=DEMANDS)
    ap.add_argument("--train-seeds", nargs="+", help="default: every trained model with an adaptive run")
    args = ap.parse_args()
    _, scfg = load_config(args.rows)
    out = results_dir(scfg) / f"eval{Demand(scfg, args.demand).suffix}"
    df = pd.read_csv(out / "summary.csv")
    df[["model", "train_seed"]] = df.controller.str.split("@", expand=True)
    df["setting"], df["order"] = zip(*df.model.map(setting))
    df = df[df.setting.notna()]
    seeds = args.train_seeds or sorted(df[df.model == "pq2_adaptive_signals"].train_seed.unique())

    rows = []
    for ts in seeds:
        for d in DENSITIES:
            cell = df[(df.train_seed == str(ts)) & (df.density == d)]
            # only test seeds that every shot setting has run, so the settings are paired
            common = set.intersection(*(set(g.seed) for _, g in cell.groupby("setting")))
            cell = cell[cell.seed.isin(common)]
            ref = cell[cell.setting == "fixed 1024"].set_index("seed")[METRIC]
            for (name, order), g in cell.groupby(["setting", "order"]):
                x = g.set_index("seed")[METRIC]
                row = {"model": f"pq2@{ts}", "density": d, "shots": name, "seeds": len(x),
                       "delay (s)": round(x.mean(), 1)}
                if len(ref) and name != "fixed 1024":
                    diff = 100 * (x[ref.index].mean() / ref.mean() - 1)
                    p = stats.ttest_rel(x[ref.index], ref).pvalue if len(ref) > 1 else float("nan")
                    row["vs 1024 (%)"], row["p"] = round(diff, 2), f"{p:.2g}"
                else:
                    row["vs 1024 (%)"], row["p"] = "-", "-"
                for col, label, nd in (("shots_per_decision", "shots / decision", 1),
                                       ("early_stop_rate", "early stop", 3),
                                       ("wrong_decision_rate", "wrong side", 4),
                                       ("signal_qpu_ms_per_decision", "QPU ms / decision", 2)):
                    row[label] = round(g[col].mean(), nd) if col in g and g[col].notna().any() else "-"
                row["_order"] = -1 if order == 0 else -order
                rows.append(row)
    if not rows:
        raise SystemExit("no adaptive-shot runs in summary.csv yet")
    res = pd.DataFrame(rows).sort_values(["model", "density", "_order"], key=lambda s: s.map(
        {d: i for i, d in enumerate(DENSITIES)}) if s.name == "density" else s).drop(columns="_order")
    text = ("# Adaptive shots vs fixed shots (PQ-ITS v2)\n\nAll-vehicle delay, mean over the test seeds every "
            "setting has run; vs 1024: paired over those seeds. Wrong side: decision differs from the one "
            "infinitely many shots would give.\n\n" + md(res))
    (out / "shots_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
