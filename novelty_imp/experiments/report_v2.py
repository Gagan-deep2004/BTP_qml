"""Summarise the v2 phase policies (3 training seeds each) against the baselines.

    python -m novelty_imp.experiments.report_v2
Each learned model is reported as the mean over its training seeds of the 30-test-seed average,
with the spread (min–max) across training seeds, so no single lucky training run is shown.
Quantum vs classical twin: paired t-test over test seeds, each test seed's delay averaged
over the three trained copies of each model.
Output: novelty_imp/results/eval/v2_summary.md
"""
import numpy as np
import pandas as pd
from scipy import stats

from novelty_imp.experiments.report_eval import DENSITIES, SCENARIOS, to_markdown
from novelty_imp.qits_nv.config import NV_ROOT

OUT = NV_ROOT / "results" / "eval"
BASELINES = {"qits": "Base Q-ITS", "max_pressure": "Max-pressure", "max_pressure_mg": "Max-pressure + max green",
             "dqn": "DQN (phase)"}
MODELS = {"pq2_signals": "PQ-ITS v2 (quantum)", "twin2_signals": "Classical twin v2"}


def main():
    df = pd.read_csv(OUT / "summary.csv")
    df["stuck"] = (1 - df.completion_rate) > 0.10
    df["model"] = df.controller.str.split("@").str[0]
    rows, sig = [], []
    for sc in SCENARIOS:
        for d in DENSITIES:
            cell = df[(df.scenario == sc) & (df.density == d)]
            row = {"scenario": sc, "density": d}
            for c, label in BASELINES.items():
                x = cell[cell.controller == c]
                row[label] = f"{x.avg_delay_all_s.mean():.2f} ({int(x.stuck.sum())})" if len(x) else "–"
            per_seed = {}
            for m, label in MODELS.items():
                x = cell[cell.model == m]
                if not len(x):
                    row[label] = "–"
                    continue
                by_train = x.groupby("controller").avg_delay_all_s.mean()
                row[label] = (f"{by_train.mean():.2f} [{by_train.min():.2f}–{by_train.max():.2f}] "
                              f"({int(x.stuck.sum())}/{len(x)})")
                per_seed[m] = x.groupby("seed").avg_delay_all_s.mean()
            rows.append(row)
            if len(per_seed) == 2:
                a, b = per_seed["pq2_signals"], per_seed["twin2_signals"]
                common = a.index.intersection(b.index)
                t, p = stats.ttest_rel(a[common], b[common])
                sig.append({"scenario": sc, "density": d, "quantum": round(a[common].mean(), 2),
                            "classical": round(b[common].mean(), 2),
                            "diff_%": round(100 * (a[common].mean() / b[common].mean() - 1), 1),
                            "p": f"{p:.1e}"})
    table = pd.DataFrame(rows)
    sig = pd.DataFrame(sig)
    text = ("All-vehicle delay (s), 30 test seeds. Baselines: mean (runs gridlocked). Learned models: mean over "
            "3 training seeds [min–max across training seeds] (gridlocked runs / all runs).\n\n"
            + to_markdown(table) + "\nQuantum vs classical twin, paired over test seeds:\n\n" + to_markdown(sig))
    (OUT / "v2_summary.md").write_text(text, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(table.to_string(index=False))
    print("\nQuantum vs classical twin (paired over test seeds)")
    print(sig.to_string(index=False))


if __name__ == "__main__":
    main()
