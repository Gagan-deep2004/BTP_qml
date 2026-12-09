"""Summarise novelty_imp/results/eval/summary.csv into tables for the paper.

    python -m novelty_imp.experiments.report_eval
Output (novelty_imp/results/eval/):
  table_delay.md       all-vehicle delay, mean ± 95 % CI, per scenario x controller x density
  table_completion.md  share of vehicles that finished their trip
  gridlock.md          runs where more than 10 % of vehicles were still in the network at the end
  significance.md      paired t-tests of every controller against device max-pressure
"""
import numpy as np
import pandas as pd
from scipy import stats

from novelty_imp.qits_nv.config import NV_ROOT

OUT = NV_ROOT / "results" / "eval"
DENSITIES = ["low", "medium", "high"]
SCENARIOS = ["uniform", "peak", "directional", "rush"]
ORDER = ["fixed_time", "rule_based", "dqn_split", "dqn", "max_pressure", "max_pressure_oracle", "qits",
         "twin_signals", "pq_its_signals", "pq_its_exact_signals", "pq_its_noreupload_signals",
         "twin_qits_routing", "pq_its"]
GRIDLOCK_UNFINISHED = 0.10


def ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def to_markdown(t):
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def cell_table(df, metric, fmt):
    rows = []
    for sc in SCENARIOS:
        for c in [c for c in ORDER if c in set(df.controller)]:
            row = {"scenario": sc, "controller": c}
            for d in DENSITIES:
                x = df[(df.scenario == sc) & (df.controller == c) & (df.density == d)][metric]
                row[d] = fmt(x) if len(x) else "–"
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(OUT / "summary.csv")
    df["unfinished_share"] = 1.0 - df["completion_rate"]
    n = df.groupby(["scenario", "controller", "density"]).size()
    print(f"{len(df)} runs; seeds per cell: {n.min()}–{n.max()}")

    delay = cell_table(df, "avg_delay_all_s", lambda x: f"{x.mean():.2f} ± {ci95(x):.2f}")
    done = cell_table(df, "completion_rate", lambda x: f"{100 * x.mean():.1f} %")
    lock = cell_table(df, "unfinished_share",
                      lambda x: f"{int((x > GRIDLOCK_UNFINISHED).sum())}/{len(x)}")

    sig = []
    ref = df[df.controller == "max_pressure"].set_index(["scenario", "density", "seed"]).avg_delay_all_s
    for c in [c for c in ORDER if c in set(df.controller) and c != "max_pressure"]:
        other = df[df.controller == c].set_index(["scenario", "density", "seed"]).avg_delay_all_s
        for sc in SCENARIOS:
            for d in DENSITIES:
                a, b = other.loc[(sc, d)], ref.loc[(sc, d)]
                common = a.index.intersection(b.index)
                if len(common) < 2:
                    continue
                t, p = stats.ttest_rel(a[common], b[common])
                sig.append({"controller": c, "scenario": sc, "density": d,
                            "delay": round(a[common].mean(), 2), "max_pressure": round(b[common].mean(), 2),
                            "diff_%": round(100 * (a[common].mean() / b[common].mean() - 1), 1),
                            "p": f"{p:.1e}"})

    for name, t in [("table_delay", delay), ("table_completion", done), ("gridlock", lock),
                    ("significance", pd.DataFrame(sig))]:
        (OUT / f"{name}.md").write_text(to_markdown(t), encoding="utf-8")
    pd.set_option("display.width", 250)
    print("\nAll-vehicle delay (s), mean ± 95 % CI\n", delay.to_string(index=False))
    print("\nCompletion rate\n", done.to_string(index=False))
    print(f"\nRuns with > {GRIDLOCK_UNFINISHED:.0%} of vehicles unfinished\n", lock.to_string(index=False))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
