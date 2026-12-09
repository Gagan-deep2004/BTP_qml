"""Equal-effort tuning of the SPSA settings for the quantum policy and its classical twin.

Both models get the same grid of (perturbation c, first-step size) and the same number of
training iterations; each setting is trained with several random seeds. The setting with the
best mean validation score (seeds 3900+, never the test set) is chosen per model, and the run
with the best validation score among its seeds becomes theta_{kind}.npy for testing.

    python -m novelty_imp.experiments.sweep_training
Output: novelty_imp/results/phase/sweep.csv, theta_{kind}.npy (overwritten with the chosen run)
"""
import argparse
import shutil
import subprocess
import sys

import pandas as pd

from novelty_imp.qits_nv.config import NV_ROOT, ROOT

OUT = NV_ROOT / "results" / "phase"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["quantum", "classical"])
    ap.add_argument("--cs", type=float, nargs="+", default=[0.05, 0.15, 0.3])
    ap.add_argument("--first-steps", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[3000, 4000, 5000])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    rows = []
    for kind in args.kinds:
        for c in args.cs:
            for fs in args.first_steps:
                for s in args.train_seeds:
                    tag = f"sweep_{kind}_c{c}_fs{fs}_s{s}"
                    if not (OUT / f"train_{tag}.csv").exists():
                        subprocess.run([sys.executable, "-m", "novelty_imp.experiments.train_phase_policy",
                                        "--kind", kind, "--c", str(c), "--first-step", str(fs),
                                        "--seed", str(s), "--iters", str(args.iters),
                                        "--workers", str(args.workers), "--tag", tag],
                                       cwd=ROOT, check=True)
                    log = pd.read_csv(OUT / f"train_{tag}.csv")
                    rows.append({"kind": kind, "c": c, "first_step": fs, "train_seed": s, "tag": tag,
                                 "best_val_J": float(log.val_J.min())})
                    pd.DataFrame(rows).to_csv(OUT / "sweep.csv", index=False)

    df = pd.DataFrame(rows)
    by = df.groupby(["kind", "c", "first_step"]).best_val_J.agg(["mean", "std", "min"]).reset_index()
    print(by.round(4).to_string(index=False))
    for kind, sub in by.groupby("kind"):
        best = sub.loc[sub["mean"].idxmin()]
        runs = df[(df.kind == kind) & (df.c == best.c) & (df.first_step == best.first_step)]
        pick = runs.loc[runs.best_val_J.idxmin()]
        shutil.copy(OUT / f"theta_{pick.tag}.npy", OUT / f"theta_{kind}.npy")
        print(f"{kind}: chosen c={best.c}, first_step={best.first_step} "
              f"(mean val J {best['mean']:.4f} over {len(runs)} seeds) -> theta_{kind}.npy from {pick.tag}")


if __name__ == "__main__":
    main()
