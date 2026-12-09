"""Tables for the conference paper, built from the saved SUMO 25x25 closed-loop results and the configs.

    python -m novelty_imp.paper.make_tables            (from the project root)

Output: novelty_imp/paper/tables/<name>.md (readable) and <name>.tex (booktabs, for the IEEE LaTeX template)

Tables
    table1_main_results     average delay ± 95 % CI per controller and density, teleports per run
    table2_compactness      parameters, shots and modelled quantum time per decision
    table3_quantum_vs_twin  every trained copy: validation J and test delay, plus the cross-copy test
    table4_hyperparameters  every setting of PQ-ITS v2, the twin and the DQN baseline, read from the configs
    table5_setup            the SUMO test setup
    table6_noise            B2: every trained copy with the noisy circuit vs the exact noise-free circuit
"""
import re
from pathlib import Path

import novelty_imp.sumo  # noqa: F401  (paths)
import numpy as np
import pandas as pd
from scipy import stats

from novelty_imp.sumo.controllers import with_novelty  # noqa: E402
from sumo_imp.config import Demand, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "sumo_imp" / "results" / "25x25" / "eval_closed_loop"
TRAIN = ROOT / "novelty_imp" / "results" / "sumo" / "25x25"
OUT = Path(__file__).resolve().parent / "tables"
DENSITIES = ["low", "medium", "high"]
SEEDS = (6000, 7000, 8000)
METRIC = "avg_delay_all_s"


# ------------------------------------------------------------------ writers
def tex_escape(s):
    s = str(s)
    for a, b in (("10^-3", "@E3@"), ("λ_max", "@LMAX@"), ("p_switch", "@PSW@"), ("c_k Δ_k", "@CKDK@")):
        s = s.replace(a, b)                    # symbols that need math mode as a whole
    for a, b in (("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("_", r"\_"), ("±", r"$\pm$"), ("×", r"$\times$"),
                 ("Δ", r"$\Delta$"), ("µ", r"$\mu$"), ("γ", r"$\gamma$"), ("ε", r"$\varepsilon$"),
                 (" > ", " $>$ "),
                 ("≈", r"$\approx$"), ("μ", r"$\mu$"), ("θ", r"$\theta$"), ("λ", r"$\lambda$"), ("–", "--"),
                 ("−", "$-$"), ("‡", r"$^{\ddagger}$"), ("→", r"$\rightarrow$"), ("≥", r"$\geq$")):
        s = s.replace(a, b)
    for a, b in (("@E3@", r"$10^{-3}$"), ("@LMAX@", r"$\lambda_{\max}$"), ("@PSW@", r"$p_{\mathrm{switch}}$"),
                 ("@CKDK@", r"$c_k\Delta_k$")):
        s = s.replace(a, b)
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)


def write(name, df, caption, label, note=None, align=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    md = [f"**{caption}**", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    if note:
        md += ["", note]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    align = align or ("l" + "c" * (len(cols) - 1))
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{tex_escape(caption)}}}", rf"\label{{{label}}}",
           r"\footnotesize", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
           " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_escape(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    tex += [r"\bottomrule", r"\end{tabular}"]
    if note:
        tex += [rf"\\[2pt]\parbox{{\linewidth}}{{\scriptsize {tex_escape(note)}}}"]
    tex += [r"\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"  {name}.md / .tex")


# ------------------------------------------------------------------ data
def load():
    df = pd.read_csv(EVAL / "summary.csv")
    return df[df.seed.between(42, 71)]


def cell(df, c, d):
    return df[(df.controller == c) & (df.density == d)]


def ci(x):
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def spsa_settings(kind="quantum", seed=8000):
    text = (TRAIN / "logs" / f"train_{'q' if kind == 'quantum' else 'c'}_{seed}.log").read_text(
        encoding="utf-8", errors="ignore")
    m = re.search(r"SPSA: iters (\d+), episode (\d+) s, c ([0-9.]+), first step ([0-9.]+), validation every (\d+)",
                  text)
    return dict(zip(("iters", "episode_s", "c", "first_step", "val_every"), m.groups()))


def best_val(kind, seed):
    text = (TRAIN / "logs" / f"train_{'q' if kind == 'quantum' else 'c'}_{seed}.log").read_text(
        encoding="utf-8", errors="ignore")
    return float(re.search(r"best validation J = ([0-9.]+)", text).group(1))


# ------------------------------------------------------------------ tables
def table1(df):
    rows_spec = [("Fixed-time", ["fixed_time"]), ("Rule-based", ["rule_based"]), ("Base Q-ITS", ["qits"]),
                 ("Max-pressure", ["max_pressure"]), ("Max-pressure + max green", ["max_pressure_mg"]),
                 ("DQN", ["dqn"]),
                 ("Classical twin (mean of 3)", [f"twin2_signals@{s}" for s in SEEDS]),
                 ("**PQ-ITS v2 (mean of 3)**", [f"pq2_signals@{s}" for s in SEEDS])]
    rows = []
    for label, ctls in rows_spec:
        r = {"Controller": label}
        tele = []
        for d in DENSITIES:
            if len(ctls) == 1:
                m, h = ci(cell(df, ctls[0], d)[METRIC])
                r[d.capitalize()] = f"{m:.1f} ± {h:.1f}"
            else:
                copies = [cell(df, c, d)[METRIC].mean() for c in ctls]
                r[d.capitalize()] = f"{np.mean(copies):.1f} [{min(copies):.1f}–{max(copies):.1f}]"
            tele += [cell(df, c, d).teleports.mean() for c in ctls]
        r["Teleports / run"] = f"{np.mean(tele):.1f}"
        if label.startswith("**"):
            r = {k: (f"**{v}**" if k != "Controller" else v) for k, v in r.items()}
        rows.append(r)
    write("table1_main_results", pd.DataFrame(rows),
          "Average delay per vehicle (s) on the SUMO 25×25 city, 30 test seeds per density",
          "tab:main",
          note="Baselines: mean ± 95 % CI over the test seeds. Learned models: mean of the 3 trained copies "
               "[range across copies]. Teleports: vehicles SUMO removed from gridlock, mean per run over all "
               "densities.")


def table2(df):
    q = df[df.controller == "qits"]
    pq = df[df.controller.str.startswith("pq2_signals@6000") | df.controller.str.startswith("pq2_signals@7000")
            | df.controller.str.startswith("pq2_signals@8000")]
    medium = lambda ctls: np.mean([cell(df, c, "medium")[METRIC].mean() for c in ctls])
    rows = [
        {"Model": "Base Q-ITS", "Trainable parameters": 64, "Decision": "split + routing, every 10 s",
         "Shots / decision": 8192, "QPU time / decision (ms)": f"{1e3 * q.T_proc_s.mean():.1f}",
         "Delay, medium (s)": f"{medium(['qits']):.1f}"},
        {"Model": "**PQ-ITS v2**", "Trainable parameters": 36, "Decision": "keep/switch phase, every 5 s",
         "Shots / decision": 1024, "QPU time / decision (ms)": f"{pq.signal_qpu_ms_per_decision.mean():.1f}",
         "Delay, medium (s)": f"{medium([f'pq2_signals@{s}' for s in SEEDS]):.1f}"},
        {"Model": "Classical twin", "Trainable parameters": 37, "Decision": "keep/switch phase, every 5 s",
         "Shots / decision": "–", "QPU time / decision (ms)": "–",
         "Delay, medium (s)": f"{medium([f'twin2_signals@{s}' for s in SEEDS]):.1f}"},
        {"Model": "DQN", "Trainable parameters": "17,986", "Decision": "phase choice, every 5 s",
         "Shots / decision": "–", "QPU time / decision (ms)": "–",
         "Delay, medium (s)": f"{medium(['dqn']):.1f}"},
        {"Model": "Max-pressure + max green", "Trainable parameters": 0, "Decision": "phase choice, every 5 s",
         "Shots / decision": "–", "QPU time / decision (ms)": "–",
         "Delay, medium (s)": f"{medium(['max_pressure_mg']):.1f}"},
    ]
    write("table2_compactness", pd.DataFrame(rows), "Model size and quantum cost per decision", "tab:compact",
          note="QPU time = shots × 12 µs per shot (circuit, readout and reset), the latency model of the base "
               "paper (Eq. 6). Learned models: mean of 3 trained copies.", align="lcllcc")


def table3(df):
    rows = []
    for kind, prefix, label in (("quantum", "pq2_signals", "PQ-ITS v2"), ("classical", "twin2_signals", "Twin")):
        for s in SEEDS:
            r = {"Model": label, "Training seed": s, "Validation J": f"{best_val(kind, s):.4f}"}
            for d in DENSITIES:
                r[d.capitalize()] = f"{cell(df, f'{prefix}@{s}', d)[METRIC].mean():.1f}"
            rows.append(r)
    p = {}
    for d in DENSITIES:
        a = [cell(df, f"pq2_signals@{s}", d)[METRIC].mean() for s in SEEDS]
        b = [cell(df, f"twin2_signals@{s}", d)[METRIC].mean() for s in SEEDS]
        p[d.capitalize()] = f"p = {stats.ttest_ind(a, b, equal_var=False).pvalue:.2f}"
    rows.append({"Model": "Quantum vs twin", "Training seed": "3 vs 3", "Validation J": "–", **p})
    write("table3_quantum_vs_twin", pd.DataFrame(rows),
          "Every trained copy: best validation objective and test delay (s)", "tab:qvc",
          note="Validation J = delay / rule-based delay on validation seeds 3900–3902 (lower is better); it ranks "
               "the copies in the same order as the test delay. Last row: Welch t-test across the 3 copies of each "
               "model. Twin seed 6000 never improved on its warm start.")


def table4(cfg):
    pq, mp, nz, dq = cfg["pq_its"], cfg["max_pressure"], cfg["quantum"]["noise"], cfg["dqn"]
    sp = spsa_settings()
    rows = [
        ("Circuit", "qubits, layers, parameters", f"4, {pq['layers']}, {12 * pq['layers']}"),
        ("Circuit", "encoding", "angle encoding, inputs re-uploaded in every layer"),
        ("Circuit", "test-time backend", f"noisy density matrix, {pq['shots']} shots"),
        ("Noise (base paper)", "T1, T2", f"{nz['t1_s'] * 1e6:.0f} µs, {nz['t2_s'] * 1e6:.0f} µs"),
        ("Noise (base paper)", "1- / 2-qubit gate error", f"{nz['p1']:g}, {nz['p2']:g}"),
        ("Control", "decision interval, min green, max green",
         f"{mp['decision_s']} s, {mp['min_green_s']} s, {mp['max_green_s']} s"),
        ("Control", "switch rule", "p_switch > 0.5"),
        ("Warm start", "imitation data", "max-pressure on 6 episodes (seeds 3500–3501), 4000 states"),
        ("Warm start", "loss, optimiser", "cross-entropy + 10^-3 L2, L-BFGS-B"),
        ("SPSA", "iterations, episode length", f"{sp['iters']}, {sp['episode_s']} s"),
        ("SPSA", "c, first step s1", f"{sp['c']}, {sp['first_step']}"),
        ("SPSA", "gain exponents, A", "0.602, 0.101, 10"),
        ("SPSA", "episodes per iteration", "6 (θ ± c_k Δ_k on 3 densities, common random numbers)"),
        ("SPSA", "validation", f"every {sp['val_every']} iterations on seeds 3900–3902; best θ kept"),
        ("Seeds", "training / test", "6000, 7000, 8000 / 42–71"),
        ("Classical twin", "network", "4-6-1, tanh hidden, sigmoid output, 37 parameters"),
        ("DQN baseline", "layers, learning rate, γ",
         f"{'-'.join(map(str, dq['hidden']))}, {dq['lr']:g}, {dq['gamma']}"),
        ("DQN baseline", "episodes, ε schedule, batch",
         f"{dq['episodes']} × {dq['episode_s']} s, {dq['eps_start']} → {dq['eps_end']}, {dq['batch']}"),
    ]
    write("table4_hyperparameters", pd.DataFrame(rows, columns=["Part", "Setting", "Value"]),
          "Settings of PQ-ITS v2, the classical twin and the DQN baseline", "tab:hyper", align="lll")


def table5(cfg, scfg):
    lam = Demand(scfg, "closed_loop").lambdas()
    n = scfg["network"]
    rows = [
        ("Simulator", "SUMO 1.27.1, closed loop through TraCI, 1 s steps"),
        ("Network", f"{n['rows']} × {n['cols']} grid, {n['rows'] * n['cols']} signalised intersections, "
                    f"{n['link_length_m']} m links, {n['lanes']} lanes"),
        ("Demand", "randomTrips, Poisson-like arrivals, every trip crosses ≥ 2 intersections"),
        ("Density levels", f"30 / 60 / 90 % of λ_max = 13.12 veh/s: "
                           f"{lam['low']:.2f} / {lam['medium']:.2f} / {lam['high']:.2f} veh/s"),
        ("Run length", f"{scfg['simulation']['duration_s']} s"),
        ("Device data", f"{cfg['devices']['penetration'] * 100:.0f} % of vehicles report position and speed"),
        ("Signals", "two phases (N–S, E–W), 3 s amber after each green"),
        ("Metric", "average delay per vehicle = time loss + insertion delay, unfinished vehicles included"),
        ("Test", "30 seeds (42–71) per density, identical for every controller"),
    ]
    write("table5_setup", pd.DataFrame(rows, columns=["Item", "Setting"]), "SUMO evaluation setup", "tab:setup",
          align="ll")


def table6(df):
    if not (df.controller == "pq2_exact_signals@8000").any():
        print("  table6_noise skipped (no pq2_exact_signals runs; see novelty_imp/sumo/README.md, B2)")
        return
    rows, noisy, exact = [], {d: [] for d in DENSITIES}, {d: [] for d in DENSITIES}
    for s in SEEDS:
        r = {"Model": "PQ-ITS v2", "Training seed": s}
        for d in DENSITIES:
            a, b = cell(df, f"pq2_signals@{s}", d)[METRIC].mean(), cell(df, f"pq2_exact_signals@{s}", d)[METRIC].mean()
            noisy[d].append(a)
            exact[d].append(b)
            r[d.capitalize()] = f"{a:.1f} / {b:.1f} ({100 * (b / a - 1):+.1f} %)".replace("-", "−")
        rows.append(r)
    r = {"Model": "**Mean of 3**", "Training seed": "–"}
    p = {"Model": "Paired t-test across copies", "Training seed": "3 pairs"}
    for d in DENSITIES:
        a, b = np.mean(noisy[d]), np.mean(exact[d])
        r[d.capitalize()] = f"**{a:.1f} / {b:.1f} ({100 * (b / a - 1):+.1f} %)**".replace("-", "−")
        p[d.capitalize()] = f"p = {stats.ttest_rel(exact[d], noisy[d]).pvalue:.2f}"
    rows += [r, p]
    write("table6_noise", pd.DataFrame(rows),
          "Effect of NISQ noise: delay (s) with the noisy circuit (1024 shots) / the exact noise-free circuit",
          "tab:noise",
          note="Same trained parameters, same 30 test seeds per density. Noisy: density-matrix simulation with the "
               "base paper's noise model (T1 85 µs, T2 90 µs, gate errors 2.5e-4 / 1.3e-3) and 1024 shots per "
               "decision. Noise-free: exact p_switch, no shot noise. Change in brackets.")


def main():
    print(f"writing tables to {OUT}")
    df = load()
    cfg, scfg = load_config(None)
    cfg = with_novelty(cfg)
    table1(df)
    table2(df)
    table3(df)
    table4(cfg)
    table5(cfg, scfg)
    table6(df)


if __name__ == "__main__":
    main()
