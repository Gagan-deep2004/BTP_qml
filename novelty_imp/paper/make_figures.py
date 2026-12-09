"""Figures for the conference paper, built from the saved SUMO 25x25 closed-loop results.

    python -m novelty_imp.paper.make_figures            (from the project root)

Inputs (nothing is simulated here):
    sumo_imp/results/25x25/eval_closed_loop/summary.csv          one row per controller x density x test seed
    sumo_imp/results/25x25/eval_closed_loop/runs/<ctl>/*_delay.csv   per-minute delay of every test run
    novelty_imp/results/sumo/25x25/train_*_v2_s<seed>_closed_loop.csv  SPSA training logs (validation J)
    novelty_imp/results/sumo/25x25/logs/train_{q,c}_<seed>.log    initial (warm-start) validation J
Output: novelty_imp/paper/figures/<name>.pdf (vector, for LaTeX) and <name>.png (300 dpi)

Figures
    fig1_delay_comparison   average delay of every controller, one panel per density
    fig2_qits_diagnosis     base Q-ITS and its routing-only / signals-only variants vs fixed-time
    fig3_training_curves    validation objective during SPSA, quantum vs classical twin (3 seeds each)
    fig4_delay_over_time    delay of vehicles finishing in each minute, mean over the 30 test seeds
    fig5_circuit            one layer of the PQ-ITS v2 re-uploading circuit
    fig6_system_overview    PQ-ITS v2 control and training loop
Learned models (PQ-ITS v2, classical twin) are the round-2 models, training seeds 6000/7000/8000.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "sumo_imp" / "results" / "25x25" / "eval_closed_loop"
TRAIN = ROOT / "novelty_imp" / "results" / "sumo" / "25x25"
OUT = Path(__file__).resolve().parent / "figures"

DENSITIES = ["low", "medium", "high"]
LAMBDA = {"low": 3.94, "medium": 7.87, "high": 11.81}           # veh/s, 30/60/90 % of closed-loop λ_max
SEEDS = (6000, 7000, 8000)
METRIC = "avg_delay_all_s"

# colour: our two models carry the hues (validated pair: blue / orange); every baseline is grey
QUANTUM, TWIN = "#2a78d6", "#eb6834"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GREY_D, GREY_M, GREY_L = "#6f6e69", "#a3a29c", "#cfcec8"
GRID = "#e6e5e0"
COL1, COL2 = 3.5, 7.16                                            # IEEE column / page width (in)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK3, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def load_summary():
    df = pd.read_csv(EVAL / "summary.csv")
    return df[df.seed.between(42, 71)]


def cell(df, controller, density):
    return df[(df.controller == controller) & (df.density == density)].set_index("seed")[METRIC]


# --------------------------------------------------------------------------- fig 1
ROWS = [  # (label, controllers, colour, kind)
    ("Fixed-time", ["fixed_time"], GREY_L, "base"),
    ("Rule-based", ["rule_based"], GREY_L, "base"),
    ("Base Q-ITS [1]", ["qits"], GREY_D, "base"),
    ("Max-pressure", ["max_pressure"], GREY_M, "base"),
    ("Max-pressure + max green", ["max_pressure_mg"], GREY_M, "base"),
    ("Classical twin (37 params)", [f"twin2_signals@{s}" for s in SEEDS], TWIN, "learned"),
    ("PQ-ITS v2 (36 params, ours)", [f"pq2_signals@{s}" for s in SEEDS], QUANTUM, "learned"),
    ("DQN (17,986 params)", ["dqn"], GREY_D, "base"),
]
GRIDLOCK = {"max_pressure", "dqn"}                                 # >= 10 teleports per run


def fig1(df):
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.55), sharey=True)
    y = np.arange(len(ROWS))[::-1]
    for ax, d in zip(axes, DENSITIES):
        for yi, (label, ctls, colour, kind) in zip(y, ROWS):
            copies = [cell(df, c, d).mean() for c in ctls]
            m = float(np.mean(copies))
            ax.barh(yi, m, height=0.62, color=colour, edgecolor="white", linewidth=0.6, zorder=2)
            if kind == "learned":                                  # spread across the 3 trained copies
                ax.plot([min(copies), max(copies)], [yi, yi], color=INK, lw=0.8, zorder=3)
                ax.scatter(copies, [yi] * 3, s=7, color="white", edgecolor=INK, linewidth=0.6, zorder=4)
            else:                                                  # 95 % CI over 30 test seeds
                x = cell(df, ctls[0], d)
                h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
                ax.plot([m - h, m + h], [yi, yi], color=INK, lw=0.8, zorder=3)
            right = max(copies) if kind == "learned" else m
            tag = "‡" if ctls[0] in GRIDLOCK else ""
            ax.text(right + 3, yi, f"{m:.1f}{tag}", va="center", ha="left", fontsize=7,
                    color=INK, fontweight="bold" if colour == QUANTUM else "normal")
        ax.set_title(f"{d.capitalize()} density ({LAMBDA[d]} veh/s)", color=INK, pad=4)
        ax.set_xlim(0, 190)
        ax.set_xticks([0, 50, 100, 150])
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [r[0] for r in ROWS])
    for t, (_, _, colour, _) in zip(axes[0].get_yticklabels(), ROWS):
        t.set_color(INK if colour in (QUANTUM, TWIN) else INK2)
    axes[1].set_xlabel("Average delay per vehicle (s), lower is better")
    fig.text(0.995, -0.04, "Bars: mean over 30 test seeds. Whiskers: 95 % CI (baselines) or range of the 3 trained "
             "copies (dots). ‡ gridlock: 10–44 SUMO teleports per run.",
             ha="right", va="top", fontsize=6.5, color=INK2)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig1_delay_comparison")


# --------------------------------------------------------------------------- fig 2
def fig2(df):
    items = [("Fixed-time", "fixed_time", GREY_L, "o"), ("Rule-based", "rule_based", GREY_M, "s"),
             ("Q-ITS, routing only", "qits_routing_only", GREY_D, "^"),
             ("Q-ITS, signals only", "qits_signals_only", GREY_D, "v"),
             ("Q-ITS (full)", "qits", INK, "D")]
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    offs = np.linspace(-0.24, 0.24, len(items))
    for (label, c, colour, marker), off in zip(items, offs):
        xs, ms, hs = [], [], []
        for i, d in enumerate(DENSITIES):
            x = cell(df, c, d)
            xs.append(i + off)
            ms.append(x.mean())
            hs.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
        ax.errorbar(xs, ms, yerr=hs, fmt=marker, ms=4.2, color=colour, mec=INK if colour == GREY_L else colour,
                    mew=0.5, ecolor=INK2, elinewidth=0.6, capsize=0, label=label, zorder=3)
    ax.set_xticks(range(3), [f"{d.capitalize()}\n({LAMBDA[d]} veh/s)" for d in DENSITIES])
    ax.set_ylabel("Average delay (s)")
    ax.set_ylim(130, 166)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", frameon=False, ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
    save(fig, "fig2_qits_diagnosis")


# --------------------------------------------------------------------------- fig 3
def initial_val(kind, seed):
    log = TRAIN / "logs" / f"train_{'q' if kind == 'quantum' else 'c'}_{seed}.log"
    m = re.search(r"initial validation J = ([0-9.]+)", log.read_text(encoding="utf-8", errors="ignore"))
    return float(m.group(1))


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.95), sharey=True)
    styles = ["-", "--", ":"]
    for ax, kind, colour, title in ((axes[0], "quantum", QUANTUM, "PQ-ITS v2 (quantum)"),
                                    (axes[1], "classical", TWIN, "Classical twin")):
        for seed, ls in zip(SEEDS, styles):
            t = pd.read_csv(TRAIN / f"train_{kind}_v2_s{seed}_closed_loop.csv").dropna(subset=["val_J"])
            it = np.r_[0, t["iter"].to_numpy()]
            vj = np.r_[initial_val(kind, seed), t["val_J"].to_numpy()]
            ax.plot(it, vj, ls=ls, color=colour, lw=1.2, marker="o", ms=2.6, mfc="white", mew=0.7,
                    label=f"seed {seed}")
            k = int(np.argmin(vj))                                  # parameters kept (best validation)
            ax.scatter(it[k], vj[k], s=26, color=colour, edgecolor="white", linewidth=0.8, zorder=5)
        ax.set_title(title, color=INK, pad=3)
        ax.set_xlabel("SPSA iteration")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="center right", handlelength=2.2, borderaxespad=0.1, fontsize=6.5)
    axes[0].set_ylabel("Validation $J$ (delay / rule-based)")
    axes[0].set_ylim(0.5, 1.12)
    axes[0].annotate("warm start\n(iteration 0)", xy=(0, 0.66), xytext=(18, 0.95), fontsize=6.5, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=INK3, lw=0.6))
    fig.subplots_adjust(wspace=0.1)
    save(fig, "fig3_training_curves")


# --------------------------------------------------------------------------- fig 4
TIME_SERIES = [  # (label, controllers, colour, linestyle, width)
    ("Fixed-time", ["fixed_time"], GREY_L, "-", 1.4),
    ("Base Q-ITS", ["qits"], GREY_D, "-", 1.0),
    ("Max-pressure + max green", ["max_pressure_mg"], GREY_M, "--", 1.1),
    ("DQN", ["dqn"], GREY_D, ":", 1.3),
    ("Classical twin", [f"twin2_signals@{s}" for s in SEEDS], TWIN, "-", 1.5),
    ("PQ-ITS v2 (ours)", [f"pq2_signals@{s}" for s in SEEDS], QUANTUM, "-", 1.8),
]


def per_minute(ctl, density):
    frames = [pd.read_csv(f) for f in sorted((EVAL / "runs" / ctl).glob(f"{density}_seed*_delay.csv"))
              if 42 <= int(re.search(r"seed(\d+)", f.name).group(1)) <= 71]
    return pd.concat(frames).groupby("minute").delay.mean()


def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.1), sharey=True)
    for ax, d in zip(axes, DENSITIES):
        for label, ctls, colour, ls, lw in TIME_SERIES:
            s = pd.concat([per_minute(c, d) for c in ctls], axis=1).mean(axis=1)
            s = s[s.index < 30]                                    # the last minute is a partial bin
            ax.plot(s.index, s.values, color=colour, ls=ls, lw=lw, label=label)
        ax.set_title(f"{d.capitalize()} density", color=INK, pad=3)
        ax.set_xlabel("Simulation time (min)")
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 10, 20, 30])
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Delay of finished trips (s)")
    axes[0].set_ylim(0, None)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.1), handlelength=2.4,
               columnspacing=1.2)
    fig.subplots_adjust(wspace=0.08, bottom=0.27)
    save(fig, "fig4_delay_over_time")


# --------------------------------------------------------------------------- fig 5
def fig5():
    fig, ax = plt.subplots(figsize=(COL1, 1.75))
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(-0.75, 3.75)
    ax.axis("off")
    ys = [3, 2, 1, 0]                                              # qubit 0 at the top
    for q, yq in enumerate(ys):
        ax.text(-0.15, yq, rf"$|0\rangle_{q}$", ha="right", va="center", fontsize=8)
        ax.plot([0, 9.0], [yq, yq], color=INK, lw=0.7, zorder=1)
    box = dict(boxstyle="round,pad=0.18,rounding_size=0.08", lw=0.7)
    for q, yq in enumerate(ys):
        ax.text(1.55, yq, rf"$R_Y(w_{{\ell{q}}}x_{q}+a_{{\ell{q}}})$", ha="center", va="center", fontsize=6.6,
                bbox={**box, "fc": "#e3eef9", "ec": QUANTUM}, zorder=3)
        ax.text(3.85, yq, rf"$R_Z(b_{{\ell{q}}})$", ha="center", va="center", fontsize=6.6,
                bbox={**box, "fc": "white", "ec": INK2}, zorder=3)
    for k, (c, t) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):  # CNOT ring
        x = 5.2 + 0.55 * k
        ax.plot([x, x], [ys[c], ys[t]], color=INK, lw=0.7, zorder=2)
        ax.add_patch(Circle((x, ys[c]), 0.07, color=INK, zorder=3))
        ax.add_patch(Circle((x, ys[t]), 0.16, fc="white", ec=INK, lw=0.7, zorder=3))
        ax.plot([x - 0.16, x + 0.16], [ys[t]] * 2, color=INK, lw=0.7, zorder=4)
        ax.plot([x, x], [ys[t] - 0.16, ys[t] + 0.16], color=INK, lw=0.7, zorder=4)
    ax.add_patch(Rectangle((0.35, -0.42), 7.45, 3.84, fill=False, ls=(0, (3, 2)), ec=INK3, lw=0.7))
    ax.text(4.07, -0.62, r"layer $\ell$, repeated for $\ell = 1, 2, 3$ (inputs $x$ re-uploaded in every layer)",
            ha="center", va="center", fontsize=6.6, color=INK2)
    ax.add_patch(FancyBboxPatch((8.3, 2.72), 0.62, 0.56, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="white", ec=INK, lw=0.7, zorder=3))
    arc = np.linspace(0.15 * np.pi, 0.85 * np.pi, 30)
    ax.plot(8.61 + 0.2 * np.cos(arc), 2.85 + 0.2 * np.sin(arc), color=INK, lw=0.6, zorder=4)
    ax.plot([8.61, 8.76], [2.85, 3.13], color=INK, lw=0.6, zorder=4)
    ax.text(9.1, 3.0, r"$p_{\mathrm{switch}}=P(1)$", ha="left", va="center", fontsize=7)
    ax.text(9.1, 2.55, "switch if > 0.5", ha="left", va="center", fontsize=6.3, color=INK2)
    save(fig, "fig5_circuit")


# --------------------------------------------------------------------------- fig 6
def fig6():
    fig, ax = plt.subplots(figsize=(COL2, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.5)
    ax.axis("off")

    def block(x, y, w, h, title, body, fc="white", ec=INK2, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec,
                                    lw=0.8))
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.25)

    def arrow(x0, y0, x1, y1, style="-|>", ls="-", colour=INK2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=0.8,
                                     color=colour, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    top, h = 18.5, 14
    block(0.5, top, 17, h, "Consumer devices", "60 % of vehicles report\nposition and speed\n(partial, noisy view)")
    block(21, top, 18, h, "Decision features", "$x_0$ pressure advantage\n$x_1$ downstream blocking\n"
          "$x_2$ time in green\n$x_3$ red-road fill")
    block(42.5, top, 18, h, "Re-uploading VQC", "4 qubits, 3 layers\n36 parameters\nnoisy, 1024 shots",
          fc="#e3eef9", ec=QUANTUM, tc=QUANTUM)
    block(64, top, 16.5, h, "Decision rule", "switch if $p_{\\mathrm{switch}} > 0.5$\nand green $\\geq$ 5 s;\n"
          "force at 60 s")
    block(84, top, 15.5, h, "SUMO 25×25 city", "625 signals via\nTraCI, every 5 s")
    for x0, x1 in ((17.5, 21), (39, 42.5), (60.5, 64), (80.5, 84)):
        arrow(x0, top + h / 2, x1, top + h / 2)
    arrow(91.8, top + h + 0.3, 9, top + h + 0.3, rad=0.12, ls=(0, (3, 2)))   # traffic feeds back to the devices
    ax.text(50, 34.6, "closed loop: the signals change the traffic that the devices observe next", ha="center",
            va="center", fontsize=6.4, color=INK3, style="italic")

    block(27.5, 0.3, 20, 10, "1. Warm start", "imitate max-pressure\n(cross-entropy, ~4000 states)", ec=INK3)
    block(51, 0.3, 19, 10, "2. Episodic SPSA", "minimise city delay $J(\\theta)$\n(600 s SUMO episodes)", ec=INK3)
    arrow(47.5, 5.3, 51, 5.3)
    arrow(60.5, 10.3, 55, top, colour=QUANTUM)
    ax.text(60.5, 14.2, r"trained $\theta$, then frozen", fontsize=6.4, color=QUANTUM)
    ax.text(26, 5.3, "Training (offline)", fontsize=7, color=INK2, fontweight="bold", ha="right", va="center")
    ax.text(99.5, 0.6, "Q-ITS secure communication layer\n(BB84, OTP, trust, consensus) unchanged",
            fontsize=6.2, color=INK3, va="bottom", ha="right")
    save(fig, "fig6_system_overview")


def main():
    print(f"writing figures to {OUT}")
    df = load_summary()
    fig1(df)
    fig2(df)
    fig3()
    fig4()
    fig5()
    fig6()


if __name__ == "__main__":
    main()
