# Paper figures and tables

Everything for the conference paper (PQ-ITS v2 on SUMO). Figures and tables are drawn from the saved
SUMO 25 × 25 closed-loop results; nothing is simulated by them. From the project root:

```bash
python -m novelty_imp.paper.make_figures      # figures/*.pdf, *.png
python -m novelty_imp.paper.make_tables       # tables/*.md, *.tex (booktabs, ASCII-only LaTeX)
python -m novelty_imp.paper.check_reference   # B1: runs 9 rule-based SUMO runs on validation seeds (~10 min)
```

| File | Contents |
|---|---|
| `make_figures.py` | the 6 figures below |
| `make_tables.py` | main results, compactness, quantum vs twin per copy, settings, SUMO setup, noisy vs noise-free (B2) |
| `check_reference.py` | B1: rule-based reference delay on validation seeds vs test seeds → `tables/reference_check.md` |
| `paper_notes.md` | story, contributions, claims to use / avoid, related work, reproducibility statement, figure map (kept local) |
| `latex/` | the 6-page IEEE conference paper (`main.tex`, IEEEtran) and an Overleaf zip (kept local until submission) |

## Figures

Output goes to `figures/`: a vector `.pdf` for the LaTeX paper and a 300-dpi `.png` for slides and Word.
Sizes follow the IEEE two-column format (3.5 in column, 7.16 in page width), fonts are Times-like.

| File | Shows | Data |
|---|---|---|
| `fig1_delay_comparison` | Average delay of every controller, one panel per density (page width) | `sumo_imp/results/25x25/eval_closed_loop/summary.csv` |
| `fig2_qits_diagnosis` | Base Q-ITS and its routing-only / signals-only variants vs fixed-time and rule-based (column) | same |
| `fig3_training_curves` | Validation objective J during SPSA, quantum vs classical twin, 3 training seeds each (column) | `novelty_imp/results/sumo/25x25/train_*_closed_loop.csv`, warm-start J from `logs/train_*.log` |
| `fig4_delay_over_time` | Delay of trips finishing in each minute, mean over the 30 test seeds (page width) | `sumo_imp/results/25x25/eval_closed_loop/runs/<controller>/*_delay.csv` |
| `fig5_circuit` | One layer of the 4-qubit data re-uploading circuit (column) | drawn from the circuit definition in `novelty_imp/qits_nv/reupload.py` |
| `fig6_system_overview` | PQ-ITS v2 control loop and offline training (page width) | diagram |

Conventions: PQ-ITS v2 is blue, the classical twin orange, every baseline grey (colour pair checked for
colour-blind safety). Learned models are the round-2 models (training seeds 6000 / 7000 / 8000); bars
show their mean, and whiskers with dots show the 3 trained copies. Baseline whiskers are 95 % confidence
intervals over the 30 test seeds (42–71). ‡ marks controllers with gridlock (10–44 SUMO teleports per run).
