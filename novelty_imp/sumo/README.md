# Novelty on SUMO

Runs the novelty controllers closed-loop in SUMO with `sumo_imp` (same network, trips and evaluation as
the base-paper controllers), so all results end up in one table:

| Controller | What it is |
|---|---|
| `max_pressure`, `max_pressure_mg` | device max-pressure, phase every 5 s (+ 60 s max green) |
| `pq2_signals@<seed>` | PQ-ITS v2: 4-qubit re-uploading circuit (36 params), phase every 5 s, noisy backend, 1024 shots |
| `twin2_signals@<seed>` | same-size classical network (37 params), same inputs and training |
| `pq2_adaptive_signals@<seed>` | PQ-ITS v2 with adaptive shots: doubling batches 32 ... 1024, stop once the side of 0.5 is clear (wrong early stop <= 5 %) |
| `pq2_shots<N>_signals@<seed>` | PQ-ITS v2 with a fixed N shots per decision (cheap baseline for adaptive shots) |

PQ-ITS / twin are trained on SUMO by `train_phase_policy.py`, the same procedure as
`novelty_imp/experiments/train_phase_policy.py` (v2 features, max green, warm start by imitating
max-pressure, episodic SPSA, best-on-validation θ), 3 training seeds per model.

## Server (25 × 25, closed-loop density levels)

Needs the closed-loop calibration and the rule-based results (`sumo_imp/README.md`). From the project
root. Ports stay below 32768 (Linux uses higher ports for outgoing connections); jobs that run at the
same time get separate port ranges.

```bash
# 1. max-pressure baselines (no training)
nohup python -m sumo_imp.experiments.run_eval --demand closed_loop --controllers max_pressure max_pressure_mg \
      --workers 60 --base-port 10000 > eval_mp.log 2>&1 &

# 2. train 3 seeds x {quantum, classical}: 6 jobs x 6 workers
for s in 3000 4000 5000; do
  nohup python -m novelty_imp.sumo.train_phase_policy --kind quantum   --seed $s --base-port $((s * 5 + 3000)) > train_q_$s.log 2>&1 &
  nohup python -m novelty_imp.sumo.train_phase_policy --kind classical --seed $s --base-port $((s * 5 + 4000)) > train_c_$s.log 2>&1 &
done

# 3. when all 6 logs end with "best validation J = ...":
nohup python -m sumo_imp.experiments.run_eval --demand closed_loop --workers 100 --base-port 11000 \
      --controllers pq2_signals@3000 pq2_signals@4000 pq2_signals@5000 \
                    twin2_signals@3000 twin2_signals@4000 twin2_signals@5000 > eval_pq.log 2>&1 &

# 4. table
python -m novelty_imp.sumo.report
```

## Adaptive shots (no training: reuses the trained θ)

```bash
# adaptive vs fixed 64 shots on all 30 test seeds; pq2_signals@<seed> (fixed 1024) is already in summary.csv,
# rerun it once so its rows also carry the shot statistics (same seeds -> same delays)
nohup python -m sumo_imp.experiments.run_eval --demand closed_loop --workers 100 --base-port 13000       --controllers pq2_adaptive_signals@6000 pq2_adaptive_signals@7000 pq2_adaptive_signals@8000                     pq2_shots64_signals@6000 pq2_shots64_signals@7000 pq2_shots64_signals@8000 > eval_shots.log 2>&1 &
nohup python -m sumo_imp.experiments.run_eval --demand closed_loop --workers 30 --base-port 14000 --rerun       --controllers pq2_signals@6000 pq2_signals@7000 pq2_signals@8000 > eval_shots_ref.log 2>&1 &
python -m novelty_imp.sumo.report_shots
```

Defaults: 60 SPSA iterations of 600 s episodes (~10-12 h on 25 x 25; see the script docstring).
Training writes a checkpoint of the best θ at every validation (every 10 iterations), so an interrupted
run still leaves a usable model. Quick test: `--rows 5 --iters 3 --episode-s 300`.
Tests: `python -m pytest novelty_imp/tests/test_sumo_novelty.py -q`.
