# Q-ITS: Quantum-Enhanced ITS for Urban Traffic — Reproduction and Extension

B.Tech Project (BTP), NSUT Delhi.

**Base paper:** H. Ahmad et al., "Quantum-Enhanced ITS Leveraging Consumer Devices for Real-Time Urban
Traffic Optimization in Smart Cities", *IEEE Transactions on Consumer Electronics*, vol. 72, no. 1,
pp. 2540–2548, Feb. 2026. The paper has no public code, so everything here was written from scratch.

The project has three parts:

1. **Base implementation (`base_imp/`)**: a faithful reproduction of the paper in its own kind of
   simulator. Consumer-device traffic data, a 4-qubit variational quantum circuit (VQC) per intersection
   for routing and signal split, BB84 QKD with one-time-pad messages, trust-weighted quantum consensus,
   and the paper's baselines (fixed-time, rule-based, DQN).
2. **Base paper on SUMO (`sumo_data/`, `sumo_imp/`)**: the same base controllers, unchanged, run in
   closed loop in the SUMO traffic simulator on a 25 × 25 city (625 intersections).
3. **Novelty: PQ-ITS (`novelty_imp/`)**: improves the **traffic-optimisation side only** (the security
   layer is kept as in the paper). The quantum circuit makes the decision that matters, keep or switch
   the green phase every 5 s, using four pressure- and spillback-aware inputs, a 36-parameter data
   re-uploading circuit, a 60 s max-green safety rule, a warm start that imitates max-pressure and
   episodic SPSA training on measured city delay. A same-size **classical twin** (37 parameters, trained
   identically) checks whether the gain comes from the circuit or from the control design.

## Folder structure

What each folder mainly contains:

```
BTP_qml/
├── README.md               this file
├── requirements.txt        Python packages (exact versions, incl. SUMO 1.27.1)
├── literature/             papers used in the literature survey (list in literature/README.md)
├── docs/                   reports and the implementation guide
│   ├── IMPLEMENTATION_GUIDE.md          design of the reproduction, paper gaps and how each was resolved
│   ├── Q-ITS_Base_Paper_Reproduction.pdf reproduction results vs the paper's claims
│   └── Q-ITS_BTP_Progress_Report.docx/.pdf  BTP progress report
│
├── base_imp/               BASE PAPER IMPLEMENTATION (frozen, git tag base-paper-v1)
│   ├── qits/               the library
│   │   ├── traffic/        grid, demand (Poisson arrivals), simulator, consumer devices (16 features)
│   │   ├── quantum/        amplitude encoding, VQC, noisy simulator, SPSA
│   │   ├── comms/          BB84 QKD, one-time pad, fidelity, trust, consensus
│   │   ├── agents/         Q-ITS agent and baselines (fixed-time, rule-based, DQN)
│   │   └── energy.py, metrics.py, config.py
│   ├── experiments/        scripts that generate data, train, run and plot
│   ├── configs/            base.yaml (all parameters, paper values marked)
│   ├── data/               demand/ (vehicle trips); devices/ is regenerated locally
│   ├── results/            all outputs; results/figures/ has the final tables and figures
│   └── tests/
│
├── sumo_data/              SUMO DATASET: builds the 25 × 25 network, calibrates density levels,
│                           generates trips and consumer-device data (see sumo_data/README.md)
│
├── sumo_imp/               BASE PAPER ON SUMO (see sumo_imp/README.md)
│   ├── simulator.py        SumoSimulator: same interface as the base simulator, driven through TraCI
│   ├── controllers.py      fixed-time, rule-based, DQN, DQN-split, Q-ITS and its ablations
│   │                       (also finds the novelty controllers in novelty_imp/sumo/)
│   ├── experiments/        calibrate_closed_loop, train_dqn, run_eval, report
│   ├── results/25x25/      trained DQNs, pre-trained Q-ITS θ, calibration, eval_closed_loop/summary.csv
│   │                       (one row per run, for every controller incl. PQ-ITS) and report.md
│   └── tests/
│
└── novelty_imp/            NOVELTY: PQ-ITS (imports base_imp, never edits it)
    ├── qits_nv/            the novelty library
    │   ├── reupload.py         4-qubit, 3-layer data re-uploading circuit (36 params) + classical twin (37 params)
    │   ├── phase_controller.py PQ-ITS controller: 4 inputs, keep/switch every 5 s, min/max green
    │   ├── max_pressure.py     max-pressure baseline (device-estimated queues, optional max green)
    │   └── scenarios.py, metrics.py, registry.py, data.py, config.py
    ├── sumo/               PQ-ITS ON SUMO (the final results; see novelty_imp/sumo/README.md)
    │   ├── controllers.py      max_pressure, max_pressure_mg, pq2_signals@<seed>, twin2_signals@<seed>, ...
    │   ├── train_phase_policy.py  warm start + episodic SPSA, every episode run in SUMO
    │   └── report.py, report_shots.py
    ├── experiments/        earlier study in the base simulator: scenarios, max-pressure tuning,
    │                       training (train_phase_policy.py), evaluation and reports
    ├── paper/              conference-paper figures and tables (see novelty_imp/paper/README.md)
    │   ├── make_figures.py, make_tables.py, check_reference.py
    │   ├── figures/            fig1–fig6 as .pdf and .png
    │   └── tables/             results tables as .md and .tex
    ├── results/
    │   ├── sumo/25x25/         trained models: theta_{quantum,classical}_v2_s<seed>_closed_loop.npy
    │   │                       and their training curves train_*.csv (seeds 3000–8000)
    │   ├── eval/               summary tables of the base-simulator study (v2_summary.md, ...)
    │   └── calibration/
    ├── configs/            novelty.yaml (added on top of base.yaml), calibration.yaml
    └── tests/              incl. a check that base_imp is unchanged
```

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

`requirements.txt` installs SUMO itself (`eclipse-sumo`) together with `traci` and `sumolib`, so no
separate SUMO install is needed. On a headless Linux server SUMO may need the X libraries
(e.g. `apt install libxrender1 libxext6 libsm6`). If PyTorch fails with
`torch._C has no attribute ...` inside a container, run `unset LD_LIBRARY_PATH` first.

## Running the base implementation

Run from inside `base_imp/`:

```bash
cd base_imp
python -m pytest -q                                   # tests
python -m experiments.generate_dataset                # vehicle demand   -> data/demand/
python -m experiments.generate_device_data            # 16 features      -> data/devices/
python -m experiments.run_baselines                   # fixed-time, rule-based, DQN
python -m experiments.run_qits                        # Q-ITS
python -m experiments.make_figures                    # tables + figures -> results/figures/
```

The base paper on SUMO (`sumo_imp/`) has its own step-by-step commands in `sumo_imp/README.md`.

## Running the novelty (PQ-ITS)

All commands run from the **project root**. The trained models are in the repository, so step 2 can
be run without training. A full 25 × 25 run needs a multi-core machine (we used a 256-core server);
use `--workers` to match your cores.

**1. One-time preparation: network and test trips** (not in git because they are large but regenerable).

```bash
cd sumo_data && python build_network.py && cd ..                     # 25 x 25 SUMO network
python -m sumo_imp.experiments.calibrate_closed_loop --skip-calibration   # test trips at 30/60/90 % of
                                                                          # the committed λ_max = 13.12 veh/s
```

**2. Evaluate the trained PQ-ITS, classical twin and max-pressure** (30 test seeds × 3 densities).
The committed `sumo_imp/results/25x25/eval_closed_loop/summary.csv` already holds these runs, so
`python -m novelty_imp.sumo.report` prints the final table straight away. To run them again yourself,
use `--rerun` (without it, runs already in `summary.csv` are skipped):

```bash
python -m sumo_imp.experiments.run_eval --demand closed_loop --workers 60 --base-port 10000 --rerun \
       --controllers max_pressure max_pressure_mg \
                     pq2_signals@6000 pq2_signals@7000 pq2_signals@8000 \
                     twin2_signals@6000 twin2_signals@7000 twin2_signals@8000
python -m novelty_imp.sumo.report                     # delay table for all controllers
```

- `pq2_signals@<seed>` is PQ-ITS: noisy circuit (base-paper noise model), 1024 shots per decision.
- `twin2_signals@<seed>` is the classical twin; `pq2_exact_signals@<seed>` is the noise-free circuit.
- A quick check: add `--seeds 42 --densities low`.

**3. Train a model yourself** (optional; about 75 min or more per model on the server). The reported
models used these settings and seeds 6000, 7000 and 8000:

```bash
python -m novelty_imp.sumo.train_phase_policy --kind quantum   --seed 6000 --iters 100 --c 0.3 --first-step 0.2 --base-port 12000
python -m novelty_imp.sumo.train_phase_policy --kind classical --seed 6000 --iters 100 --c 0.3 --first-step 0.2 --base-port 15000
```

Training needs the rule-based results in `summary.csv` (already committed). Runs that train at the
same time need `--base-port` values at least 1000 apart, below 32768. The new θ is written to
`novelty_imp/results/sumo/25x25/` and **overwrites** the committed model with the same seed.

**4. Paper figures and tables** (from the saved results; nothing is simulated):

```bash
python -m novelty_imp.paper.make_figures              # -> novelty_imp/paper/figures/
python -m novelty_imp.paper.make_tables               # -> novelty_imp/paper/tables/
```

**5. Tests:**

```bash
python -m pytest novelty_imp/tests -q                 # incl. the check that base_imp is unchanged
```

The earlier novelty study in the base paper's own simulator (`novelty_imp/experiments/`:
`generate_scenarios`, `train_phase_policy`, `run_eval`, `report_v2`) is described in each script's
docstring; its tables are in `novelty_imp/results/eval/`.

## Data

All data is synthetic, generated by the simulators. The paper does not release a dataset.

- **Base simulator** (`base_imp/data/`): a 5×5 grid of intersections with 100 m two-lane roads; Poisson
  vehicle arrivals at low / medium / high density (30 / 60 / 90 % of capacity), seeds 42–71.
  Device features (`data/devices/<density>/seed_<n>.npz`, 1800 s × 25 × 16): for each of the 4 incoming
  roads, density, speed, queue and predicted inflow, estimated from the 60 % of vehicles that carry a
  phone or in-car unit.
- **SUMO** (`sumo_data/`, `sumo_imp/`): a 25 × 25 grid (625 signalised intersections, 100 m links, two
  lanes), randomTrips demand, 1800 s runs, 60 % device penetration. The closed-loop evaluation uses
  30 / 60 / 90 % of λ_max = 13.12 veh/s (3.94 / 7.87 / 11.81 veh/s) and the same 30 test seeds (42–71)
  for every controller. The network, trips and device data are not in git; the commands above
  regenerate them.

## Key results

**Reproduction** (`base_imp/results/figures/`): Q-ITS reduces average delay by 9.8 % vs rule-based
control (paper: 42.1 %), but a standard DQN signal controller is better than Q-ITS. The quantum
communication layer works as described (mean entanglement fidelity 0.918, paper > 0.90). Several of the
paper's numbers could not be reproduced; see `docs/Q-ITS_Base_Paper_Reproduction.pdf`.

**SUMO 25 × 25, closed loop** (average delay per vehicle in s, 30 test seeds per density;
`novelty_imp/paper/tables/table1_main_results.md`):

| Controller | Low | Medium | High |
|---|---|---|---|
| Fixed-time | 134.7 | 140.6 | 157.8 |
| Base Q-ITS | 136.1 | 142.8 | 159.9 |
| Max-pressure + max green | 121.1 | 117.7 | 126.9 |
| Classical twin (mean of 3) | 103.4 | 108.4 | 121.7 |
| **PQ-ITS (mean of 3)** | **96.1** | **110.0** | **131.6** |
| DQN (17,986 params, gridlocks) | 70.4 | 79.9 | 98.4 |

- Base Q-ITS performs like fixed-time control in SUMO; neither its routing nor its split output reduces delay.
- PQ-ITS cuts delay by 29.4 / 23.0 / 17.7 % vs base Q-ITS with 8× fewer shots per decision (1024 vs 8192),
  never gridlocks, and loses less than 1.1 % to NISQ noise on average.
- The classical twin performs comparably (no significant difference across trained copies), so the gain
  comes from the control design, not from a quantum advantage. The DQN is still the strongest.

## Notes

- `base_imp/` is kept identical to the git tag `base-paper-v1`; `novelty_imp/tests` checks this.
- `base_imp/data/devices/` (~180 MB) is not stored in git; recreate it with
  `python -m experiments.generate_device_data` inside `base_imp/`.
- Not in git: the base paper PDF (copyright), SUMO network/trips/device data, per-run result files and
  logs, and the conference-paper draft.
