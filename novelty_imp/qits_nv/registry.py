"""Every controller the evaluation harness can run, base and new, built from one config.

Base controllers are imported from the frozen base code and used unchanged:
fixed_time, rule_based, dqn (phase every 5 s), dqn_split (split per cycle) and qits (the
reproduced base method, starting from its pre-trained θ as in experiments/run_qits.py).

New controllers (idea A, trained by novelty_imp/experiments/train_phase_policy.py):
    pq_its_signals      quantum phase policy (noisy circuit, cfg.pq_its.shots), uniform routing
    pq_its              quantum phase policy + Q-ITS quantum routing (the full proposed method)
    twin_signals        classical twin (same inputs, 37 params), uniform routing
    twin_qits_routing   classical twin + Q-ITS quantum routing
    pq_its_noreupload_signals   ablation: inputs loaded in the first layer only
    pq_its_exact_signals        quantum phase policy without noise or shot sampling
"""
import numpy as np

from qits.agents.base import FixedTimeController
from qits.agents.rule_based import RuleBasedController

from .config import NV_ROOT
from .max_pressure import MaxPressureController

PHASE_DIR = NV_ROOT / "results" / "phase"


def _dqn(cfg, seed, mode):
    import torch
    from experiments.run_baselines import _dqn as base_dqn
    torch.set_num_threads(1)
    return base_dqn(cfg, mode)


def _qits(cfg, seed, control_signals=True):
    from experiments.run_qits import theta_path
    from qits.agents.qits_agent import QITSController
    backend = cfg["quantum"]["backend"]
    return QITSController(cfg, seed=seed, theta0=np.load(theta_path(backend)),
                          control_signals=control_signals)


def _phase(cfg, seed, kind, routing, name, backend=None, reupload=True, version="v1", train_seed=None,
           shots=None):
    from .phase_controller import PhaseFeatures, PhasePolicyController
    from .reupload import ClassicalTwin, ReuploadCircuit
    pq = cfg["pq_its"]
    if kind == "classical":
        policy, tag = ClassicalTwin(), "classical"
    else:
        policy = ReuploadCircuit(4, pq["layers"], backend or pq["backend"], shots or pq["shots"],
                                 cfg["quantum"]["noise"], seed=seed + 7_000_003, reupload=reupload)
        tag = "quantum" if reupload else "quantum_noreupload"
    if version == "v2":
        tag = f"{tag}_v2_s{train_seed}"
    theta = np.load(PHASE_DIR / f"theta_{tag}.npy")
    route = _qits(cfg, seed, control_signals=False) if routing else None
    mp = cfg["max_pressure"]
    return PhasePolicyController(policy, theta, mp["decision_s"], mp["min_green_s"], route, name,
                                 features=PhaseFeatures(version),
                                 max_green=mp["max_green_s"] if version == "v2" else None)


# v2 controllers take the training seed after "@", e.g. "pq2_signals@3000".
V2 = {
    "pq2_signals": dict(kind="quantum", routing=False),
    "pq2": dict(kind="quantum", routing=True),
    "twin2_signals": dict(kind="classical", routing=False),
    "twin2_qits_routing": dict(kind="classical", routing=True),
    "pq2_exact_signals": dict(kind="quantum", routing=False, backend="exact"),
    "pq2_shots256_signals": dict(kind="quantum", routing=False, shots=256),
    "pq2_shots8192_signals": dict(kind="quantum", routing=False, shots=8192),
}


CONTROLLERS = {
    "fixed_time": lambda cfg, seed: FixedTimeController(),
    "rule_based": lambda cfg, seed: RuleBasedController.from_config(cfg),
    "dqn": lambda cfg, seed: _dqn(cfg, seed, "phase"),
    "dqn_split": lambda cfg, seed: _dqn(cfg, seed, "split"),
    "max_pressure": lambda cfg, seed: MaxPressureController.from_config(cfg, "device"),
    "max_pressure_oracle": lambda cfg, seed: MaxPressureController.from_config(cfg, "oracle"),
    "max_pressure_mg": lambda cfg, seed: MaxPressureController.from_config(cfg, "device", max_green=True),
    "qits": _qits,
    "pq_its_signals": lambda cfg, seed: _phase(cfg, seed, "quantum", False, "pq_its_signals"),
    "pq_its": lambda cfg, seed: _phase(cfg, seed, "quantum", True, "pq_its"),
    "twin_signals": lambda cfg, seed: _phase(cfg, seed, "classical", False, "twin_signals"),
    "twin_qits_routing": lambda cfg, seed: _phase(cfg, seed, "classical", True, "twin_qits_routing"),
    "pq_its_noreupload_signals": lambda cfg, seed: _phase(cfg, seed, "quantum", False,
                                                          "pq_its_noreupload_signals", reupload=False),
    "pq_its_exact_signals": lambda cfg, seed: _phase(cfg, seed, "quantum", False,
                                                     "pq_its_exact_signals", backend="exact"),
}

# Cheap controllers run by default; anything with Q-ITS routing (~100 ms/decision) is opt-in.
DEFAULT = ["fixed_time", "rule_based", "dqn", "dqn_split", "max_pressure", "max_pressure_oracle"]


def is_known(name):
    base, _, train_seed = name.partition("@")
    return base in CONTROLLERS or (base in V2 and train_seed.isdigit())


def make_controller(name, cfg, seed):
    base, _, train_seed = name.partition("@")
    if base in V2:
        ctl = _phase(cfg, seed, name=name, version="v2", train_seed=int(train_seed), **V2[base])
    else:
        ctl = CONTROLLERS[name](cfg, seed)
    if hasattr(ctl, "seed"):
        ctl.seed = seed
    return ctl
