"""Novelty controllers on SUMO (used by sumo_imp's run_eval through sumo_imp.controllers).

    max_pressure, max_pressure_oracle, max_pressure_mg     device / exact-queue max-pressure (+ max green)
    pq2_signals@<seed>    PQ-ITS v2: quantum phase policy (noisy circuit, 1024 shots), uniform routing
    twin2_signals@<seed>  same-size classical twin
    pq2_exact_signals@<seed>   quantum policy without noise or shot sampling
    pq2_adaptive_signals@<seed>    adaptive shots (cfg.pq_its.adaptive; at most cfg.pq_its.shots)
    pq2_shots<N>_signals@<seed>    fixed N shots per decision (e.g. pq2_shots64_signals@8000)
<seed> is the training seed of novelty_imp/sumo/train_phase_policy.py; θ is read from
novelty_imp/results/sumo/<R>x<C>/theta_{quantum|classical}_v2_s<seed><suffix>.npy.
"""
import copy
import re

import numpy as np

from common import tag
from novelty_imp.qits_nv.config import NOVELTY_CONFIG, NV_CALIBRATION, NV_ROOT, _merge, _read
from novelty_imp.qits_nv.max_pressure import MaxPressureController

V2 = {
    "pq2_signals": dict(kind="quantum"),
    "twin2_signals": dict(kind="classical"),
    "pq2_exact_signals": dict(kind="quantum", backend="exact"),
    "pq2_adaptive_signals": dict(kind="quantum", adaptive=True),
}


def _spec(base):
    if base in V2:
        return V2[base]
    m = re.fullmatch(r"pq2_shots(\d+)_signals", base)
    return dict(kind="quantum", shots=int(m.group(1))) if m else None


def with_novelty(cfg):
    """The base config plus the novelty sections (max_pressure, pq_its), as in novelty_imp."""
    cfg = copy.deepcopy(cfg)
    extra = _merge(_read(NOVELTY_CONFIG), _read(NV_CALIBRATION))
    for k in ("max_pressure", "pq_its"):
        cfg[k] = extra[k]
    return cfg


def phase_dir(scfg):
    return NV_ROOT / "results" / "sumo" / tag(scfg)


def theta_path(scfg, kind, train_seed, suffix=""):
    return phase_dir(scfg) / f"theta_{kind}_v2_s{train_seed}{suffix}.npy"


def make_novelty_controller(name, cfg, scfg, seed, suffix=""):
    from novelty_imp.qits_nv.phase_controller import PhaseFeatures, PhasePolicyController
    from novelty_imp.qits_nv.reupload import ClassicalTwin, ReuploadCircuit
    cfg = with_novelty(cfg)
    if name == "max_pressure":
        return MaxPressureController.from_config(cfg, "device")
    if name == "max_pressure_oracle":
        return MaxPressureController.from_config(cfg, "oracle")
    if name == "max_pressure_mg":
        return MaxPressureController.from_config(cfg, "device", max_green=True)
    base, _, train_seed = name.partition("@")
    spec = _spec(base)
    if spec is None or not train_seed.isdigit():
        raise KeyError(f"unknown controller {name!r}")
    pq, mp = cfg["pq_its"], cfg["max_pressure"]
    if spec["kind"] == "classical":
        policy = ClassicalTwin()
    else:
        adaptive = pq["adaptive"] if spec.get("adaptive") else {}
        policy = ReuploadCircuit(4, pq["layers"], spec.get("backend", pq["backend"]),
                                 spec.get("shots", pq["shots"]), cfg["quantum"]["noise"], seed=seed + 7_000_003,
                                 adaptive=bool(adaptive), **adaptive)
    path = theta_path(scfg, spec["kind"], int(train_seed), suffix)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; train it: python -m novelty_imp.sumo.train_phase_policy")
    return PhasePolicyController(policy, np.load(path), mp["decision_s"], mp["min_green_s"], None, name,
                                 features=PhaseFeatures("v2"), max_green=mp["max_green_s"])
