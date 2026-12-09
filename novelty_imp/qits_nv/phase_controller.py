"""PQ-ITS: pressure-aware, phase-level signal control with a small policy per intersection.

Every `interval` seconds each intersection decides whether to keep or switch its green phase
(phase mode, `lost_time_s` all-red per switch, at least `min_green` seconds of green), exactly the
action space of the DQN and max-pressure baselines. The decision uses consumer-device data only.
An optional `max_green` forces a switch after that many seconds of green (the safety limit that
real signal controllers have); it is applied the same way to max-pressure (max_pressure_mg).

Inputs (one per qubit, each in [-1, 1]), written relative to the current green phase so the
policy is symmetric between NS and EW. Two input sets:

version "v1" (first design):
    x0  pressure advantage of the red phase:  tanh((P_red - P_green) / pressure_scale)
        (approach pressures as in device max-pressure: est. queue - mean downstream est. queue)
    x1  inflow advantage of the red phase:     tanh(inflow_scale * (I_red - I_green))
    x2  time already spent in the current green, saturating at `time_scale` s, mapped to [-1, 1]
    x3  congestion level: 2 tanh(total est. queue / storage) - 1
version "v2" (spillback-aware; v1 gridlocked at high demand):
    x0  pressure advantage of the red phase, as v1 but with pressure_scale 2 (see PRESSURE_SCALE)
    x1  downstream blocking: fullness of the green phase's straight-ahead exit links minus that of
        the red phase's (fullness = device-estimated vehicles on the link / storage). Positive
        means the current green is feeding fuller roads than the red phase would.
    x2  time in the current green (as v1)
    x3  starvation: 2 * (fullest red approach link) - 1. A red approach close to full is about
        to spill back into the upstream intersection.
Policy output p = P(switch); the phase switches when p > 0.5 (deterministic at test time).

Max-pressure is the special case "switch when x0 > 0". Routing is optional: `routing` can be a
Q-ITS controller run with control_signals=False (its quantum routing, unchanged), or None for the
uniform shortest-path routing used by the DQN and max-pressure baselines.
"""
import time

import numpy as np

from qits.agents.base import Controller
from qits.traffic.grid import E, N, S, W

from .max_pressure import MaxPressureController

PHASE_APPROACHES = ((N, S), (E, W))      # phase 0 = NS green, phase 1 = EW green


class PhaseFeatures:
    # Pressure scale (vehicles): v1 used 10. v2 uses 2, because 37 % of states have a pressure
    # difference of only a vehicle or two, and at tanh(adv / 10) the circuit could not form the
    # sharp max-pressure boundary at 0 (warm-start agreement 94-95 %, vs 96-97.5 % at scale 2;
    # the classical twin gains too). Same scale for both models.
    PRESSURE_SCALE = {"v1": 10.0, "v2": 2.0}

    def __init__(self, version="v2", pressure_scale=None, inflow_scale=2.0, time_scale=30.0):
        if version not in ("v1", "v2"):
            raise ValueError(f"unknown feature version {version!r}")
        self.version = version
        self.ps = pressure_scale or self.PRESSURE_SCALE[version]
        self.fs, self.ts = inflow_scale, time_scale
        self._mp = MaxPressureController(observation="device")

    def reset(self, sim):
        self._mp.reset(sim)
        g = sim.grid
        self._out = np.where(g.out_link >= 0, g.out_link, 0)
        self._has_out = g.out_link >= 0
        self._approach_of_link = (g.link_dir + 2) % 4

    @staticmethod
    def _by_phase(v):
        """(n, 4) per approach/direction -> (n, 2) per phase, summed over the phase's two sides."""
        return np.stack([v[:, N] + v[:, S], v[:, E] + v[:, W]], axis=1)

    @staticmethod
    def _max_by_phase(v):
        return np.stack([np.maximum(v[:, N], v[:, S]), np.maximum(v[:, E], v[:, W])], axis=1)

    def __call__(self, sim):
        sig, dev, g = sim.signals, sim.devices, sim.grid
        idx = np.arange(len(sig.phase))
        green, red = sig.phase, 1 - sig.phase
        P_ph = self._by_phase(self._mp.approach_pressure(sim))
        x0 = np.tanh((P_ph[idx, red] - P_ph[idx, green]) / self.ps)
        x2 = 2.0 * np.minimum(sig.time_in_phase, self.ts) / self.ts - 1.0
        if self.version == "v1":
            I_ph = self._by_phase(dev.features[:, :, 3])
            x1 = np.tanh(self.fs * (I_ph[idx, red] - I_ph[idx, green]))
            q_tot = (dev.features[:, :, 2] * dev.storage).sum(1)
            x3 = 2.0 * np.tanh(q_tot / dev.storage) - 1.0
            return np.stack([x0, x1, x2, x3], axis=1)

        # device-estimated fullness of every link, read at its downstream end
        link_fill = dev.features[g.link_to, self._approach_of_link, 0]
        # straight-ahead exits of a phase = the exits in the phase's own directions (N,S or E,W)
        exit_fill = np.where(self._has_out, link_fill[self._out], 0.0)
        exit_ph = self._max_by_phase(exit_fill)
        x1 = exit_ph[idx, green] - exit_ph[idx, red]
        in_ph = self._max_by_phase(dev.features[:, :, 0])
        x3 = 2.0 * in_ph[idx, red] - 1.0
        return np.stack([x0, x1, x2, x3], axis=1)


class PhasePolicyController(Controller):
    def __init__(self, policy, theta, interval=5, min_green=5, routing=None, name="pq_its",
                 features=None, shot_time_s=12e-6, max_green=None, stochastic=False, rng_seed=0):
        """stochastic=True (training only): switch with probability p instead of when p > 0.5,
        so the episode cost changes smoothly with θ and SPSA never sees a flat plateau."""
        self.policy, self.theta = policy, np.asarray(theta, dtype=float)
        self.interval, self.min_green, self.max_green = interval, min_green, max_green
        self.stochastic, self.rng_seed = stochastic, rng_seed
        self.routing, self.name = routing, name
        self.features = features or PhaseFeatures("v1")
        self.shot_time_s = shot_time_s
        self.record = None                       # set to a list to log (features, decision) pairs

    def reset(self, sim):
        if self.routing is not None:
            self.routing.reset(sim)                      # Q-ITS routing (signals left to us)
        sim.signals.use_phase_mode()
        self.features.reset(sim)
        self.rng = np.random.default_rng(self.rng_seed + 8_000_009)
        self.n_switch, self.n_decisions, self.n_forced, self.cpu_s = 0, 0, 0, 0.0

    def step(self, sim, t):
        if self.routing is not None:
            self.routing.step(sim, t)
        if t == 0 or t % self.interval != 0:
            return
        tic = time.perf_counter()
        sig = sim.signals
        x = self.features(sim)
        p = self.policy.p_switch(x, self.theta)
        if self.record is not None:
            self.record.append(x)
        free = (sig.time_in_phase >= self.min_green) & (sig.allred == 0)
        want = (self.rng.random(len(p)) < p) if self.stochastic else (p > 0.5)
        switch = want & free
        if self.max_green is not None:
            forced = free & ~switch & (sig.time_in_phase >= self.max_green)
            self.n_forced += int(forced.sum())
            switch |= forced
        self.n_switch += int(switch.sum())
        self.n_decisions += len(p)
        sig.request_phase(np.where(switch, 1 - sig.phase, sig.phase))
        self.cpu_s += time.perf_counter() - tic

    def summary(self):
        out = {"phase_switches": self.n_switch, "forced_switches": self.n_forced,
               "signal_cpu_s": self.cpu_s}
        if getattr(self.policy, "is_quantum", True):
            # QPU time of one decision: shots x shot time (same model as the base latency, Eq. 6),
            # with the shots actually used (fewer than policy.shots under adaptive shots)
            if self.policy.backend != "exact":
                stats = self.policy.shot_stats()
                out.update(stats)
                out["signal_qpu_ms_per_decision"] = 1e3 * stats["shots_per_decision"] * self.shot_time_s
            else:
                out["signal_qpu_ms_per_decision"] = float("nan")
        if self.routing is not None and hasattr(self.routing, "summary"):
            out.update({f"routing_{k}": v for k, v in self.routing.summary().items()})
        return out
