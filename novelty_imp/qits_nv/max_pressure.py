"""Max-pressure signal control (Varaiya, Transp. Res. C 2013) in the simulator's phase mode.

Every `interval` seconds each intersection gives green to the phase (NS or EW) with the larger
pressure. The pressure of an incoming approach l is its queue minus the queues it would feed:

    P(l) = x(l) - Σ_m r(l, m) x(m)

where x(.) is a stop-line queue, m runs over the outgoing links of the intersection (U-turns
excluded) and r(l, m) is the share of l's traffic turning into m. Phase pressure is the sum over
its two approaches. A phase change costs `lost_time_s` of all-red, exactly as for the DQN, so a
phase is held for at least `min_green` seconds before it may switch (without this, max-pressure
flips phase on small pressure changes and loses much of the green time to all-red).

observation = "device": x(.) from consumer-device estimates only (the information Q-ITS and the
    DQN get). Devices do not report turning intentions, so r(l, m) is uniform over valid exits.
observation = "oracle": exact queues and exact turning shares from the simulator. An upper
    reference, not a deployable controller.
"""
import numpy as np

from qits.agents.base import Controller
from qits.traffic.grid import E, N, S, W


class MaxPressureController(Controller):
    def __init__(self, interval=5, observation="device", min_green=5, max_green=None):
        """max_green (optional): force a switch after this many seconds of green (safety limit)."""
        if observation not in ("device", "oracle"):
            raise ValueError(f"unknown observation {observation!r}")
        self.interval, self.observation = interval, observation
        self.min_green, self.max_green = min_green, max_green
        self.name = "max_pressure" if observation == "device" else "max_pressure_oracle"
        if max_green is not None:
            self.name += "_mg"

    @classmethod
    def from_config(cls, cfg, observation="device", max_green=False):
        mp = cfg["max_pressure"]
        return cls(mp["decision_s"], observation, mp["min_green_s"],
                   mp["max_green_s"] if max_green else None)

    def reset(self, sim):
        sim.signals.use_phase_mode()
        g = sim.grid
        # exits[u, a, d]: approach a of node u can feed outgoing direction d (valid link, no U-turn)
        exits = np.repeat(g.valid_mask[:, None, :].astype(bool), 4, axis=1)
        for a in range(4):
            exits[:, a, a] = False
        self.exits = exits & (g.in_link >= 0)[:, :, None]
        self.n_switch = 0

    def approach_pressure(self, sim):
        """(n_nodes, 4) pressure of each incoming approach (0 where there is no approach)."""
        g = sim.grid
        out_link = np.where(g.out_link >= 0, g.out_link, 0)
        if self.observation == "device":
            dev = sim.devices
            x_in = dev.features[:, :, 2] * dev.storage                   # est. queue per approach
            x_out = np.where(g.out_link >= 0, dev.link_queue_est[out_link], 0.0)   # (n, 4 exits)
            n_exits = np.maximum(self.exits.sum(2), 1)
            downstream = (self.exits * x_out[:, None, :]).sum(2) / n_exits
            return np.where(g.in_link >= 0, x_in - downstream, 0.0)

        q_len = np.array([len(q) for q in sim.queue], dtype=float)
        x_out = np.where(g.out_link >= 0, q_len[out_link], 0.0)
        p = np.zeros((g.n_nodes, 4))
        for u in range(g.n_nodes):
            for a in range(4):
                lid = g.in_link[u, a]
                if lid < 0:
                    continue
                q = sim.queue[lid]
                if q:
                    turns = np.bincount([veh.next_dir for veh in q], minlength=4)
                    r = turns / turns.sum()
                else:
                    r = self.exits[u, a] / max(self.exits[u, a].sum(), 1)
                p[u, a] = len(q) - (r * x_out[u]).sum()
        return p

    def step(self, sim, t):
        if t == 0 or t % self.interval != 0:
            return
        p = self.approach_pressure(sim)
        phase_p = np.stack([p[:, N] + p[:, S], p[:, E] + p[:, W]], axis=1)
        sig = sim.signals
        choice = np.where(phase_p[:, 0] == phase_p[:, 1], sig.phase, phase_p.argmax(1))
        choice = np.where(sig.time_in_phase < self.min_green, sig.phase, choice)
        if self.max_green is not None:
            choice = np.where(sig.time_in_phase >= self.max_green, 1 - sig.phase, choice)
        self.n_switch += int(((choice != sig.phase) & (sig.allred == 0)).sum())
        sig.request_phase(choice)

    def summary(self):
        return {"phase_switches": self.n_switch}
