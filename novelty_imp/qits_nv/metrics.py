"""Metrics that stay honest under gridlock.

The base metric `avg_delay_s` averages completed trips only. When a scenario congests,
the vehicles that are stuck never complete, so that average looks better than reality.
`avg_delay_all_s` also counts every vehicle still in the network at the end, with the delay
it has already accumulated (a lower bound on its final delay):

    delay so far = time since departure - free-flow time of the links it has fully traversed
"""
import numpy as np


def unfinished_delays(sim):
    """Delay accumulated so far by every spawned vehicle that has not arrived (seconds)."""
    t, ff = sim.t, sim.ff_steps
    out = []
    for buf in sim.entry.values():                 # waiting to enter the network
        out += [t - v.t_depart for v in buf]
    for mv in sim.moving:                          # travelling on a link (current link unfinished)
        out += [t - v.t_depart - ff * (v.hops - 1) for _, v in mv]
    for q in sim.queue:                            # at a stop line (current link traversed)
        out += [t - v.t_depart - ff * v.hops for v in q]
    return np.maximum(np.asarray(out, dtype=float), 0.0)


def gridlock_safe_summary(sim, res):
    completed = res["trips"].delay.to_numpy(dtype=float)
    stuck = unfinished_delays(sim)
    total = np.concatenate([completed, stuck])
    return {
        "avg_delay_all_s": float(total.mean()) if len(total) else float("nan"),
        "total_delay_veh_h": float(total.sum() / 3600.0),
        "n_unfinished_counted": int(len(stuck)),
    }
