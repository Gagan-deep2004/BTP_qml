"""Novelty controllers in SUMO (5 x 5). Run from the project root: python -m pytest novelty_imp/tests -q"""
import numpy as np
import pytest

import novelty_imp.sumo  # noqa: F401  (paths)
from build_network import build
from common import GridMap, net_file
from generate_demand import make_trips, trips_to_frame
from novelty_imp.experiments.train_phase_policy import PressureRule, _controller
from novelty_imp.qits_nv.max_pressure import MaxPressureController
from novelty_imp.sumo.controllers import with_novelty
from sumo_imp.config import load_config
from sumo_imp.simulator import SumoSimulator

PORT = iter(range(26000, 26100))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg, scfg = load_config(5)
    if not net_file(scfg).exists():
        build(scfg)
    gmap = GridMap(scfg)
    demand = trips_to_frame(gmap, make_trips(scfg, 2.0, 11, tmp_path_factory.mktemp("t") / "t.xml"))
    return with_novelty(cfg), scfg, gmap, demand


def _run(setup, ctl, duration=400):
    cfg, scfg, gmap, demand = setup
    return SumoSimulator(cfg, scfg, demand, ctl, 11, port=next(PORT), gmap=gmap, duration=duration).run()


def test_max_pressure_switches_phases_in_sumo(setup):
    ctl = MaxPressureController.from_config(setup[0], "device", max_green=True)
    res = _run(setup, ctl)
    assert ctl.n_switch > 25 and res["summary"]["completed"] > 300


def test_pressure_rule_policy_reproduces_max_pressure(setup):
    """PQ-ITS with the rule "switch when x0 > 0" must behave exactly like device max-pressure + max green."""
    cfg = setup[0]
    a = _run(setup, MaxPressureController.from_config(cfg, "device", max_green=True))["summary"]
    b = _run(setup, _controller(cfg, PressureRule(), np.zeros(1), "v2", True))["summary"]
    assert a["completed"] == b["completed"]
    assert a["avg_delay_s"] == pytest.approx(b["avg_delay_s"])


def test_shot_controller_names():
    from novelty_imp.sumo.controllers import _spec
    assert _spec("pq2_shots64_signals") == {"kind": "quantum", "shots": 64}
    assert _spec("pq2_adaptive_signals")["adaptive"] is True
    assert _spec("pq2_shots_signals") is None
