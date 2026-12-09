"""Tests for idea A: the re-uploading circuit, its classical twin and the phase controller."""
import numpy as np
import pandas as pd
import pytest

from novelty_imp.qits_nv.config import load_config
from novelty_imp.qits_nv.max_pressure import MaxPressureController
from novelty_imp.qits_nv.phase_controller import PhasePolicyController
from novelty_imp.qits_nv.reupload import ClassicalTwin, ReuploadCircuit
from qits.traffic.demand import generate_demand
from qits.traffic.grid import Grid
from qits.traffic.simulator import TrafficSimulator


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _inputs(rng, B=8):
    return rng.uniform(-1, 1, size=(B, 4))


def test_circuit_matches_qiskit():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(0)
    circ = ReuploadCircuit(4, 3)
    theta = rng.normal(0, 1, circ.n_params)
    x = _inputs(rng, 3)
    ours = circ.p_switch(x, theta)
    p = theta.reshape(3, 3, 4)
    for i in range(len(x)):
        qc = QuantumCircuit(4)
        for l in range(3):
            for q in range(4):
                qc.ry(p[l, 0, q] * x[i, q] + p[l, 1, q], q)
                qc.rz(p[l, 2, q], q)
            for q in range(4):
                qc.cx(q, (q + 1) % 4)
        ref = Statevector(qc).probabilities([0])[1]
        assert ours[i] == pytest.approx(ref, abs=1e-10)


def test_noisy_without_noise_equals_exact():
    rng = np.random.default_rng(1)
    exact = ReuploadCircuit(4, 3)
    silent = ReuploadCircuit(4, 3, "noisy", noise={"p1": 0.0, "p2": 0.0, "t1_s": 1e9, "t2_s": 1e9})
    theta, x = rng.normal(0, 1, exact.n_params), _inputs(rng)
    np.testing.assert_allclose(silent._p1_noisy(x, theta), exact._p1_exact(x, theta), atol=1e-10)


def test_hardware_noise_is_small_but_present():
    rng = np.random.default_rng(2)
    exact, noisy = ReuploadCircuit(4, 3), ReuploadCircuit(4, 3, "noisy")
    theta, x = rng.normal(0, 1, exact.n_params), _inputs(rng)
    diff = np.abs(noisy._p1_noisy(x, theta) - exact._p1_exact(x, theta))
    assert 0 < diff.max() < 0.05


def test_shots_are_unbiased():
    rng = np.random.default_rng(3)
    exact, shots = ReuploadCircuit(4, 3), ReuploadCircuit(4, 3, "shots", shots=1024, seed=0)
    theta, x = rng.normal(0, 1, exact.n_params), np.repeat(_inputs(rng, 1), 2000, axis=0)
    assert shots.p_switch(x, theta).mean() == pytest.approx(exact.p_switch(x[:1], theta)[0], abs=0.003)


def test_no_reupload_ignores_later_input_scales():
    rng = np.random.default_rng(4)
    circ = ReuploadCircuit(4, 3, reupload=False)
    theta, x = rng.normal(0, 1, circ.n_params), _inputs(rng)
    changed = theta.reshape(3, 3, 4).copy()
    changed[1:, 0] += 5.0                                   # input scales of layers 2 and 3
    np.testing.assert_allclose(circ.p_switch(x, changed.reshape(-1)), circ.p_switch(x, theta))


def test_classical_twin_has_matching_size():
    twin, circ = ClassicalTwin(), ReuploadCircuit(4, 3)
    assert abs(twin.n_params - circ.n_params) <= 1
    p = twin.p_switch(_inputs(np.random.default_rng(5)), twin.init_params(np.random.default_rng(6)))
    assert ((p > 0) & (p < 1)).all()


class _NeverSwitch:
    is_quantum = False

    def p_switch(self, x, theta):
        return np.zeros(len(np.atleast_2d(x)))


def _ns_demand(grid, n=400, seed=0):
    rng = np.random.default_rng(seed)
    col = rng.integers(0, grid.cols, n)
    return pd.DataFrame({"veh_id": np.arange(n), "t_depart": np.sort(rng.integers(0, 300, n)),
                         "origin": col, "dest": (grid.rows - 1) * grid.cols + col})


def test_v2_features_are_bounded_and_shaped(cfg):
    from novelty_imp.qits_nv.phase_controller import PhaseFeatures
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    feats = PhaseFeatures("v2")
    ctl = PhasePolicyController(_NeverSwitch(), np.zeros(1), 5, 5, features=feats)
    sim = TrafficSimulator(cfg, generate_demand(g, 5.0, 300, 3, 2), ctl, seed=3)
    for _ in range(300):
        sim.step()
    x = feats(sim)
    assert x.shape == (g.n_nodes, 4)
    assert (np.abs(x) <= 1.0 + 1e-9).all()
    assert x[:, 3].max() > -1.0          # some red approach has filled up while nobody switched


def test_max_green_forces_switch_in_phase_policy(cfg):
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    ctl = PhasePolicyController(_NeverSwitch(), np.zeros(1), 5, 5, max_green=30)
    sim = TrafficSimulator(cfg, _ns_demand(g), ctl, seed=1)
    for _ in range(40):
        sim.step()
    assert ctl.n_forced == g.n_nodes and ctl.n_switch == g.n_nodes


def test_max_green_forces_switch_in_max_pressure(cfg):
    """Only NS traffic: plain max-pressure never leaves NS green; with max_green it must."""
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    plain, capped = MaxPressureController(5, "oracle", 5), MaxPressureController(5, "oracle", 5, 30)
    for ctl in (plain, capped):
        sim = TrafficSimulator(cfg, _ns_demand(g), ctl, seed=1)
        for _ in range(40):
            sim.step()
    assert capped.n_switch > plain.n_switch
    assert capped.name == "max_pressure_oracle_mg"


@pytest.mark.parametrize("kind", ["quantum", "classical"])
def test_warm_start_learns_max_pressure_rule(kind):
    from novelty_imp.experiments.train_phase_policy import imitate_max_pressure, make_policy
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, size=(400, 4))
    policy = make_policy(kind)
    _, _, agree = imitate_max_pressure(policy, policy.init_params(rng), X)
    assert agree > 0.9


class _Coin:
    is_quantum = False

    def p_switch(self, x, theta):
        return np.full(len(np.atleast_2d(x)), 0.5)


def test_stochastic_training_decisions_are_repeatable(cfg):
    """Same rng seed -> identical run (common random numbers for SPSA); p = 0.5 really samples."""
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_demand(g, 3.9, 200, 5, 2)
    runs = []
    for seed in (1, 1, 2):
        ctl = PhasePolicyController(_Coin(), np.zeros(1), 5, 5, stochastic=True, rng_seed=seed)
        TrafficSimulator(cfg, demand, ctl, seed=5).run(200)
        runs.append(ctl.n_switch)
    assert runs[0] == runs[1]
    assert 0 < runs[0] < ctl.n_decisions


class _PressureRule:
    """Switch when the red phase has more pressure: max-pressure written as a phase policy."""
    is_quantum = False

    def p_switch(self, x, theta):
        return (x[:, 0] > 0).astype(float)


def test_pressure_rule_reproduces_max_pressure(cfg):
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    demand = generate_demand(g, 3.9, 400, 11, 2)
    results = []
    for ctl in (MaxPressureController(5, "device", 5),
                PhasePolicyController(_PressureRule(), np.zeros(1), 5, 5)):
        results.append(TrafficSimulator(cfg, demand, ctl, seed=11).run(400)["summary"])
    assert results[0]["avg_delay_s"] == pytest.approx(results[1]["avg_delay_s"])
    assert results[0]["completed"] == results[1]["completed"]


def test_fixed_shots_unchanged():
    """The fixed-shot path draws exactly what it did before adaptive shots existed."""
    p = np.random.default_rng(3).uniform(0, 1, 50)
    circ = ReuploadCircuit(4, 3, "shots", shots=1024, seed=7)
    ref = np.random.default_rng(7).binomial(1024, p) / 1024
    np.testing.assert_array_equal(circ._measure(p), ref)
    assert circ.shot_stats()["shots_per_decision"] == 1024


def test_adaptive_shots_stop_early_on_clear_decisions():
    circ = ReuploadCircuit(4, 3, "shots", shots=1024, seed=0, adaptive=True)
    assert list(circ.looks) == [32, 64, 128, 256, 512, 1024]
    circ._measure(np.full(2000, 0.97))
    assert circ.shot_stats()["shots_per_decision"] == 32          # always clear after the first batch
    circ = ReuploadCircuit(4, 3, "shots", shots=1024, seed=0, adaptive=True)
    circ._measure(np.full(2000, 0.5))
    s = circ.shot_stats()
    assert s["shots_per_decision"] > 900 and s["early_stop_rate"] < 0.05


def test_adaptive_shots_error_bound():
    """Early stops land on the wrong side of 0.5 with probability <= alpha (Hoeffding + union bound)."""
    for p0 in (0.45, 0.55, 0.6):
        circ = ReuploadCircuit(4, 3, "shots", shots=1024, seed=1, adaptive=True, alpha=0.05)
        p = np.full(20000, p0)
        p_hat = circ._measure(p)
        early_wrong = ((p_hat > 0.5) != (p > 0.5)) & (np.abs(p_hat - 0.5) > np.sqrt(circ.log_term / 2048))
        assert early_wrong.mean() <= 0.05
