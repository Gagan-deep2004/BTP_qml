"""Tests for the Phase 2 code. Run from the project root:  python -m pytest novelty_imp/tests -q"""
import subprocess

import numpy as np
import pandas as pd
import pytest

from novelty_imp.qits_nv.config import NV_ROOT, load_config
from novelty_imp.qits_nv.max_pressure import MaxPressureController
from novelty_imp.qits_nv.scenarios import generate_scenario, peak_profile
from qits.traffic.demand import generate_demand
from qits.traffic.grid import Grid
from qits.traffic.simulator import TrafficSimulator

REPO = NV_ROOT.parent
# base files at tag base-paper-v1 (old path) -> where they live now (the folders were only moved)
BASE_PATHS = {"qits": "base_imp/qits", "configs": "base_imp/configs", "experiments": "base_imp/experiments",
              "tests": "base_imp/tests", "IMPLEMENTATION_GUIDE.md": "docs/IMPLEMENTATION_GUIDE.md"}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def grid(cfg):
    return Grid(cfg["network"]["rows"], cfg["network"]["cols"])


def test_base_code_is_frozen():
    """The base-paper implementation must stay identical to the tag base-paper-v1: every file
    at its new location has the same content, and no file was added or removed."""
    def git(*args, **kw):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True, **kw).stdout

    tagged = {}
    for line in git("ls-tree", "-r", "base-paper-v1", "--", *BASE_PATHS).splitlines():
        meta, path = line.split("\t")
        old = next(o for o in BASE_PATHS if path == o or path.startswith(o + "/"))
        tagged[BASE_PATHS[old] + path[len(old):]] = meta.split()[2]
    now = sorted(p.relative_to(REPO).as_posix() for new in BASE_PATHS.values() for p in
                 ([REPO / new] if (REPO / new).is_file() else (REPO / new).rglob("*"))
                 if p.is_file() and "__pycache__" not in p.parts)
    assert now == sorted(tagged), f"files added/removed in base: {set(now) ^ set(tagged)}"
    hashes = git("hash-object", "--stdin-paths", input="\n".join(now)).split()
    changed = [p for p, h in zip(now, hashes) if tagged[p] != h]
    assert not changed, f"base code changed since base-paper-v1: {changed}"


def test_novelty_config_adds_without_overriding(cfg):
    assert cfg["network"]["rows"] == 5 and "scenarios" in cfg and "max_pressure" in cfg


def test_peak_profile_keeps_mean_rate():
    f = peak_profile(1800, 0.7, 1.3)
    assert f.mean() == pytest.approx(1.0, abs=1e-3)
    assert f.min() == pytest.approx(0.7) and f.max() == pytest.approx(1.3)


def test_uniform_scenario_equals_base_dataset(cfg, grid):
    spec = cfg["scenarios"]["uniform"]
    a = generate_scenario(grid, 3.9, 600, 42, 2, spec, "uniform")
    b = generate_demand(grid, 3.9, 600, 42, 2)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("name", ["peak", "directional", "rush"])
def test_scenarios_keep_volume_and_min_hops(cfg, grid, name):
    lam, T = 3.9, 1800
    df = generate_scenario(grid, lam, T, 42, 2, cfg["scenarios"][name], name)
    assert len(df) == pytest.approx(lam * T, rel=0.05)
    hops = np.array([grid.manhattan(o, d) for o, d in zip(df.origin, df.dest)])
    assert hops.min() >= 2
    if cfg["scenarios"][name]["od"] == "directional":
        cols_o, cols_d = df.origin % grid.cols, df.dest % grid.cols
        share = ((cols_o < 2) & (cols_d >= grid.cols - 2)).mean()
        assert share > 0.6            # 60 % directed + uniform trips that happen to match


def test_peak_scenario_concentrates_departures(cfg, grid):
    spec = cfg["scenarios"]["peak"]
    df = generate_scenario(grid, 3.9, 1800, 42, 2, spec, "peak")
    mid = df.t_depart.between(600, 1199).sum() / 600
    edge = df.t_depart.lt(300).sum() / 300
    assert mid / edge == pytest.approx(spec["high"] / spec["low"], rel=0.1)


@pytest.mark.parametrize("observation", ["device", "oracle"])
def test_max_pressure_favours_loaded_direction(cfg, grid, observation):
    """Only north->south trips: max-pressure should give NS green most of the time."""
    rng = np.random.default_rng(0)
    n = 400
    col = rng.integers(0, grid.cols, n)
    demand = pd.DataFrame({"veh_id": np.arange(n), "t_depart": np.sort(rng.integers(0, 300, n)),
                           "origin": col, "dest": (grid.rows - 1) * grid.cols + col})
    ctl = MaxPressureController(5, observation)
    sim = TrafficSimulator(cfg, demand, ctl, seed=1)
    ns_time = 0
    for _ in range(300):
        sim.step()
        inner = sim.signals.phase[grid.cols:-grid.cols]          # rows 1-3 carry through traffic
        ns_time += (inner == 0).mean()
    assert ns_time / 300 > 0.9
    assert sim.results()["summary"]["completed"] > 0


def test_gridlock_safe_metric_counts_every_vehicle(cfg, grid):
    """Every spawned vehicle is counted once: finished trips + vehicles still in the network."""
    from qits.agents.base import FixedTimeController
    from novelty_imp.qits_nv.metrics import gridlock_safe_summary, unfinished_delays
    demand = generate_demand(grid, 5.0, 300, 7, 2)
    sim = TrafficSimulator(cfg, demand, FixedTimeController(), seed=7)
    res = sim.run(300)
    m = gridlock_safe_summary(sim, res)
    assert m["n_unfinished_counted"] + len(res["trips"]) == sim.n_spawned
    assert (unfinished_delays(sim) >= 0).all()
    assert m["avg_delay_all_s"] > 0


def test_max_pressure_min_green_blocks_early_switch(cfg, grid):
    """Signals start NS-green; with only east-west traffic max-pressure wants EW, but a
    60 s minimum green must hold NS until it has elapsed, and the switch must come after."""
    rng = np.random.default_rng(1)
    n = 300
    row = rng.integers(0, grid.rows, n)
    demand = pd.DataFrame({"veh_id": np.arange(n), "t_depart": np.sort(rng.integers(0, 200, n)),
                           "origin": row * grid.cols, "dest": row * grid.cols + grid.cols - 1})
    ctl = MaxPressureController(5, "oracle", min_green=60)
    sim = TrafficSimulator(cfg, demand, ctl, seed=1)
    for _ in range(60):
        sim.step()
    assert ctl.n_switch == 0
    for _ in range(15):
        sim.step()
    assert ctl.n_switch > 0


def test_max_pressure_rejects_unknown_observation():
    with pytest.raises(ValueError):
        MaxPressureController(5, "perfect")
