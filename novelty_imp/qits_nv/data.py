"""Where scenario demand lives. "uniform" is the base-paper dataset, read from data/demand."""
import pandas as pd

from experiments.generate_dataset import load_demand as load_base_demand

from .config import NV_ROOT


def scenario_path(scenario, density, seed):
    return NV_ROOT / "data" / "demand" / scenario / density / f"seed_{seed}.csv"


def load_scenario_demand(scenario, density, seed):
    if scenario == "uniform":
        return load_base_demand(density, seed)
    path = scenario_path(scenario, density, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python -m novelty_imp.experiments.generate_scenarios")
    return pd.read_csv(path)
