"""Generate demand for the non-uniform scenarios (peak, directional, rush).

    python -m novelty_imp.experiments.generate_scenarios
Output: novelty_imp/data/demand/{scenario}/{density}/seed_{seed}.csv + novelty_imp/data/demand/manifest.csv
The uniform scenario is the base dataset (data/demand) and is not regenerated.
"""
import pandas as pd

from novelty_imp.qits_nv.config import NV_ROOT, load_config, scenario_lambdas
from novelty_imp.qits_nv.data import scenario_path
from novelty_imp.qits_nv.scenarios import generate_scenario
from qits.traffic.grid import Grid


def main():
    cfg = load_config()
    sim = cfg["simulation"]
    g = Grid(cfg["network"]["rows"], cfg["network"]["cols"])
    seeds = range(sim["base_seed"], sim["base_seed"] + sim["n_runs"])

    manifest = []
    for name, spec in cfg["scenarios"].items():
        if name == "uniform":
            continue
        for density, lam in scenario_lambdas(cfg, name).items():
            for seed in seeds:
                df = generate_scenario(g, lam, sim["duration_s"], seed, cfg["demand"]["min_hops"],
                                       spec, name)
                path = scenario_path(name, density, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)
                manifest.append({"scenario": name, "density": density, "lambda": lam, "seed": seed,
                                 "n_vehicles": len(df)})
            n = pd.DataFrame(manifest).query("scenario == @name and density == @density").n_vehicles
            print(f"{name:12s} {density:6s} λ={lam:.2f}: {len(seeds)} seeds, {n.mean():.0f} vehicles/run")

    out = NV_ROOT / "data" / "demand" / "manifest.csv"
    pd.DataFrame(manifest).to_csv(out, index=False)
    print(f"manifest -> {out}")


if __name__ == "__main__":
    main()
