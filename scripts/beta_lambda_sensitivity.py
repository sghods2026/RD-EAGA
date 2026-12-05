#!/usr/bin/env python3
"""Post-hoc beta-lambda sensitivity grid for the RD-EAGA selection score (manuscript Table 20, Appendix D, Fig. 12).

RD-EAGA selects the candidate initial population with the lowest score
    S = mu + beta * sigma + lambda * (1 - D(P))            (manuscript Eq. 26)
The main benchmark fixes beta = 0.35 and lambda = 3.0. This script re-runs RD-EAGA on a 5 x 5 grid
    beta   in {0, 0.15, 0.35, 0.55, 0.75}
    lambda in {0, 1.5, 3.0, 4.5, 6.0}
for two topologies (abilene, geant), 30 sequential demands, root seeds 20260901 and 20260902,
with the shipped checkpoint and the GA profile of the benchmark (15 generations, stagnation 3,
candidate-path pool 15, 4 candidate populations, T = 3 MC-dropout samples).

Scenario construction: the network state and the demand sequence are drawn with NetworkState(seed=root)
and are identical for all 25 grid cells of a (topology, seed) pair; the GA seed of demand j is root + j.

Topology source. The archived grid (results/beta_lambda_sensitivity_raw.csv) was produced with the
size-matched synthetic graphs returned by load_topology(name, "surrogate") (Abilene: 12 nodes / 15 links,
GEANT: 22 nodes / 36 links), i.e. the loader fallback that was active before the topology-loader fix
(see CHANGELOG.md and patches/load_topology.patch). Use the default --topology-source surrogate to
reproduce the archived rows; use --topology-source bundled to run the same grid on the SNDlib graphs.

RD-EAGA draws its MC-dropout masks from the global torch RNG, so rows are reproducible in distribution;
in practice most cells reproduce the archived success rate, cost and delay exactly (see --compare).

Usage (repository root):
    python scripts/beta_lambda_sensitivity.py                                   # archived configuration
    python scripts/beta_lambda_sensitivity.py --compare results/beta_lambda_sensitivity_raw.csv --out /tmp/bl.csv
    python scripts/beta_lambda_sensitivity.py --topology-source bundled --out results/beta_lambda_sensitivity_bundled_raw.csv
Smoke test: --betas 0.35 --lambdas 3.0 --seeds 20260901 --topologies abilene --out /tmp/bl.csv
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
ap.add_argument("--out", default="results/beta_lambda_sensitivity_raw.csv")
ap.add_argument("--topology-source", choices=["surrogate", "bundled"], default="surrogate")
ap.add_argument("--topologies", nargs="+", default=["abilene", "geant"])
ap.add_argument("--seeds", type=int, nargs="+", default=[20260901, 20260902])
ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.15, 0.35, 0.55, 0.75])
ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 1.5, 3.0, 4.5, 6.0])
ap.add_argument("--load", type=int, default=30, help="sequential demands per scenario")
ap.add_argument("--mc-samples", type=int, default=3)
ap.add_argument("--compare", default=None, help="optional archived raw csv to compare against")
a = ap.parse_args()

repo = Path(a.repo)
sys.path.insert(0, str(repo / "src"))
import eaga_reproduction as er  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
bundle = er.load_quality_model(repo / "models" / "population_quality_gmm.pt")
ga = er.GAConfig()
ga.generations, ga.stagnation, ga.path_pool_size, ga.candidate_populations = 15, 3, 15, 4


def rd_eaga(state, demand, seed, beta, lam):
    """RD-EAGA as in er.solve_one, with beta and lambda as arguments instead of 0.35 / 3.0."""
    import time
    t0 = time.perf_counter()
    paths = er.candidate_paths(state, demand, ga.path_pool_size)
    if not paths:
        return dict(success=False, cost=np.nan, delay=np.nan, runtime=time.perf_counter() - t0, generations=0, uncertainty=0.0)
    pops = [er.random_population(paths, ga, random.Random(seed + 1009 * i)) for i in range(ga.candidate_populations)]
    mean, std = er.score_populations(bundle, state, pops, mc_samples=a.mc_samples)
    score = mean + beta * std + lam * np.asarray([1.0 - er.path_diversity(p) for p in pops])
    chosen, _, gens = er.run_fast_ga_from_population(state, demand, pops[int(np.argmin(score))], paths, ga, seed)
    runtime = time.perf_counter() - t0
    if chosen is None:
        return dict(success=False, cost=np.nan, delay=np.nan, runtime=runtime, generations=gens, uncertainty=float(np.mean(std)))
    _, feasible, m = er.fitness(state, chosen, demand, ga.penalty_scale)
    if feasible:
        state.apply_path(chosen, demand)
    return dict(success=feasible, cost=m.get("total_cost", np.nan), delay=m.get("delay", np.nan),
                runtime=runtime, generations=gens, uncertainty=float(np.mean(std)))


rows = []
for topo_name in a.topologies:
    topo = er.load_topology(topo_name, a.topology_source)
    for seed in a.seeds:
        base = er.NetworkState(topo, seed=seed)
        demands = [base.sample_demand() for _ in range(a.load)]
        for beta in a.betas:
            for lam in a.lambdas:
                state = base.clone()
                df = pd.DataFrame([rd_eaga(state, d, seed + j, beta, lam) for j, d in enumerate(demands)])
                s = df[df.success == True]  # noqa: E712
                rows.append(dict(topology=topo_name, seed=seed, load=a.load, beta=beta, **{"lambda": lam},
                                 success_rate=float(df.success.mean()),
                                 avg_cost=float(s.cost.mean()) if len(s) else np.nan,
                                 avg_delay=float(s.delay.mean()) if len(s) else np.nan,
                                 avg_runtime=float(df.runtime.mean()),
                                 avg_generations=float(df.generations.mean()),
                                 avg_uncertainty=float(df.uncertainty.mean())))
                print(f"{topo_name} seed={seed} beta={beta} lambda={lam} success={rows[-1]['success_rate']:.3f}", flush=True)

raw = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
raw.to_csv(a.out, index=False)
summary = raw.groupby(["beta", "lambda"])[["success_rate", "avg_cost", "avg_delay", "avg_runtime", "avg_generations", "avg_uncertainty"]].agg(["mean", "std"])
summary.to_csv(str(a.out).replace("_raw.csv", "_summary.csv") if a.out.endswith("_raw.csv") else str(a.out).replace(".csv", "_summary.csv"))
print(summary[["success_rate", "avg_cost"]].round(4).to_string())

if a.compare:
    ref = pd.read_csv(a.compare)
    keys = ["topology", "seed", "beta", "lambda"]
    m = raw.merge(ref, on=keys, suffixes=("", "_ref"))
    for c in ["success_rate", "avg_cost", "avg_delay"]:
        d = (m[c] - m[c + "_ref"]).abs()
        print(f"{c}: cells compared {len(m)}, exact (|diff|<1e-9) {(d < 1e-9).sum()}, max |diff| {d.max():.4g}")
    g_new = raw.groupby(["beta", "lambda"]).success_rate.mean()
    g_ref = ref.groupby(["beta", "lambda"]).success_rate.mean()
    print(f"grid-mean success: max |diff| over 25 cells {(g_new - g_ref).abs().max():.4g}")
