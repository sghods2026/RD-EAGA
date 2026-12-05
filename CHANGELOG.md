# Changelog

## v1.1.0
- `scripts/beta_lambda_sensitivity.py`: driver for the beta-lambda grid (Table 20, Appendix D, Fig. 12); documents that the archived grid used the size-matched surrogate graphs.
- `results/beta_lambda_sensitivity_bundled_{raw,summary}.csv`: the same grid on the bundled SNDlib graphs.
- `figures/fig02_topologies.{pdf,png}`: Fig. 2 regenerated from `data/topologies/` (vector PDF, 600 dpi PNG).
- `CITATION.cff`: author metadata; README notes that Table G1 is auxiliary.

## v1.0.0 - public release accompanying the manuscript
- `results/seed_runs/` flattened to `run1..run10/` to match manuscript Appendix B (contents unchanged).
- `figures/fig02_topologies.png` added (copy of `results/core/04_Figures/sndlib_topologies.png`, manuscript Fig. 2).
- `data/topologies/README.md` (source and attribution), `results/seed_runs/run9/NOTE.md` added.
- Repository URL filled in `README.md` and `CITATION.cff`; beta-lambda grid configuration documented in `README.md`.
- `SHA256SUMS.txt` regenerated.

## Earlier changes (relative to the original archive "RD-EAGA-reproducibility-repository")

## Fixed
- `src/eaga_reproduction.py`: `load_topology` looked for `data/<name>.gml` while the archive stores the files in `data/topologies/`, so a fresh run silently used a synthetic surrogate graph. It now searches both locations, accepts `--topology-source bundled` (hard error if the file is missing) and warns when the surrogate is used in `auto` mode. The archived results (all 800 rows record "bundled TopoHub/SNDlib GML") were not affected.
- `src/postprocess_results.py`: topology plot read `data/<name>.gml` (FileNotFoundError with the released layout); now uses `data/topologies/`.
- `src/reproduce_executed_profile.sh`: `--topology-source bundled`, configurable `PYTHON`/`WORKERS`, header warning that it overwrites outputs.
- `environment/requirements.txt` replaced by the pinned versions of the manuscript (Sec. 3.5).

## Added
- `scripts/` (seed-cluster analysis, training-size and generation-budget sensitivity, checkpoint retrain check, figure generation) with argparse defaults and no hard-coded paths; `patches/load_topology.patch`.
- `results/seed_cluster/`, `results/training_sensitivity_seeds*.csv`, `results/generation_sensitivity_seeds*.csv`, `results/benchmark_replay_check.csv`, `results/checkpoint_retrain_check.json`; `figures/` (vector + PNG).
- `README.md`, `results/README.md`, `CITATION.cff` (TODO author fields), `.gitignore`, this file.

## Removed / moved
- `paper/` (LaTeX/BibTeX/citation audit of an earlier manuscript draft; does not match the final paper), `src/update_manuscript.py` (edits a stale draft .docx that is not shipped), `src/__pycache__/`, duplicate `data/*.gml`.
- `results/{hierarchical_blocked_stats,failure_aware_utility,training_sensitivity,generation_sensitivity}.csv` moved to `results/superseded/`.
