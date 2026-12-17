# ExoPath appendix experiments

This directory contains the reproducible appendix analyses and the utilities
that turn their audited CSV files into paper tables and figures. The scripts
reuse the repository model, data loaders, trainer, and checkpoint format; they
do not change the forecasting implementation.

## Mapping to the current paper

The numbering below follows the current manuscript, not the numbering used by
older versions of these README files.

| Paper item | What is reported | Code files | Code note |
|---|---|---|---|
| Table 11, Appendix C.1 | ExoPath trained with standard MSE versus DBLoss | `training_objective_analysis.py` | Keeps the reported task/model fields fixed within each dataset and horizon, changes only the objective, selects by validation MSE, and writes test MSE/MAE plus audit tables. |
| Table 12, Appendix C.1 | MSE/DBLoss cross-model comparison | Completed benchmark/objective CSVs assembled for the manuscript | This is a paper-level comparison table; `training_objective_analysis.py` supplies the controlled ExoPath objective rows but does not fabricate baseline rows. |
| Figure 8, Appendix C.2 | DBLoss coefficient sensitivity | `dbloss_sensitivity.py` | ECL, Traffic, and ETTh1, seed 2025; one coefficient is varied at a time and the other is held fixed. |
| Figure 9, Appendix C.3 | Hidden-dimension sensitivity | `dmodel_sensitivity_multidataset.py` | EPF-DE, EPF-BE, and EPF-FR, seed 2025; evaluates `d_model={64,128,256,512,1024}`. |
| Figure 10, Appendix C.4 | Multi-model lookback-length comparison | `lookback_generalization_multimodel.py` | ECL, Traffic, and ETTh1, `H=96`; only `L={96,192,336,512,720}` changes. ExoPath uses DBLoss and comparison models use their recorded objective. |
| Table 13, Appendix C.5 | Learned `a`, `gamma`, and Q1--Q5 forecast MSE | `experiments/appendix_analysis/ec_ema_response.py`, `experiments/appendix_analysis/ec_ema_existing_evidence.py`, `experiments/appendix_analysis/aggregate_quantile_mse.py` | Post-hoc inference from verified Full checkpoints; reports the actual ECL、ETTh1、Traffic、Weather EC-EMA parameters and quantile-group errors, not a new ablation. |
| Table 14, Appendix C.6 | Trend--residual branch-level predictive alignment | `experiments/appendix_analysis/branch_alignment_all_horizons.py` (authoritative selector), `experiments/appendix_analysis/branch_alignment_cases.py` (numerical core) | Read-only Full+DBLoss, seed-2025 checkpoint analysis. The final manuscript cases are Traffic `H=720`, ETTh2 `H=96`, and ECL `H=720`; this is not a 4.3 training ablation. |
| Table 15, Appendix D.2 | Feature-level definitions of routing variants | `models/ExoPath.py`, `models/ExoPathAblation.py`, and the ablation response files | Static definition table; no appendix training command is required here. |
| Table 16, Appendix D.3 | Parameter-count / architecture controls | Model metadata and completed benchmark audit CSVs | Static summary assembled from the recorded configurations; do not treat it as a new sensitivity sweep. |
| Appendix D.4 | Significance-testing protocol | The seed-level audit plus the manuscript statistics scripts | Protocol text is fixed in the paper. The scripts provide complete seed-level rows; the reported cross-model tests are computed only where matched repetitions exist. |
| Table 17, Appendix E | Five-seed ExoPath/XLinear comparison and Welch tests | `run_to_run_stability.py` plus the completed comparison/statistics CSVs | Main-result stability uses seeds 2021--2025. For long-horizon tasks, the four horizons are averaged within each seed before the across-seed statistics are formed. |
| Figure 11, Appendix F | Qualitative forecast comparison | `appendix_visualization.py` and `plot_appendix.py` | Complete-test-set candidate ranking for Traffic-MS, `L=96`, `H=96`; renders the two selected cases for ExoPath, TimeXer, and CrossLinear. |

The missing-historical-exogenous-value experiment is implemented in
`experiments/model_analysis/missing_value.py` and produces Figure 6 in the main paper
(§4.4.4), not an appendix table.

## Code notes (every entry in this directory)

| File | Purpose and actual behavior |
|---|---|
| `appendix_common.py` | Shared paths, seed-2025 argument builders, Weather-MS visual profiles, checkpoint lookup, and train-or-load logic used by Figure 6 and Figure 11. It is a library module and has no standalone paper output. |
| `sensitivity_protocol.py` | Non-model infrastructure for the sensitivity studies: repository paths, validation/checkpoint selection, resumable audit-row merging, publication plotting style, and vector/PNG export. It does not define a model variant. |
| `training_objective_analysis.py` | Controlled MSE-versus-DBLoss experiment for ECL, Traffic, ETTh2 (`H=96,192,336,720`) and EPF-DE (`H=24,48,96,168`) at seed 2025. `--train_missing` permits training; `--table_only` is read-only. Outputs are under `results/appendix_analysis/`. |
| `dbloss_sensitivity.py` | DBLoss `alpha`/`beta` sweep for ECL, Traffic, and ETTh1 at seed 2025. `--plot_only` reads the existing CSV; without `--train_missing` it will not invent missing rows. |
| `dmodel_sensitivity_multidataset.py` | ExoPath width sweep on EPF-DE/BE/FR at seed 2025. It records validation/test metrics and parameter counts, and separates training from plotting with `--train_missing` and `--plot_only`. |
| `lookback_generalization_multimodel.py` | Tests only the historical length on ECL, Traffic, and ETTh1 at `H=96` for ExoPath and the listed baselines. It preserves each model profile and writes raw and summary CSVs; `--plot_only` is non-training. |
| `run_to_run_stability.py` | Drives the main `script_val/exogenous_forecast/**/*_MS_*.sh` commands for seeds 2021--2025, resumes successful script/seed pairs, and writes seed rows, mean/sample-SD summaries, MSE/MAE tables, and an optional figure. It is the source audit for Table 17, not a three-seed ablation runner. |
| `compute_multiseed_statistics.py` | Standalone read-only statistics utility. It computes mean, sample SD, and a two-sided t confidence interval from an already completed seed-level CSV; it does not train and does not manufacture a between-model p-value. |
| `appendix_visualization.py` | Restores or trains the fixed Weather-MS visual checkpoints, verifies test-window identity across models, ranks the complete test set, and exports an auditable candidate list plus two selected cases. |
| `plot_appendix.py` | Plot/table dispatcher. `--type missing_value/objective/dbloss/dmodel/lookback/stability/visualization/visualization_candidates/all` only consumes saved artifacts (except the called training scripts themselves); it writes appendix PDFs/PNGs and derived tables. |
| `ec_ema_response.py` | Appendix C.5/Table 13 extraction: replays the target-side EC-EMA on the complete EPF-DE test split, records the learned `a`, `gamma`, window-wise `nu`/`alpha`, and exact five-bin Q1--Q5 groups. It is inference-only unless an explicit checkpoint/training option is supplied by the shared loader. |
| `ec_ema_existing_evidence.py` | Appendix C.5 evidence augmenter: reads the preserved Figure 3 windows and appends the final combined-forecast MSE/MAE for the same windows; it never relabels or fabricates missing windows. |
| `ec_ema_mechanism.py` | General checkpoint-only EC-EMA mechanism audit for a supplied dataset/horizon/checkpoint; reports learned parameters and quantile errors without optimizer steps. |
| `extract_seed2025_ec_ema_parameters.py` | CPU-only provenance extractor for archived seed-2025 Full-MS checkpoints; writes the cross-dataset `a`/`gamma` table from the retained manifest. |
| `aggregate_quantile_mse.py` | Combines the per-dataset C.5 Q1--Q5 CSVs into long and wide tables; it only aggregates rows that actually exist. |
| `branch_diagnostics.py` | Shared numerical helper for Appendix C.6: RevIN/EC-EMA reference reconstruction, branch shape normalization, and cross-errors. It is not a trainer. |
| `branch_alignment_cases.py` | Complete-test-set C.6 evaluator: extracts pre-fusion trend/residual outputs, verifies inverse-RevIN reconstruction, computes the 2×2 cross-errors and T0/zero baselines, and records per-window diagnostics. |
| `branch_alignment_all_horizons.py` | Authoritative C.6 multihorizon inventory and selector: recursively audits verified Full+DBLoss/MS/seed-2025 checkpoints, de-duplicates by weight hash, evaluates each checkpoint with its own `L/H`, and writes pass/fail manifests. |

## Main commands

Run from the repository root. Training flags are explicit; use the plot-only
or no-training options when the required checkpoint/CSV already exists.

### Table 11: objective control

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/training_objective_analysis.py \
  --datasets ECL Traffic ETTh2 DE --objectives MSE DBLoss \
  --seed 2025 --train_missing
python experiments/appendix_analysis/training_objective_analysis.py --table_only
```

### Figure 8: DBLoss sensitivity

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dbloss_sensitivity.py \
  --datasets ECL Traffic ETTh1 --parameters alpha beta \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dbloss_sensitivity.py --plot_only
```

### Figure 9: hidden dimension

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py \
  --datasets DE BE FR --values 64 128 256 512 1024 \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py --plot_only
```

### Figure 10: lookback length

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/lookback_generalization_multimodel.py \
  --datasets ECL Traffic ETTh1 \
  --models ExoPath CrossLinear TimeXer DLinear XLinear \
  --values 96 192 336 512 720 --seed 2025 --train_missing
python experiments/appendix_analysis/lookback_generalization_multimodel.py --plot_only
```

### Table 17: five-seed stability audit

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/run_to_run_stability.py \
  --seeds 2021 2022 2023 2024 2025 --run_missing
python experiments/appendix_analysis/run_to_run_stability.py --plot_only
```

Use disjoint `--shard` names and dataset/horizon filters for parallel workers;
run `--merge_shards` only after all workers finish.

### Figure 11: qualitative forecasts

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/appendix_visualization.py \
  --retrain
python experiments/appendix_analysis/plot_appendix.py --type visualization
```

### Rebuild saved appendix artifacts

```bash
python experiments/appendix_analysis/plot_appendix.py --type all
```

### Table 13: Appendix C.5 EC-EMA evidence

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/ec_ema_response.py \
  --dataset DE --pred_len 24 --seed 2025
python experiments/appendix_analysis/ec_ema_existing_evidence.py --device cuda:0
python experiments/appendix_analysis/extract_seed2025_ec_ema_parameters.py
python experiments/appendix_analysis/aggregate_quantile_mse.py
```

### Table 14: Appendix C.6 branch alignment

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/branch_alignment_all_horizons.py
```
