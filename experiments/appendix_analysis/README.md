# ExoPath Appendix Experiments

This directory contains the appendix experiments and their paper-facing
tables and figures. The scripts reuse the existing models, data loaders,
training entry point, and checkpoint format.

## Paper mapping

| Paper item | Experiment | Entry point | Protocol |
|---|---|---|---|
| Table 10, Appendix C.1 | MSE versus DBLoss training objective | `training_objective_analysis.py` | Same ExoPath architecture and task settings; objective changed between MSE and DBLoss |
| Fig. 8, Appendix C.2 | DBLoss coefficient sensitivity | `dbloss_sensitivity.py` | ECL, Traffic, and ETTh1; one-factor-at-a-time `α_DB` and `β_DB` sweeps |
| Fig. 9, Appendix C.3 | Hidden-dimension sensitivity | `dmodel_sensitivity_multidataset.py` | EPF-DE, EPF-BE, and EPF-FR; `d_model={64,128,256,512,1024}` |
| Fig. 10, Appendix C.4 | Multi-model lookback-length comparison | `lookback_generalization_multimodel.py` | ECL, Traffic, and ETTh1; `H=96`, `L={96,192,336,512,720}` |
| Table 11, Appendix D | Five-seed robustness and metric-wise significance | `run_to_run_stability.py` | Seeds 2021–2025; MSE and MAE summarized separately |
| Fig. 11, Appendix E | Qualitative forecast comparison | `appendix_visualization.py` | Traffic, MS, `L=96`, `H=96`; ExoPath, TimeXer, and CrossLinear; two selected test cases |

## Static appendix settings

Dataset statistics, target identities, temporal partitions, and preprocessing
are documented in Appendix A. The corresponding source configurations are in
`script_val/`, `data_provider/`, `experiments/model_analysis/common.py`, and
`appendix_common.py`. Table 8 and Table 9 are paper configuration tables and
do not require a separate plotting script.

## Commands

### Table 10: training objective

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/training_objective_analysis.py \
  --datasets ECL Weather Traffic DE --objectives MSE DBLoss \
  --seed 2025 --train_missing
python experiments/appendix_analysis/training_objective_analysis.py --table_only
```

### Fig. 8: DBLoss sensitivity

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dbloss_sensitivity.py \
  --datasets ECL Traffic ETTh1 --parameters alpha beta \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dbloss_sensitivity.py --plot_only
```

### Fig. 9: hidden-dimension sensitivity

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py \
  --datasets DE BE FR --values 64 128 256 512 1024 \
  --seed 2025 --train_missing
python experiments/appendix_analysis/dmodel_sensitivity_multidataset.py --plot_only
```

### Fig. 10: lookback length

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/lookback_generalization_multimodel.py \
  --datasets ECL Traffic ETTh1 \
  --models ExoPath CrossLinear TimeXer DLinear XLinear \
  --values 96 192 336 512 720 --seed 2025 --train_missing
python experiments/appendix_analysis/lookback_generalization_multimodel.py --plot_only
```

ExoPath uses DBLoss and comparison models use MSE. The prediction horizon is
fixed at `H=96`; only the historical lookback length changes.

### Table 11: multi-seed robustness

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/run_to_run_stability.py \
  --seeds 2021 2022 2023 2024 2025 --run_missing
python experiments/appendix_analysis/run_to_run_stability.py --plot_only
```

For parallel runs, use a unique `--shard` name and disjoint dataset lists in
each terminal. Run `--merge_shards` after all workers finish.

### Fig. 11: qualitative forecasts

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/appendix_analysis/appendix_visualization.py \
  --retrain
python experiments/appendix_analysis/plot_appendix.py --type visualization
```

The default comparison uses Traffic, MS, `L=96`, `H=96`, and the three models
named in the paper. Two cases are selected from the complete test set to
represent lower and higher target-variation regimes.

### Unified appendix plotting

```bash
python experiments/appendix_analysis/plot_appendix.py --type all
```

The `all` dispatcher rebuilds the connected missing-value, training-objective,
DBLoss, lookback, multi-seed, and qualitative artifacts. Fig. 9 is generated
separately with `--type dmodel`.

## Shared files

- `appendix_common.py`: dataset, model, checkpoint, and output helpers for
  the qualitative analysis;
- `sensitivity_protocol.py`: shared training, evaluation, CSV-audit, and
  plotting utilities;
- `plot_appendix.py`: appendix plotting dispatcher;
- `compute_multiseed_statistics.py`: standalone backup statistics utility;
- `README_zh.md`: Chinese version of this document.

## Outputs and safety

Results are written under `results/appendix_analysis/`, checkpoints under its
`checkpoints/` subdirectory, and figures under `figures/appendix_analysis/`.
Validation data select checkpoints; the paper reports test-set MSE/MAE.
`--plot_only` reads existing artifacts and does not train or create data.
