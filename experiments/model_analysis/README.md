# ExoPath model analyses

This directory contains the reproducible model-mechanism analyses used in
Section 4.4 of the current paper. It reuses the released model, data loader,
trainer, and checkpoint format; it does not change ExoPath's forecasting
implementation.

## Mapping to the current paper

| Paper item | Analysis | Entry point | Code note |
|---|---|---|---|
| Figure 3, §4.4.1 | EC-EMA adaptive decomposition under exogenous variation | `experiments/appendix_analysis/ec_ema_response.py` | EPF-DE, MS, `L=168`, `H=24`, seed 2025; full test set, five equal-frequency `nu` quantiles. |
| Table 8, §4.4.1 | EPF-DE quantile-group forecast MSE/MAE | `experiments/appendix_analysis/ec_ema_existing_evidence.py` and `experiments/appendix_analysis/aggregate_quantile_mse.py` | Reuses the Figure 3 windows and appends final forecast errors; it is inference-only and does not retrain. |
| Figure 4, §4.4.2 | Adaptive exogenous-to-target routing contribution | `context_routing.py` | Weather-MS, `L=96`, `H=96`, seed 2025; decomposes the target-side LVR logit by source on the full test set and displays 20 evenly spaced windows. |
| Figure 5, §4.4.3 | LVR routing-rank sensitivity | `rank_sensitivity.py` | ECL and Traffic, MS, `H=96`, seed 2025; evaluates ranks `{1,4,8,16,32,64,128}` and records validation/test error and parameter counts. |
| Table 9, §4.4.3 | Routing complexity | `rank_sensitivity.py` and recorded model metadata | Uses the same rank audit; Table 9 is the complexity table. The old reference to Table 7 was incorrect—Table 7 is the main-paper routing/branch ablation table. |
| Figure 6, §4.4.4 | Missing historical exogenous context | `missing_value.py` | ECL-MS, `L=96`, `H=96`, seed 2025; test-time-only zero/Gaussian corruption at 0%, 10%, 30%, and 50%, with no retraining. |
| Figure 7, §4.4.5 | Accuracy, latency, and memory efficiency | `efficiency.py` | ECL-MS, `H=96`, seed 2025; FP32, batch 8, 20 warm-up iterations and 100 timed steps. Existing verified checkpoints are reused where available; only explicitly designated reruns train. |

The structural ablations reported in main-paper Tables 5--7 are owned by
`response/final_matrix/`; they are not rerun by the mechanism-analysis scripts
in this directory.

## Code notes (every entry in this directory)

| File | Purpose and actual behavior |
|---|---|
| `__init__.py` | Marks the directory as a Python package; no experiment or output. |
| `common.py` | Shared dataset/model namespaces, checkpoint discovery/loading, data preparation, evaluation, seed policy, parameter counting, and source-manifest helpers. Other analysis scripts import it rather than duplicating the trainer. |
| `inspect_model.py` | Read-only audit of the actual `models.ExoPath.Model` module tree, EC-EMA/EBG/LVR paths, dimensions, source hashes, and available checkpoints. It writes `results/model_analysis/protected_source_manifest_seed2025.json` and `README_analysis.md`; it does not train. |
| `archive_seed2025_checkpoints.py` | Process-external protection utility. It copies explicitly provenance-backed Full seed-2025 checkpoints to `results/model_analysis/retained_checkpoints/`, verifies CPU loading and hashes, and records a manifest. It never deletes, modifies, or trains. |
| `context_routing.py` | Figure 4 analysis. In `eval()`/no-grad mode it replays the bias-free LVR and attributes the target logit to historical exogenous sources, while checking reconstruction. Outputs `fig4_routing_*.csv/.npy` and an audit CSV. |
| `rank_sensitivity.py` | Figure 5/Table 9 rank sweep. It evaluates the complete ECL/Traffic rank grid, safely resumes completed rows, records errors/parameters/runtime metadata, and creates the Figure 5 plot through `plot_all.py`. Missing checkpoints may train only when the training flag is enabled. |
| `missing_value.py` | Figure 6 test-time stress test. It corrupts only historical exogenous channels of ECL-MS test windows, evaluates zero/Gaussian replacements at four ratios, and writes `missing_history_ecl_ms96_seed2025.csv`; no optimizer step is used. |
| `efficiency.py` | Figure 7 benchmark. It evaluates accuracy before timing, then measures FP32 inference/training-step latency and peak memory with the fixed batch/warm-up/iteration protocol. It preserves old verified checkpoints and writes partial/final audit CSVs. |
| `plot_all.py` | Read-only renderer for Figures 3--5 and 7 when the corresponding `results/model_analysis/` CSV/NPY inputs exist. The authoritative Figure 3 inputs produced by R1-12 live under `response/r1-12/results/`; this renderer never constructs or trains a model. |

## Commands

### Inspect the implementation and protect provenance

```bash
python experiments/model_analysis/inspect_model.py
python experiments/model_analysis/archive_seed2025_checkpoints.py
```

### Figure 4: routing contribution

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/context_routing.py \
  --dataset Weather --pred_len 96 --seed 2025 --num_windows 20 \
  --no_train_if_missing
```

### Figure 5/Table 9: routing rank

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/rank_sensitivity.py \
  --datasets ECL Traffic --pred_len 96 --seed 2025 \
  --ranks 1 4 8 16 32 64 128 --no_train_if_missing
```

### Figure 6: missing historical exogenous values

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/missing_value.py
python experiments/appendix_analysis/plot_appendix.py --type missing_value
```

### Figure 7: efficiency

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/efficiency.py \
  --models ExoPath TimeXer CrossLinear iTransformer DLinear PatchTST TiDE TimeMixer XLinear
```

### Appendix C.5/C.6 entry points

The Table 13 and Table 14 commands are intentionally not duplicated here.
Run them from `experiments/appendix_analysis/README.md`, which is the single
source of truth for the appendix entry paths and their response output
locations.

### Rebuild saved model-analysis figures

```bash
python experiments/model_analysis/plot_all.py --allow_missing
```

