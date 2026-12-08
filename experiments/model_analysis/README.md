# ExoPath Main-Paper Model Analysis

This directory contains the reproducible analyses reported in Section 4.4 of
the paper. The scripts reuse the existing model, data loader, trainer, and
checkpoint format. They do not change ExoPath's forecasting implementation.

## Paper mapping

| Paper item | Analysis | Entry point | Protocol |
|---|---|---|---|
| Fig. 3, §4.4.1 | EC-EMA adaptive decomposition under exogenous variation | `ec_ema_response.py` | EPF-DE, MS, `L=168`, `H=24`, seed 2025; five equal-frequency quantiles |
| Fig. 4, §4.4.2 | Adaptive exogenous-to-target routing contributions | `context_routing.py` | Weather, MS, `L=96`, `H=96`, 20 test windows, seed 2025 |
| Fig. 5 and Table 7, §4.4.3 | LVR routing-rank sensitivity and complexity | `rank_sensitivity.py` | ECL and Traffic, MS, `H=96`, ranks `{1, 4, 8, 16, 32, 64, 128}`, seed 2025 |
| Fig. 7, §4.4.5 | Accuracy, latency, and memory efficiency | `efficiency.py` | ECL, MS, `H=96`, FP32, 20 warm-up iterations and 100 timed training steps |

The main-paper missing-exogenous-value experiment is implemented in
`missing_value.py` and produces Fig. 6.

## Shared files

- `common.py`: dataset/model configurations, checkpoint discovery, data and
  evaluation helpers, and the seed policy used by the Section 4.4 analyses.
- `plot_all.py`: reads saved CSV/NPY files and rebuilds the model-analysis
  figures; it does not train models.
- `inspect_model.py`: read-only source, module, dimension, and checkpoint audit.
- `__init__.py`: Python package marker.

## Commands

Inspect the source and available checkpoints:

```bash
python experiments/model_analysis/inspect_model.py
```

EC-EMA analysis (paper Fig. 3):

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/ec_ema_response.py \
  --dataset DE --pred_len 24 --seed 2025
```

Routing-contribution analysis (paper Fig. 4):

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/context_routing.py \
  --dataset Weather --pred_len 96 --seed 2025 --num_windows 20
```

Missing historical exogenous-value analysis (paper Fig. 6):

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/missing_value.py
python experiments/appendix_analysis/plot_appendix.py --type missing_value
```

Routing-rank analysis (paper Fig. 5 and Table 7):

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/rank_sensitivity.py \
  --datasets ECL Traffic --pred_len 96 --seed 2025 \
  --ranks 1 4 8 16 32 64 128
```

Efficiency analysis (paper Fig. 7):

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/model_analysis/efficiency.py \
  --dataset ECL --pred_len 96 --seed 2025 \
  --models ExoPath TimeXer CrossLinear iTransformer DLinear PatchTST TiDE TimeMixer TQNet XLinear \
  --warmup_iters 20 --benchmark_iters 100 --require_all
```

Rebuild saved model-analysis figures:

```bash
python experiments/model_analysis/plot_all.py
```
