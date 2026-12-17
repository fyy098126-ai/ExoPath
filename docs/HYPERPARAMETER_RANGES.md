# ExoPath Hyperparameter Values

This document records the numerical hyperparameter values used by the released ExoPath training configurations and the initialization values defined in the model implementation. The candidate lists below are the distinct values used in the released experiment scripts; they are not a newly proposed search space.

## Scope

The values are collected from all 61 shell scripts on the `main` branch:

- **33 MS configurations** in `scripts/exogenous_forecast/`.
- **28 M configurations** in `scripts/long_term_forecast/`.

The candidate lists aggregate the datasets and prediction horizons covered by these scripts. The exact configuration for an individual dataset and prediction horizon is specified in its corresponding shell script.

## Main model and training hyperparameters

### Exact candidate values

| Parameter | Values used in the released configurations | Notes |
|---|---|---|
| Low-rank routing rank (`r`) | `[2, 3, 4, 6, 8, 12, 16, 21, 24, 32, 48, 64, 96, 128, 192,  256]` | Scripts that omit `--r` use the model's channel-dependent default (4, 8, or 16). The router applies `min(r, c_in_router)` as its effective rank. |
| Model dimension (`d_model`) | `[16, 48, 64, 96, 192, 256, 320, 384, 448, 512, 640, 768]` | Integer-valued candidates. |
| RQG hidden dimension (`d_ff`) | `[0, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120, 6144]` | `0` activates the automatic rule `d_ff = 4 * d_model`. |
| Dropout (`dropout`) | `[0, 0.05, 0.10, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]` | Equivalent floating-point representations are normalized (e.g., `0.15000000000000002` is listed as `0.15`). |
| Learning rate (`learning_rate`) | `[5e-5, 9.693576254163805e-5, 1e-4, 2e-4, 3e-4, 3.167333233765643e-4, 5e-4, 5.795122042145632e-4, 6.368133933086496e-4, 7e-4, 1e-3, 1.3760413464609872e-3, 1.5e-3, 2.2392956565151323e-3, 3e-3, 3.9584612100526904e-3, 4e-3, 5e-3, 5.682577417576715e-3, 6.082500706486549e-3, 7e-3, 8.64489251652693e-3, 1e-2, 2e-2, 5e-2]` | Exact distinct values used in the shell scripts. |
| Batch size (`batch_size`) | `[4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 512]` | Integer-valued candidates. |

### EC-EMA initialization

The EC-EMA parameters are initialized in `models/ExoPath.py` rather than passed as command-line arguments in the shell scripts.

| Paper symbol | Implementation parameter | Initial value | Implementation detail |
|---|---|---:|---|
| (a) | `base_alpha_logits` | `0.0` | Initialized as a zero vector with one entry per endogenous output channel. It is learnable during training. |
| (gamma) | `vol_sensitivity` | `2.0` | Initialized as a learnable scalar. It is instantiated when exogenous channels are present (the MS setting); it is not instantiated in the M setting. |

In the implementation, the smoothing logits are computed as `base_alpha_logits - vol_sensitivity * exo_variation_summary`. Thus, `base_alpha_logits` corresponds to (a), and `vol_sensitivity` corresponds to (gamma).

## Additional numerical training settings

The following values are also specified in the released scripts.

| Parameter | Values used / range | Notes |
|---|---|---|
| `weight_decay` | `[0, 1e-8, 3e-8, 1e-7, 1.3587991900751026e-7, 1.6559332201358813e-7, 2.620800401732645e-7, 3e-7, 1e-6, 3e-6, 3.0976471037790353e-6]` | Exact distinct values. |
| DBLoss smoothing factor (`dbloss_alpha`) | `[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.95]` | Exact distinct values. |
| DBLoss balancing factor (`dbloss_beta`) | `[0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.95]` | Exact distinct values. |
| Early-stopping patience (`patience`) | `[3, 5, 7, 10, 15, 20]` | Exact distinct values used in the released scripts. |

## Forecasting and training settings

| Setting | Values / range |
|---|---:|
| `seq_len` | `96–168` |
| `label_len` | `48–84` |
| `pred_len` | `24–720` |
| `train_epochs` | `30` |

## Notes on interpreting the values

1. The lists are the distinct numerical values explicitly used in the released shell-script configurations. They should be read as discrete candidate sets, not as continuous intervals.
2. The initialization values for (a) and (gamma) come directly from the model implementation. These parameters are learnable after initialization; their initial values are not command-line search candidates.
3. When `d_ff=0`, the implementation sets the RQG hidden dimension to `4 * d_model`; it does not create a zero-width layer.
4. When `--r` is omitted, the model selects a default rank according to the input dimensionality: 16 when (C \geq 321), 8 when (21 \leq C < 321), and 4 when (C < 21).
5. The shell scripts provide the dataset- and horizon-specific configurations. The lists in this document summarize the distinct values across the released scripts.

## Source files

- [MS experiment scripts](../scripts/exogenous_forecast/)
- [M experiment scripts](../scripts/long_term_forecast/)
- [Model implementation and EC-EMA initialization](../models/ExoPath.py)
- [Argument definitions in run.py](../run.py)
