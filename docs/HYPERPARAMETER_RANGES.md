# Observed Hyperparameter Ranges

This document summarizes the hyperparameter values used by the released ExoPath experiment scripts. It is a descriptive record of the existing configurations, not a proposed hyperparameter-search space.

## Scope

The statistics are collected from the 61 shell scripts under `scripts/` on the `main` branch:

- **33 MS configurations** under `scripts/exogenous_forecast/`.
- **28 M configurations** under `scripts/long_term_forecast/`.

All 61 scripts currently specify `ExoPath` as the model. The ranges below aggregate the two forecasting settings and all datasets; they should not be interpreted as dataset-specific ranges.

## Observed ranges

The following table reports the minimum and maximum values observed in the experiment configurations. For integer-valued parameters, only the bounds are reported; this does not mean that every integer inside the interval was tested.

| Parameter | Observed minimum | Observed maximum | Notes |
|---|---:|---:|---|
| `learning_rate` | `5e-5` | `5e-2` | Continuous-valued |
| `weight_decay` | `0` | `3.0976471037790353e-6` | Continuous-valued |
| `dropout` | `0` | `0.8` | Continuous-valued |
| `dbloss_alpha` | `0.05` | `0.95` | Continuous-valued |
| `dbloss_beta` | `0` | `0.95` | Continuous-valued |
| `d_model` | `16` | `768` | Integer-valued; bounds only |
| `d_ff` | `0` | `6144` | `0` activates the automatic dimension rule |
| `num_groups` | `2` | `256` | Integer-valued; bounds only |
| `batch_size` | `4` | `512` | Integer-valued; bounds only |
| `patience` | `3` | `20` | Integer-valued; bounds only |
| `e_layers` | `2` | `5` | Effective values: parser default `2`, one script overrides it to `5` |

## Observed values of continuous-valued parameters

The lists below contain the distinct numeric values actually present in the shell-script configurations. They are included for traceability and are not a recommendation to search every value.

### Learning rate (`learning_rate`)

```text
[5e-5, 9.693576254163805e-5, 1e-4, 2e-4, 3e-4,
 3.167333233765643e-4, 5e-4, 5.795122042145632e-4,
 6.368133933086496e-4, 7e-4, 1e-3, 1.3760413464609872e-3,
 1.5e-3, 2.2392956565151323e-3, 3e-3, 3.9584612100526904e-3,
 4e-3, 5e-3, 5.682577417576715e-3, 6.082500706486549e-3,
 7e-3, 8.64489251652693e-3, 1e-2, 2e-2, 5e-2]
```

### Weight decay (`weight_decay`)

```text
[0, 1e-8, 3e-8, 1e-7, 1.3587991900751026e-7,
 1.6559332201358813e-7, 2.620800401732645e-7, 3e-7,
 1e-6, 3e-6, 3.0976471037790353e-6]
```

### Dropout (`dropout`)

```text
[0, 0.05, 0.10, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35,
 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
```

### DBLoss smoothing factor (`dbloss_alpha`)

```text
[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.95]
```

### DBLoss balancing factor (`dbloss_beta`)

```text
[0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.95]
```

## Forecasting and training settings

These values describe task configurations rather than the main model/training hyperparameters above.

| Setting | Observed minimum | Observed maximum |
|---|---:|---:|
| `seq_len` | `96` | `168` |
| `label_len` | `48` | `84` |
| `pred_len` | `24` | `720` |
| `train_epochs` | `30` | `30` |

## Interpretation notes

1. These are observed values from the released scripts, not the full set of values accepted by the argument parser.
2. The intervals are descriptive bounds. In particular, the integer-valued parameters are not continuous search dimensions, and not every integer between their bounds appears in the scripts.
3. In `run.py`, `d_ff=0` means that the RQG hidden dimension is set automatically to `4 * d_model`; it is not a zero-width feed-forward layer.
4. Floating-point values are normalized for readability where shell scripts contain equivalent representations such as `0.15000000000000002`.
5. Parameters not listed here are omitted because they are categorical, fixed by the scripts, or outside this numerical range summary.

## Source files

- [MS experiment scripts](../scripts/exogenous_forecast/)
- [M experiment scripts](../scripts/long_term_forecast/)
- [Argument definitions in run.py](../run.py)
