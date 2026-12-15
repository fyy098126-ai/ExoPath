# ExoPath Ablation Significance Results

## Location in the public repository

Place this directory in the public ExoPath repository at:

```text
docs/ablation_significance/
```

The corresponding local directory is:

```text
/home/mlc8/fy/ExoPath/docs/ablation_significance/
```

This is an independent release copy assembled from
`results/ablation_summaries/`; the source directory is not modified.

## Files included in this release

| File | Contents |
|---|---|
| `decomposition_selected_paired_t.md` | Two-sided paired t tests for decomposition variants |
| `residual_selected_paired_t.md` | Two-sided paired t tests for residual/routing variants |
| `xlinear_selected_paired_t.md` | Two-sided paired t tests for XLinear variants |
| `selected_paired_t_significance.csv` | Raw p-values, Holm q-values, t statistics, differences, means, and standard deviations for all complete variant comparisons |
| `significance_appendix_summary.md` | Compact significance summary for the paper appendix |
| `README_zh.md`, `README_en.md` | Chinese and English release descriptions |

The release does not include the ablation main tables, completeness/missing-task
records, raw per-task CSVs, training logs, checkpoints, or batch scripts.

## Statistical protocol

- Ablation seeds are 2024, 2025, and 2026.
- For long-term forecasting, H=96, 192, 336, and 720 are averaged within each
  seed; the three seeds are then the paired observations.
- EPF uses H=24 directly.
- Within each dataset/mode, Full is compared with every variant using a
  two-sided paired t test with `df=2`.
- Differences are defined as `Full - Variant`.
- Holm correction is applied separately to MSE and MAE; `Holm q < 0.05` is
  considered significant.
- A variant without all three seeds is omitted from testing and no p-values are
  imputed; other complete variants in the same dataset/mode are still tested.

## Summary statistics

The public results contain 50 complete comparisons:

| Group | Complete comparisons | MSE significant after Holm | MAE significant after Holm |
|---|---:|---:|---:|
| Decomposition | 11 | 11/11 | 11/11 |
| Residual/routing | 30 | 30/30 | 30/30 |
| XLinear | 9 | 9/9 | 9/9 |
| Total | 50 | 50/50 | 50/50 |

The decomposition EMA variants for ECL-M, ETTh1-M, and Traffic-M do not have
complete three-seed pairs and are therefore omitted. The complete
`w/o Explicit Decomposition` comparisons for those three M settings are still
tested individually, and all three comparisons are significant for both metrics.
