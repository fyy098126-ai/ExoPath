# Appendix significance summary

This compact table is intended for an appendix. It reports the number of
complete Full-versus-variant comparisons and the range of Holm-adjusted q-values
within each dataset/mode. The underlying per-variant values are in
`selected_paired_t_significance.csv`.

Each comparison uses three paired seed-level observations (2024, 2025 and
2026). For long-term forecasting, the four horizons are averaged within each
seed before testing. Tests are two-sided paired t-tests with df=2. Holm
correction is applied separately to MSE and MAE across the complete variant
comparisons available for each dataset/mode; incomplete variants are omitted
without imputing p-values.

| Group | Dataset/mode | Comparisons | MSE significant | MSE Holm q range | MAE significant | MAE Holm q range |
|---|---|---:|---:|---:|---:|---:|
| Decomposition | ECL-M | 1/1 | 1/1 | 0.001394–0.001394 | 1/1 | 0.012158–0.012158 |
| Decomposition | ETTh1-M | 1/1 | 1/1 | 0.028121–0.028121 | 1/1 | 0.000072–0.000072 |
| Decomposition | Traffic-M | 1/1 | 1/1 | 0.042484–0.042484 | 1/1 | 0.003769–0.003769 |
| Decomposition | ECL-MS | 4/4 | 4/4 | 0.000853–0.013925 | 4/4 | 0.002041–0.029475 |
| Decomposition | FR-MS | 4/4 | 4/4 | 0.004936–0.021021 | 4/4 | 0.030451–0.030451 |
| Residual/routing | ECL-M | 6/6 | 6/6 | 0.001263–0.005937 | 6/6 | 0.001129–0.025722 |
| Residual/routing | ETTh1-M | 6/6 | 6/6 | 0.002920–0.019665 | 6/6 | 0.000716–0.003045 |
| Residual/routing | Traffic-M | 6/6 | 6/6 | 0.000579–0.015014 | 6/6 | 0.000236–0.010483 |
| Residual/routing | ECL-MS | 6/6 | 6/6 | 0.001985–0.041204 | 6/6 | 0.010822–0.013375 |
| Residual/routing | FR-MS | 6/6 | 6/6 | 0.012326–0.036816 | 6/6 | 0.000175–0.009986 |
| XLinear | ECL-MS | 3/3 | 3/3 | 0.000493–0.001149 | 3/3 | 0.008019–0.049684 |
| XLinear | FR-MS | 3/3 | 3/3 | 0.002001–0.031550 | 3/3 | 0.016321–0.031447 |
| XLinear | NP-MS | 3/3 | 3/3 | 0.028050–0.028050 | 3/3 | 0.001304–0.007592 |

There are 50 complete comparisons in total.  The three EMA controls are evaluated only under MS, whereas the explicit decomposition ablation is evaluated under both MS and M.; the complete
`w/o Explicit Decomposition` comparisons for those three M settings are tested
and reported above.
