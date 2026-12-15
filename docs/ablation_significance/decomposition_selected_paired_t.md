# decomposition: two-sided paired t test

Each seed contributes one observation (the four-horizon mean for long-term data, or H=24 for EPF).
Holm correction is applied separately to MSE and MAE within each dataset/mode across variants.

| Dataset | Variant | ΔMSE | t | p | Holm q | ΔMAE | t | p | Holm q |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECL (MS) | Learnable EMA | -0.002294 | -8.385445 | 0.013925 | 0.013925 | -0.003230 | -5.695087 | 0.029475 | 0.029475 |
| ECL (MS) | Learnable Exogenous EMA | -0.023678 | -35.409700 | 0.000797 | 0.002390 | -0.008095 | -14.455900 | 0.004751 | 0.009502 |
| ECL (MS) | Target-Conditioned EMA | -0.012114 | -13.052359 | 0.005819 | 0.011637 | -0.014491 | -30.821615 | 0.001051 | 0.003153 |
| ECL (MS) | w/o Explicit Decomposition | -0.035516 | -68.476291 | 0.000213 | 0.000853 | -0.018233 | -44.253775 | 0.000510 | 0.002041 |
| FR (MS) | Learnable EMA | -0.007893 | -13.333511 | 0.005578 | 0.011156 | -0.003861 | -11.395563 | 0.007613 | 0.030451 |
| FR (MS) | Learnable Exogenous EMA | -0.006801 | -24.286865 | 0.001691 | 0.005073 | -0.007117 | -8.325764 | 0.014121 | 0.030451 |
| FR (MS) | Target-Conditioned EMA | -0.011653 | -6.788010 | 0.021021 | 0.021021 | -0.011832 | -8.842501 | 0.012549 | 0.030451 |
| FR (MS) | w/o Explicit Decomposition | -0.011602 | -28.441740 | 0.001234 | 0.004936 | -0.005938 | -10.669719 | 0.008670 | 0.030451 |
