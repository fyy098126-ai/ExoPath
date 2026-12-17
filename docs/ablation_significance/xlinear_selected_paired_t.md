# xlinear: two-sided paired t test

Each seed contributes one observation (the four-horizon mean for long-term data, or H=24 for EPF).
Holm correction is applied separately to MSE and MAE within each dataset/mode across variants.

| Dataset | Variant | ΔMSE | t | p | Holm q | ΔMAE | t | p | Holm q |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECL (MS) | XLinear | -0.045062 | -43.740597 | 0.000522 | 0.001045 | -0.023245 | -12.761645 | 0.006084 | 0.012169 |
| ECL (MS) | XLinear + EMA Dual Branch | -0.034249 | -41.699562 | 0.000575 | 0.001045 | -0.014609 | -19.303547 | 0.002673 | 0.008019 |
| ECL (MS) | XLinear + EC-EMA Dual Branch | -0.016117 | -77.995288 | 0.000164 | 0.000493 | -0.003476 | -4.317377 | 0.049684 | 0.049684 |
| FR (MS) | XLinear | -0.022126 | -38.699391 | 0.000667 | 0.002001 | -0.013515 | -5.505204 | 0.031447 | 0.031447 |
| FR (MS) | XLinear + EMA Dual Branch | -0.016760 | -5.495755 | 0.031550 | 0.031550 | -0.009446 | -13.502361 | 0.005440 | 0.016321 |
| FR (MS) | XLinear + EC-EMA Dual Branch | -0.019974 | -16.139209 | 0.003817 | 0.007634 | -0.009129 | -11.367203 | 0.007650 | 0.016321 |
| NP (MS) | XLinear | -0.005851 | -9.100784 | 0.011859 | 0.028050 | -0.002966 | -16.184060 | 0.003796 | 0.007592 |
| NP (MS) | XLinear + EMA Dual Branch | -0.003418 | -8.082769 | 0.014964 | 0.028050 | -0.003701 | -12.366460 | 0.006476 | 0.007592 |
| NP (MS) | XLinear + EC-EMA Dual Branch | -0.004130 | -10.269055 | 0.009350 | 0.028050 | -0.003947 | -47.955411 | 0.000435 | 0.001304 |
