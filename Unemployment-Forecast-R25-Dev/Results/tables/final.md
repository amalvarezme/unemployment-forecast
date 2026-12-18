## R1. Pandemic rule for the declared hybrid (folds 2021 and 2022)

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| fold 2021: downweight - full weight | 1 | 107 | -0.018 | [-0.023, -0.009] | [-0.035, -0.001] |
| fold 2021: downweight - exclude 2020-21 | 1 | 107 | +0.004 | [-0.010, +0.017] | [-0.017, +0.026] |
| fold 2021: downweight - full weight | 4 | 91 | +0.009 | [-0.081, +0.141] | [-0.044, +0.062] |
| fold 2021: downweight - exclude 2020-21 | 4 | 91 | -0.068 | [-0.251, +0.061] | [-0.190, +0.033] |
| fold 2022: downweight - full weight | 1 | 109 | +0.001 | [-0.032, +0.034] | [-0.027, +0.025] |
| fold 2022: downweight - exclude 2020-21 | 1 | 109 | +0.011 | [-0.064, +0.062] | [-0.019, +0.042] |
| fold 2022: downweight - full weight | 4 | 100 | +0.072 | [-0.046, +0.190] | [-0.020, +0.175] |
| fold 2022: downweight - exclude 2020-21 | 4 | 100 | -0.255 | [-0.811, +0.301] | [-0.476, -0.047] |

## R1. Mean absolute error of the declared hybrid (without 2020-21 folds)

| h1 | h2 | h3 | h4 |
|---|---|---|---|
| 0.428 | 0.585 | 0.659 | 0.687 |

## R3. Seasonal start: data start (declared) - zero start (without 2020-21 folds)

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| data start - zero start | 1 | 978 | -0.001 | [-0.012, +0.011] | [-0.011, +0.010] |
| data start - zero start | 2 | 978 | +0.020 | [-0.001, +0.043] | [+0.004, +0.037] |
| data start - zero start | 3 | 958 | +0.017 | [-0.015, +0.049] | [-0.007, +0.043] |
| data start - zero start | 4 | 958 | +0.015 | [-0.027, +0.054] | [-0.014, +0.048] |

One quarter, by economy (sorted by seasonal amplitude, fold 2022):

| economy | amplitude (pp) | data start - zero start |
|---|---|---|
| FIN | 1.89 | +0.004 |
| COL | 1.83 | -0.056 |
| TUR | 1.63 | -0.057 |
| PER | 1.47 | -0.033 |
| SRB | 1.16 | -0.058 |
| CYP | 1.08 | +0.063 |
| ITA | 1.04 | +0.034 |
| SWE | 1.01 | -0.014 |
| GRC | 1.00 | -0.025 |
| MNE | 0.98 | +0.046 |
| ROU | 0.97 | +0.023 |
| LTU | 0.97 | -0.030 |
| POL | 0.82 | +0.006 |
| SVN | 0.62 | -0.005 |
| CHE | 0.56 | +0.005 |
| NLD | 0.53 | +0.009 |
| MKD | 0.52 | +0.026 |
| AUT | 0.52 | -0.010 |
| PRT | 0.52 | +0.011 |
| CHL | 0.51 | +0.020 |
| URY | 0.49 | -0.014 |
| DEU | 0.48 | -0.012 |
| BEL | 0.47 | +0.014 |
| NOR | 0.47 | +0.009 |
| HUN | 0.45 | +0.026 |
| MEX | 0.44 | +0.003 |
| CZE | 0.35 | -0.016 |
| DOM | 0.21 | -0.013 |

Spearman(amplitude, data start - zero start) = -0.22 over 28 economies.

The 5 largest amplitudes (FIN, COL, TUR, PER, SRB), data start - zero start:

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| 5 most seasonal | 1 | 168 | -0.039 | [-0.078, -0.000] | [-0.057, -0.015] |
| 5 most seasonal | 2 | 168 | -0.023 | [-0.075, +0.027] | [-0.060, +0.008] |
| 5 most seasonal | 3 | 160 | -0.033 | [-0.078, +0.009] | [-0.088, +0.006] |
| 5 most seasonal | 4 | 160 | -0.013 | [-0.092, +0.058] | [-0.064, +0.026] |

The 8 largest amplitudes (FIN, COL, TUR, PER, SRB, CYP, ITA, SWE), data start - zero start:

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| 8 most seasonal | 1 | 276 | -0.013 | [-0.035, +0.011] | [-0.042, +0.019] |
| 8 most seasonal | 2 | 276 | +0.006 | [-0.030, +0.044] | [-0.030, +0.043] |
| 8 most seasonal | 3 | 268 | +0.005 | [-0.035, +0.043] | [-0.046, +0.063] |
| 8 most seasonal | 4 | 268 | +0.007 | [-0.054, +0.062] | [-0.040, +0.059] |

## R4. Stability of the learned seasonal profiles

- data start: lowest seed-pair correlation per fold 2012-2022: 0.984, 0.997, 0.991, 0.996, 0.993, 0.993, 0.998, 0.996, 0.961, 0.989, 0.997 (minimum 0.961)
- zero start: lowest seed-pair correlation per fold 2012-2022: 0.935, 0.952, 0.974, 0.992, 0.987, 0.994, 0.994, 0.994, 0.993, 0.986, 0.899 (minimum 0.899)
- across seeds (fold 2022): mean correlation 0.998 (pairs 0.998, 0.998, 0.997)
- trained through 2019 (fold 2020) vs through 2022: correlation 0.995

## R2. H8 contrasts with both bootstraps (without 2020-21 folds)

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| local linear, per country | 1 | 948 | -0.002 | [-0.024, +0.020] | [-0.030, +0.021] |
| local linear, per country | 2 | 952 | -0.041 | [-0.081, -0.003] | [-0.101, +0.002] |
| local linear, per country | 3 | 932 | -0.103 | [-0.161, -0.049] | [-0.180, -0.041] |
| local linear, per country | 4 | 938 | -0.258 | [-0.332, -0.186] | [-0.390, -0.150] |
| SARIMA regression, per country (h=1) | 1 | 902 | -0.008 | [-0.045, +0.027] | [-0.036, +0.018] |
| pooled ridge | 1 | 978 | -0.037 | [-0.064, -0.010] | [-0.091, +0.007] |
| pooled ridge | 2 | 978 | -0.024 | [-0.061, +0.014] | [-0.068, +0.018] |
| pooled ridge | 3 | 958 | -0.097 | [-0.143, -0.053] | [-0.157, -0.040] |
| pooled ridge | 4 | 958 | -0.170 | [-0.255, -0.094] | [-0.247, -0.098] |
| pooled ridge + country seasonal effects | 1 | 978 | -0.035 | [-0.061, -0.008] | [-0.087, +0.008] |
| pooled ridge + country seasonal effects | 2 | 978 | -0.022 | [-0.059, +0.015] | [-0.066, +0.019] |
| pooled ridge + country seasonal effects | 3 | 958 | -0.095 | [-0.141, -0.052] | [-0.155, -0.039] |
| pooled ridge + country seasonal effects | 4 | 958 | -0.170 | [-0.255, -0.094] | [-0.247, -0.098] |
| LSTNet (pooled) | 1 | 978 | -0.025 | [-0.046, -0.004] | [-0.050, -0.003] |
| LSTNet (pooled) | 2 | 978 | +0.010 | [-0.012, +0.032] | [-0.018, +0.034] |
| LSTNet (pooled) | 3 | 958 | +0.032 | [+0.004, +0.064] | [-0.002, +0.066] |
| LSTNet (pooled) | 4 | 958 | +0.026 | [-0.024, +0.072] | [-0.007, +0.066] |
| init | 1 | 978 | +0.019 | [-0.000, +0.036] | [+0.001, +0.041] |
| init | 2 | 978 | +0.024 | [-0.007, +0.053] | [-0.004, +0.057] |
| init | 3 | 958 | -0.027 | [-0.085, +0.028] | [-0.069, +0.019] |
| init | 4 | 958 | -0.104 | [-0.171, -0.038] | [-0.183, -0.037] |

## R8. Group-out: declared hybrid without the group's training targets - persistence

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| Balkans out - persistence | 1 | 99 | +0.041 | [-0.130, +0.218] | [-0.086, +0.155] |
| Balkans out - trained with it | 1 | 99 | +0.151 | [+0.016, +0.275] | [-0.018, +0.265] |
| Balkans out - persistence | 4 | 100 | +0.525 | [+0.163, +0.913] | [-0.381, +1.810] |
| Balkans out - trained with it | 4 | 100 | +0.925 | [+0.691, +1.187] | [+0.206, +1.639] |
| Europe out - persistence | 1 | 682 | +0.171 | [+0.122, +0.222] | [+0.139, +0.204] |
| Europe out - trained with it | 1 | 682 | +0.344 | [+0.271, +0.420] | [+0.263, +0.431] |
| Europe out - persistence | 4 | 676 | +0.347 | [+0.134, +0.572] | [+0.185, +0.508] |
| Europe out - trained with it | 4 | 676 | +0.615 | [+0.394, +0.855] | [+0.474, +0.753] |
| Other Latin America out - persistence | 1 | 56 | +0.040 | [-0.002, +0.081] | [+0.030, +0.055] |
| Other Latin America out - trained with it | 1 | 56 | +0.014 | [-0.067, +0.094] | [+0.009, +0.021] |
| Other Latin America out - persistence | 4 | 50 | +0.015 | [-0.118, +0.134] | [-0.045, +0.070] |
| Other Latin America out - trained with it | 4 | 50 | +0.170 | [+0.061, +0.290] | [+0.028, +0.302] |
| Pacific Alliance out - persistence | 1 | 141 | +0.125 | [+0.062, +0.186] | [+0.092, +0.156] |
| Pacific Alliance out - trained with it | 1 | 141 | +0.495 | [+0.392, +0.585] | [+0.107, +0.888] |
| Pacific Alliance out - persistence | 4 | 132 | +0.871 | [+0.785, +0.952] | [+0.372, +1.320] |
| Pacific Alliance out - trained with it | 4 | 132 | +0.842 | [+0.750, +0.934] | [+0.266, +1.347] |
