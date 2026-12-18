# Checks owed by the r20 review

## C1. Panel size (origins up to 2022)

2245 windows, 8523 target cells, 28 economies.

## C2. The highway inside each core (architecture factorial, without 2020-21)

| contrast | h | n | difference | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|---|---|---|
| LSTNet core: highway - ridge | 1 | 978 | +0.000 | [-0.021, +0.021] | [-0.016, +0.020] |
| LSTNet core: highway - ridge | 2 | 978 | -0.009 | [-0.037, +0.018] | [-0.038, +0.021] |
| LSTNet core: highway - ridge | 3 | 958 | -0.044 | [-0.082, -0.008] | [-0.083, -0.003] |
| LSTNet core: highway - ridge | 4 | 958 | -0.108 | [-0.154, -0.063] | [-0.172, -0.048] |
| attention: highway - ridge | 1 | 978 | +0.027 | [+0.010, +0.044] | [+0.007, +0.049] |
| attention: highway - ridge | 2 | 978 | +0.043 | [+0.014, +0.074] | [+0.008, +0.083] |
| attention: highway - ridge | 3 | 958 | +0.009 | [-0.041, +0.059] | [-0.032, +0.046] |
| attention: highway - ridge | 4 | 958 | -0.063 | [-0.121, -0.003] | [-0.125, -0.006] |

## C3. Declared hybrid, two error summaries (Results/final, without 2020-21)

| h | mean over seeds of the absolute error | absolute error of the seed-mean forecast |
|---|---|---|
| 1 | 0.428 | 0.412 |
| 2 | 0.585 | 0.554 |
| 3 | 0.659 | 0.616 |
| 4 | 0.687 | 0.632 |

## C6. H9 five-economy contrast at one quarter over bootstrap seeds (FIN, COL, TUR, PER, SRB; n = 168)

Mean difference, data start minus zero start: -0.039.

| bootstrap seed | 95% quarter bootstrap | 95% country bootstrap |
|---|---|---|
| 0 | [-0.078, -0.000] | [-0.057, -0.015] |
| 1 | [-0.077, +0.000] | [-0.057, -0.015] |
| 2 | [-0.079, +0.002] | [-0.057, -0.015] |
| 3 | [-0.078, +0.001] | [-0.057, -0.015] |
| 4 | [-0.079, +0.002] | [-0.057, -0.015] |
| 5 | [-0.078, -0.001] | [-0.057, -0.015] |
| 6 | [-0.079, -0.003] | [-0.057, -0.015] |
| 7 | [-0.076, +0.003] | [-0.057, -0.015] |

## C7. Seasonal amplitudes of fold 2022 by seed (percentage points)

| economy | data start 801 | data start 802 | data start 803 | zero start 801 | zero start 802 | zero start 803 |
|---|---|---|---|---|---|---|
| FIN | 1.87 | 1.86 | 1.94 | 0.64 | 0.62 | 1.30 |
| COL | 1.82 | 1.81 | 1.86 | 0.67 | 0.64 | 1.70 |
| TUR | 1.63 | 1.61 | 1.64 | 0.62 | 0.60 | 1.40 |
| PER | 1.46 | 1.47 | 1.48 | 0.66 | 0.63 | 1.42 |
| SRB | 1.14 | 1.19 | 1.14 | 0.67 | 0.64 | 1.15 |

- data start: lowest seed-pair correlation 0.997 (seeds 802 and 803)

- zero start: lowest seed-pair correlation 0.899 (seeds 802 and 803)

## C4. Phase planes under three treatments of the season (2000-2022)

Steps are quarters except for calendar-year means (one step = one year). R = -(A + A')/2.

| plane | treatment | economies | pairs | eigenvalues of A | rotation w | damping | eigenvalues of R | R PSD share (500 draws) | 95% interval of min eig R | economies rotating with w |
|---|---|---|---|---|---|---|---|---|---|---|
| LTU plane (u, long-term share) | moving average | 26 | 1750 | -0.042 ± 0.089i | +0.110 | +0.042 | -0.024, +0.107 | 0.01 | [-0.041, -0.006] | 24/26 |
| LTU plane (u, long-term share) | calendar-year means | 25 | 407 | -0.335 ± 0.231i | +0.337 | +0.335 | +0.090, +0.581 | 0.97 | [-0.000, +0.173] | 23/25 |
| LTU plane (u, long-term share) | quarterly, quarter-of-year means removed | 26 | 1890 | -0.148 ± 0.020i | +0.112 | +0.148 | +0.038, +0.258 | 1.00 | [+0.009, +0.068] | 24/26 |
| Beveridge (u, vacancies) | moving average | 19 | 1075 | -0.022 ± 0.045i | +0.080 | +0.022 | -0.044, +0.088 | 0.02 | [-0.087, -0.001] | 14/19 |
| Beveridge (u, vacancies) | calendar-year means | 19 | 261 | -0.281 ± 0.109i | +0.219 | +0.281 | +0.091, +0.472 | 0.85 | [-0.071, +0.205] | 11/19 |
| Beveridge (u, vacancies) | quarterly, quarter-of-year means removed | 19 | 1153 | -0.161, -0.071 | +0.063 | +0.116 | +0.038, +0.194 | 0.96 | [-0.004, +0.063] | 12/19 |
| Goodwin (employment rate, wage share) | moving average | 21 | 1580 | -0.023 ± 0.068i | +0.068 | +0.023 | +0.019, +0.028 | 0.98 | [+0.001, +0.026] | 21/21 |
| Goodwin (employment rate, wage share) | calendar-year means | 21 | 379 | -0.237 ± 0.201i | +0.203 | +0.237 | +0.206, +0.268 | 1.00 | [+0.118, +0.269] | 21/21 |
| Goodwin (employment rate, wage share) | quarterly, quarter-of-year means removed | 21 | 1671 | -0.101, -0.222 | +0.068 | +0.161 | +0.070, +0.253 | 1.00 | [+0.039, +0.102] | 18/21 |
| Informality (u, informal employment share) | moving average | 6 | 208 | -0.054 ± 0.075i | +0.082 | +0.054 | +0.020, +0.088 | 0.77 | [-0.030, +0.069] | 6/6 |
| Informality (u, informal employment share) | calendar-year means | 5 | 41 | -0.367 ± 0.154i | +0.211 | +0.367 | +0.223, +0.512 | 0.93 | [-0.141, +0.572] | 5/5 |
| Informality (u, informal employment share) | quarterly, quarter-of-year means removed | 6 | 245 | -0.219, -0.098 | +0.033 | +0.158 | +0.089, +0.227 | 1.00 | [+0.025, +0.189] | 6/6 |

## C5. Slutsky-Yule surrogates for the moving-average planes (500 draws)

Within each economy the second series is shifted cyclically against the first by at least eight quarters.

| plane | observed rotation w | surrogate w, 95% range | share of surrogates with abs(w) >= observed | observed damping | surrogate damping, 95% range |
|---|---|---|---|---|---|
| LTU plane (u, long-term share) | +0.110 | [-0.031, +0.003] | 0.000 | +0.042 | [+0.052, +0.057] |
| Beveridge (u, vacancies) | +0.080 | [-0.017, +0.029] | 0.000 | +0.022 | [+0.065, +0.073] |
| Goodwin (employment rate, wage share) | +0.068 | [-0.026, +0.009] | 0.000 | +0.023 | [+0.039, +0.042] |
| Informality (u, informal employment share) | +0.082 | [-0.082, +0.019] | 0.026 | +0.054 | [+0.077, +0.126] |

