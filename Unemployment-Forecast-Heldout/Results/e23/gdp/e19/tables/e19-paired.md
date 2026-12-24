### E19, TB2. Hybrid minus comparator, absolute error on common cells (negative favours the hybrid)

Two-sided 95% intervals, 2,000 draws, seed 0. They decide nothing. The hybrid was selected on folds 2012-2022: its errors there are optimistic. Folds 2008-2011 took no part in that selection; the design was chosen knowing later data and their training series are short. Pandemic targets carry no reduced weight before they are observed.

| Episode | h | Comparator | Difference | Quarter bootstrap | Economy bootstrap |
|---|---|---|---|---|---|
| Great Recession | 1 | Pooled LSTNet | -0.054 | [-0.096, -0.004] | [-0.099, -0.014] |
| Great Recession | 1 | Ridge with country seasonal effects | -0.023 | [-0.082, +0.040] | [-0.094, +0.043] |
| Great Recession | 1 | Ridge with country effects | -0.025 | [-0.083, +0.038] | [-0.096, +0.043] |
| Great Recession | 1 | Local linear | -0.078 | [-0.125, -0.029] | [-0.201, +0.000] |
| Great Recession | 1 | SARIMA regression | -0.046 | [-0.113, +0.012] | [-0.095, +0.002] |
| Great Recession | 1 | Seasonal naive | -0.736 | [-1.065, -0.424] | [-1.061, -0.514] |
| Great Recession | 1 | Persistence | -0.182 | [-0.303, -0.066] | [-0.274, -0.106] |
| Great Recession | 4 | Pooled LSTNet | +0.000 | [-0.038, +0.040] | [-0.050, +0.045] |
| Great Recession | 4 | Ridge with country seasonal effects | -0.127 | [-0.186, -0.058] | [-0.345, +0.043] |
| Great Recession | 4 | Ridge with country effects | -0.127 | [-0.186, -0.057] | [-0.345, +0.043] |
| Great Recession | 4 | Local linear | -0.303 | [-0.502, -0.104] | [-0.468, -0.152] |
| Great Recession | 4 | Seasonal naive | -0.083 | [-0.194, +0.007] | [-0.211, +0.029] |
| Great Recession | 4 | Persistence | -0.083 | [-0.194, +0.007] | [-0.211, +0.029] |
| Euro-area debt crisis | 1 | Pooled LSTNet | -0.064 | [-0.088, -0.037] | [-0.130, +0.004] |
| Euro-area debt crisis | 1 | Ridge with country seasonal effects | -0.073 | [-0.114, -0.034] | [-0.132, -0.019] |
| Euro-area debt crisis | 1 | Ridge with country effects | -0.076 | [-0.116, -0.038] | [-0.135, -0.022] |
| Euro-area debt crisis | 1 | Local linear | -0.009 | [-0.053, +0.041] | [-0.069, +0.049] |
| Euro-area debt crisis | 1 | SARIMA regression | -0.039 | [-0.104, +0.026] | [-0.103, +0.022] |
| Euro-area debt crisis | 1 | Seasonal naive | -0.672 | [-0.777, -0.562] | [-1.150, -0.317] |
| Euro-area debt crisis | 1 | Persistence | -0.232 | [-0.343, -0.143] | [-0.347, -0.122] |
| Euro-area debt crisis | 4 | Pooled LSTNet | +0.076 | [+0.028, +0.123] | [+0.005, +0.153] |
| Euro-area debt crisis | 4 | Ridge with country seasonal effects | -0.111 | [-0.225, -0.003] | [-0.215, -0.010] |
| Euro-area debt crisis | 4 | Ridge with country effects | -0.111 | [-0.225, -0.003] | [-0.215, -0.009] |
| Euro-area debt crisis | 4 | Local linear | -0.291 | [-0.408, -0.172] | [-0.528, -0.069] |
| Euro-area debt crisis | 4 | Seasonal naive | -0.263 | [-0.414, -0.109] | [-0.572, -0.013] |
| Euro-area debt crisis | 4 | Persistence | -0.263 | [-0.414, -0.109] | [-0.572, -0.013] |
| Calm 2014-2019 | 1 | Pooled LSTNet | -0.017 | [-0.038, +0.004] | [-0.044, +0.009] |
| Calm 2014-2019 | 1 | Ridge with country seasonal effects | -0.073 | [-0.096, -0.050] | [-0.124, -0.031] |
| Calm 2014-2019 | 1 | Ridge with country effects | -0.075 | [-0.099, -0.052] | [-0.128, -0.033] |
| Calm 2014-2019 | 1 | Local linear | -0.035 | [-0.062, -0.010] | [-0.068, -0.008] |
| Calm 2014-2019 | 1 | SARIMA regression | -0.023 | [-0.059, +0.010] | [-0.063, +0.012] |
| Calm 2014-2019 | 1 | Seasonal naive | -0.461 | [-0.512, -0.408] | [-0.639, -0.308] |
| Calm 2014-2019 | 1 | Persistence | -0.238 | [-0.298, -0.184] | [-0.340, -0.149] |
| Calm 2014-2019 | 4 | Pooled LSTNet | -0.029 | [-0.049, -0.008] | [-0.062, +0.000] |
| Calm 2014-2019 | 4 | Ridge with country seasonal effects | -0.208 | [-0.269, -0.152] | [-0.301, -0.127] |
| Calm 2014-2019 | 4 | Ridge with country effects | -0.208 | [-0.269, -0.152] | [-0.301, -0.127] |
| Calm 2014-2019 | 4 | Local linear | -0.348 | [-0.412, -0.289] | [-0.537, -0.195] |
| Calm 2014-2019 | 4 | Seasonal naive | -0.298 | [-0.370, -0.230] | [-0.451, -0.161] |
| Calm 2014-2019 | 4 | Persistence | -0.298 | [-0.370, -0.230] | [-0.451, -0.161] |
| Pandemic | 1 | Pooled LSTNet | -0.071 | [-0.150, +0.015] | [-0.106, -0.034] |
| Pandemic | 1 | Ridge with country seasonal effects | -0.116 | [-0.220, +0.002] | [-0.184, -0.043] |
| Pandemic | 1 | Ridge with country effects | -0.116 | [-0.220, +0.002] | [-0.185, -0.043] |
| Pandemic | 1 | Local linear | -0.040 | [-0.087, +0.006] | [-0.102, +0.015] |
| Pandemic | 1 | SARIMA regression | -0.150 | [-0.318, -0.008] | [-0.259, -0.064] |
| Pandemic | 1 | Seasonal naive | -0.659 | [-0.824, -0.450] | [-0.951, -0.417] |
| Pandemic | 1 | Persistence | -0.151 | [-0.272, -0.004] | [-0.260, -0.049] |
| Pandemic | 4 | Pooled LSTNet | -0.215 | [-0.422, -0.027] | [-0.336, -0.093] |
| Pandemic | 4 | Ridge with country seasonal effects | -0.237 | [-0.374, -0.091] | [-0.421, -0.068] |
| Pandemic | 4 | Ridge with country effects | -0.237 | [-0.374, -0.091] | [-0.422, -0.068] |
| Pandemic | 4 | Local linear | -0.203 | [-0.498, +0.097] | [-0.335, -0.080] |
| Pandemic | 4 | Seasonal naive | -0.130 | [-0.306, +0.078] | [-0.262, +0.001] |
| Pandemic | 4 | Persistence | -0.130 | [-0.306, +0.078] | [-0.262, +0.001] |
| Held-out 2023-2025 | 1 | Pooled LSTNet | -0.072 | [-0.125, -0.029] | [-0.124, -0.035] |
| Held-out 2023-2025 | 1 | Ridge with country seasonal effects | -0.053 | [-0.095, -0.016] | [-0.103, -0.014] |
| Held-out 2023-2025 | 1 | Ridge with country effects | -0.053 | [-0.095, -0.017] | [-0.103, -0.014] |
| Held-out 2023-2025 | 1 | Local linear | -0.043 | [-0.060, -0.024] | [-0.077, -0.014] |
| Held-out 2023-2025 | 1 | SARIMA regression | -0.014 | [-0.042, +0.015] | [-0.073, +0.039] |
| Held-out 2023-2025 | 1 | Seasonal naive | -0.221 | [-0.265, -0.177] | [-0.331, -0.128] |
| Held-out 2023-2025 | 1 | Persistence | -0.127 | [-0.182, -0.076] | [-0.202, -0.064] |
| Held-out 2023-2025 | 4 | Pooled LSTNet | -0.005 | [-0.036, +0.023] | [-0.045, +0.038] |
| Held-out 2023-2025 | 4 | Ridge with country seasonal effects | -0.049 | [-0.081, -0.020] | [-0.086, -0.011] |
| Held-out 2023-2025 | 4 | Ridge with country effects | -0.048 | [-0.081, -0.020] | [-0.086, -0.011] |
| Held-out 2023-2025 | 4 | Local linear | -0.165 | [-0.219, -0.112] | [-0.308, -0.047] |
| Held-out 2023-2025 | 4 | Seasonal naive | -0.045 | [-0.075, -0.012] | [-0.151, +0.046] |
| Held-out 2023-2025 | 4 | Persistence | -0.045 | [-0.075, -0.012] | [-0.151, +0.046] |
