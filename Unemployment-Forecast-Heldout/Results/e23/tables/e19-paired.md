## With GDP growth

### E19, TB2. Hybrid minus comparator, absolute error on common cells (negative favours the hybrid)

Two-sided 95% intervals, 2,000 draws, seed 0. They decide nothing. The hybrid was selected on folds 2012-2022: its errors there are optimistic. Folds 2008-2011 took no part in that selection; the design was chosen knowing later data and their training series are short. Pandemic targets carry no reduced weight before they are observed.

| Episode | h | Comparator | Difference | Quarter bootstrap | Economy bootstrap |
|---|---|---|---|---|---|
| Great Recession | 1 | Pooled LSTNet with GDP | -0.054 | [-0.096, -0.004] | [-0.099, -0.014] |
| Great Recession | 1 | Ridge with country seasonal effects with GDP | -0.023 | [-0.082, +0.040] | [-0.094, +0.043] |
| Great Recession | 1 | Ridge with country effects with GDP | -0.025 | [-0.083, +0.038] | [-0.096, +0.043] |
| Great Recession | 1 | Local linear | -0.078 | [-0.125, -0.029] | [-0.201, +0.000] |
| Great Recession | 1 | SARIMA regression | -0.046 | [-0.113, +0.012] | [-0.095, +0.002] |
| Great Recession | 1 | Seasonal naive | -0.736 | [-1.065, -0.424] | [-1.061, -0.514] |
| Great Recession | 1 | Persistence | -0.182 | [-0.303, -0.066] | [-0.274, -0.106] |
| Great Recession | 4 | Pooled LSTNet with GDP | +0.000 | [-0.038, +0.040] | [-0.050, +0.045] |
| Great Recession | 4 | Ridge with country seasonal effects with GDP | -0.127 | [-0.186, -0.058] | [-0.345, +0.043] |
| Great Recession | 4 | Ridge with country effects with GDP | -0.127 | [-0.186, -0.057] | [-0.345, +0.043] |
| Great Recession | 4 | Local linear | -0.303 | [-0.502, -0.104] | [-0.468, -0.152] |
| Great Recession | 4 | Seasonal naive | -0.083 | [-0.194, +0.007] | [-0.211, +0.029] |
| Great Recession | 4 | Persistence | -0.083 | [-0.194, +0.007] | [-0.211, +0.029] |
| Euro-area debt crisis | 1 | Pooled LSTNet with GDP | -0.064 | [-0.088, -0.037] | [-0.130, +0.004] |
| Euro-area debt crisis | 1 | Ridge with country seasonal effects with GDP | -0.073 | [-0.114, -0.034] | [-0.132, -0.019] |
| Euro-area debt crisis | 1 | Ridge with country effects with GDP | -0.076 | [-0.116, -0.038] | [-0.135, -0.022] |
| Euro-area debt crisis | 1 | Local linear | -0.009 | [-0.053, +0.041] | [-0.069, +0.049] |
| Euro-area debt crisis | 1 | SARIMA regression | -0.039 | [-0.104, +0.026] | [-0.103, +0.022] |
| Euro-area debt crisis | 1 | Seasonal naive | -0.672 | [-0.777, -0.562] | [-1.150, -0.317] |
| Euro-area debt crisis | 1 | Persistence | -0.232 | [-0.343, -0.143] | [-0.347, -0.122] |
| Euro-area debt crisis | 4 | Pooled LSTNet with GDP | +0.076 | [+0.028, +0.123] | [+0.005, +0.153] |
| Euro-area debt crisis | 4 | Ridge with country seasonal effects with GDP | -0.111 | [-0.225, -0.003] | [-0.215, -0.010] |
| Euro-area debt crisis | 4 | Ridge with country effects with GDP | -0.111 | [-0.225, -0.003] | [-0.215, -0.009] |
| Euro-area debt crisis | 4 | Local linear | -0.291 | [-0.408, -0.172] | [-0.528, -0.069] |
| Euro-area debt crisis | 4 | Seasonal naive | -0.263 | [-0.414, -0.109] | [-0.572, -0.013] |
| Euro-area debt crisis | 4 | Persistence | -0.263 | [-0.414, -0.109] | [-0.572, -0.013] |
| Calm 2014-2019 | 1 | Pooled LSTNet with GDP | -0.017 | [-0.038, +0.004] | [-0.044, +0.009] |
| Calm 2014-2019 | 1 | Ridge with country seasonal effects with GDP | -0.073 | [-0.096, -0.050] | [-0.124, -0.031] |
| Calm 2014-2019 | 1 | Ridge with country effects with GDP | -0.075 | [-0.099, -0.052] | [-0.128, -0.033] |
| Calm 2014-2019 | 1 | Local linear | -0.035 | [-0.062, -0.010] | [-0.068, -0.008] |
| Calm 2014-2019 | 1 | SARIMA regression | -0.023 | [-0.059, +0.010] | [-0.063, +0.012] |
| Calm 2014-2019 | 1 | Seasonal naive | -0.461 | [-0.512, -0.408] | [-0.639, -0.308] |
| Calm 2014-2019 | 1 | Persistence | -0.238 | [-0.298, -0.184] | [-0.340, -0.149] |
| Calm 2014-2019 | 4 | Pooled LSTNet with GDP | -0.029 | [-0.049, -0.008] | [-0.062, +0.000] |
| Calm 2014-2019 | 4 | Ridge with country seasonal effects with GDP | -0.208 | [-0.269, -0.152] | [-0.301, -0.127] |
| Calm 2014-2019 | 4 | Ridge with country effects with GDP | -0.208 | [-0.269, -0.152] | [-0.301, -0.127] |
| Calm 2014-2019 | 4 | Local linear | -0.348 | [-0.412, -0.289] | [-0.537, -0.195] |
| Calm 2014-2019 | 4 | Seasonal naive | -0.298 | [-0.370, -0.230] | [-0.451, -0.161] |
| Calm 2014-2019 | 4 | Persistence | -0.298 | [-0.370, -0.230] | [-0.451, -0.161] |
| Pandemic | 1 | Pooled LSTNet with GDP | -0.071 | [-0.150, +0.015] | [-0.106, -0.034] |
| Pandemic | 1 | Ridge with country seasonal effects with GDP | -0.116 | [-0.220, +0.002] | [-0.184, -0.043] |
| Pandemic | 1 | Ridge with country effects with GDP | -0.116 | [-0.220, +0.002] | [-0.185, -0.043] |
| Pandemic | 1 | Local linear | -0.040 | [-0.087, +0.006] | [-0.102, +0.015] |
| Pandemic | 1 | SARIMA regression | -0.150 | [-0.318, -0.008] | [-0.259, -0.064] |
| Pandemic | 1 | Seasonal naive | -0.659 | [-0.824, -0.450] | [-0.951, -0.417] |
| Pandemic | 1 | Persistence | -0.151 | [-0.272, -0.004] | [-0.260, -0.049] |
| Pandemic | 4 | Pooled LSTNet with GDP | -0.215 | [-0.422, -0.027] | [-0.336, -0.093] |
| Pandemic | 4 | Ridge with country seasonal effects with GDP | -0.237 | [-0.374, -0.091] | [-0.421, -0.068] |
| Pandemic | 4 | Ridge with country effects with GDP | -0.237 | [-0.374, -0.091] | [-0.422, -0.068] |
| Pandemic | 4 | Local linear | -0.203 | [-0.498, +0.097] | [-0.335, -0.080] |
| Pandemic | 4 | Seasonal naive | -0.130 | [-0.306, +0.078] | [-0.262, +0.001] |
| Pandemic | 4 | Persistence | -0.130 | [-0.306, +0.078] | [-0.262, +0.001] |
| Held-out 2023-2025 | 1 | Pooled LSTNet with GDP | -0.072 | [-0.125, -0.029] | [-0.124, -0.035] |
| Held-out 2023-2025 | 1 | Ridge with country seasonal effects with GDP | -0.053 | [-0.095, -0.016] | [-0.103, -0.014] |
| Held-out 2023-2025 | 1 | Ridge with country effects with GDP | -0.053 | [-0.095, -0.017] | [-0.103, -0.014] |
| Held-out 2023-2025 | 1 | Local linear | -0.043 | [-0.060, -0.024] | [-0.077, -0.014] |
| Held-out 2023-2025 | 1 | SARIMA regression | -0.014 | [-0.042, +0.015] | [-0.073, +0.039] |
| Held-out 2023-2025 | 1 | Seasonal naive | -0.221 | [-0.265, -0.177] | [-0.331, -0.128] |
| Held-out 2023-2025 | 1 | Persistence | -0.127 | [-0.182, -0.076] | [-0.202, -0.064] |
| Held-out 2023-2025 | 4 | Pooled LSTNet with GDP | -0.005 | [-0.036, +0.023] | [-0.045, +0.038] |
| Held-out 2023-2025 | 4 | Ridge with country seasonal effects with GDP | -0.049 | [-0.081, -0.020] | [-0.086, -0.011] |
| Held-out 2023-2025 | 4 | Ridge with country effects with GDP | -0.048 | [-0.081, -0.020] | [-0.086, -0.011] |
| Held-out 2023-2025 | 4 | Local linear | -0.165 | [-0.219, -0.112] | [-0.308, -0.047] |
| Held-out 2023-2025 | 4 | Seasonal naive | -0.045 | [-0.075, -0.012] | [-0.151, +0.046] |
| Held-out 2023-2025 | 4 | Persistence | -0.045 | [-0.075, -0.012] | [-0.151, +0.046] |

## Without GDP growth (on record)

### E19, TB2. Hybrid minus comparator, absolute error on common cells (negative favours the hybrid)

Two-sided 95% intervals, 2,000 draws, seed 0. They decide nothing. The hybrid was selected on folds 2012-2022: its errors there are optimistic. Folds 2008-2011 took no part in that selection; the design was chosen knowing later data and their training series are short. Pandemic targets carry no reduced weight before they are observed.

| Episode | h | Comparator | Difference | Quarter bootstrap | Economy bootstrap |
|---|---|---|---|---|---|
| Great Recession | 1 | Pooled LSTNet | -0.113 | [-0.178, -0.045] | [-0.170, -0.066] |
| Great Recession | 1 | Ridge with country seasonal effects | -0.090 | [-0.133, -0.042] | [-0.159, -0.035] |
| Great Recession | 1 | Ridge with country effects | -0.091 | [-0.134, -0.043] | [-0.161, -0.036] |
| Great Recession | 1 | Local linear | -0.074 | [-0.118, -0.033] | [-0.190, +0.006] |
| Great Recession | 1 | SARIMA regression | -0.041 | [-0.104, +0.024] | [-0.090, +0.006] |
| Great Recession | 1 | Seasonal naive | -0.732 | [-1.019, -0.456] | [-1.053, -0.520] |
| Great Recession | 1 | Persistence | -0.178 | [-0.319, -0.048] | [-0.273, -0.099] |
| Great Recession | 4 | Pooled LSTNet | -0.060 | [-0.081, -0.041] | [-0.110, -0.010] |
| Great Recession | 4 | Ridge with country seasonal effects | -0.243 | [-0.266, -0.207] | [-0.427, -0.090] |
| Great Recession | 4 | Ridge with country effects | -0.243 | [-0.266, -0.207] | [-0.428, -0.090] |
| Great Recession | 4 | Local linear | -0.380 | [-0.583, -0.193] | [-0.543, -0.233] |
| Great Recession | 4 | Seasonal naive | -0.161 | [-0.272, -0.067] | [-0.265, -0.071] |
| Great Recession | 4 | Persistence | -0.161 | [-0.272, -0.067] | [-0.265, -0.071] |
| Euro-area debt crisis | 1 | Pooled LSTNet | -0.063 | [-0.107, -0.020] | [-0.120, -0.005] |
| Euro-area debt crisis | 1 | Ridge with country seasonal effects | -0.076 | [-0.119, -0.040] | [-0.139, -0.018] |
| Euro-area debt crisis | 1 | Ridge with country effects | -0.079 | [-0.123, -0.043] | [-0.142, -0.021] |
| Euro-area debt crisis | 1 | Local linear | +0.016 | [-0.031, +0.064] | [-0.037, +0.073] |
| Euro-area debt crisis | 1 | SARIMA regression | -0.015 | [-0.094, +0.062] | [-0.082, +0.058] |
| Euro-area debt crisis | 1 | Seasonal naive | -0.647 | [-0.753, -0.545] | [-1.111, -0.290] |
| Euro-area debt crisis | 1 | Persistence | -0.207 | [-0.318, -0.116] | [-0.321, -0.095] |
| Euro-area debt crisis | 4 | Pooled LSTNet | +0.063 | [+0.028, +0.096] | [-0.033, +0.157] |
| Euro-area debt crisis | 4 | Ridge with country seasonal effects | -0.190 | [-0.310, -0.063] | [-0.311, -0.061] |
| Euro-area debt crisis | 4 | Ridge with country effects | -0.190 | [-0.310, -0.063] | [-0.312, -0.062] |
| Euro-area debt crisis | 4 | Local linear | -0.262 | [-0.376, -0.136] | [-0.490, -0.049] |
| Euro-area debt crisis | 4 | Seasonal naive | -0.233 | [-0.375, -0.080] | [-0.530, +0.016] |
| Euro-area debt crisis | 4 | Persistence | -0.233 | [-0.375, -0.080] | [-0.530, +0.016] |
| Calm 2014-2019 | 1 | Pooled LSTNet | +0.005 | [-0.018, +0.028] | [-0.020, +0.028] |
| Calm 2014-2019 | 1 | Ridge with country seasonal effects | -0.059 | [-0.087, -0.030] | [-0.115, -0.016] |
| Calm 2014-2019 | 1 | Ridge with country effects | -0.062 | [-0.091, -0.033] | [-0.119, -0.018] |
| Calm 2014-2019 | 1 | Local linear | -0.017 | [-0.046, +0.011] | [-0.048, +0.009] |
| Calm 2014-2019 | 1 | SARIMA regression | -0.005 | [-0.045, +0.034] | [-0.042, +0.027] |
| Calm 2014-2019 | 1 | Seasonal naive | -0.443 | [-0.491, -0.390] | [-0.614, -0.296] |
| Calm 2014-2019 | 1 | Persistence | -0.220 | [-0.282, -0.162] | [-0.325, -0.131] |
| Calm 2014-2019 | 4 | Pooled LSTNet | +0.001 | [-0.024, +0.025] | [-0.039, +0.041] |
| Calm 2014-2019 | 4 | Ridge with country seasonal effects | -0.196 | [-0.253, -0.138] | [-0.294, -0.105] |
| Calm 2014-2019 | 4 | Ridge with country effects | -0.196 | [-0.253, -0.138] | [-0.294, -0.105] |
| Calm 2014-2019 | 4 | Local linear | -0.319 | [-0.385, -0.258] | [-0.503, -0.169] |
| Calm 2014-2019 | 4 | Seasonal naive | -0.269 | [-0.339, -0.202] | [-0.419, -0.139] |
| Calm 2014-2019 | 4 | Persistence | -0.269 | [-0.339, -0.202] | [-0.419, -0.139] |
| Pandemic | 1 | Pooled LSTNet | -0.086 | [-0.179, +0.001] | [-0.145, -0.029] |
| Pandemic | 1 | Ridge with country seasonal effects | -0.090 | [-0.194, +0.015] | [-0.163, -0.017] |
| Pandemic | 1 | Ridge with country effects | -0.091 | [-0.194, +0.015] | [-0.163, -0.016] |
| Pandemic | 1 | Local linear | -0.019 | [-0.063, +0.026] | [-0.049, +0.009] |
| Pandemic | 1 | SARIMA regression | -0.130 | [-0.290, +0.003] | [-0.196, -0.077] |
| Pandemic | 1 | Seasonal naive | -0.639 | [-0.795, -0.455] | [-0.934, -0.407] |
| Pandemic | 1 | Persistence | -0.131 | [-0.244, -0.010] | [-0.227, -0.041] |
| Pandemic | 4 | Pooled LSTNet | -0.085 | [-0.143, -0.027] | [-0.132, -0.035] |
| Pandemic | 4 | Ridge with country seasonal effects | -0.094 | [-0.148, -0.039] | [-0.181, -0.010] |
| Pandemic | 4 | Ridge with country effects | -0.094 | [-0.148, -0.039] | [-0.181, -0.010] |
| Pandemic | 4 | Local linear | -0.105 | [-0.310, +0.098] | [-0.235, +0.024] |
| Pandemic | 4 | Seasonal naive | -0.031 | [-0.141, +0.087] | [-0.106, +0.043] |
| Pandemic | 4 | Persistence | -0.031 | [-0.141, +0.087] | [-0.106, +0.043] |
| Held-out 2023-2025 | 1 | Pooled LSTNet | -0.085 | [-0.132, -0.043] | [-0.134, -0.047] |
| Held-out 2023-2025 | 1 | Ridge with country seasonal effects | -0.044 | [-0.089, -0.001] | [-0.091, -0.008] |
| Held-out 2023-2025 | 1 | Ridge with country effects | -0.044 | [-0.089, -0.002] | [-0.092, -0.008] |
| Held-out 2023-2025 | 1 | Local linear | -0.038 | [-0.058, -0.017] | [-0.065, -0.013] |
| Held-out 2023-2025 | 1 | SARIMA regression | -0.009 | [-0.043, +0.023] | [-0.063, +0.037] |
| Held-out 2023-2025 | 1 | Seasonal naive | -0.216 | [-0.263, -0.169] | [-0.320, -0.128] |
| Held-out 2023-2025 | 1 | Persistence | -0.123 | [-0.174, -0.073] | [-0.197, -0.063] |
| Held-out 2023-2025 | 4 | Pooled LSTNet | +0.002 | [-0.026, +0.031] | [-0.039, +0.044] |
| Held-out 2023-2025 | 4 | Ridge with country seasonal effects | -0.049 | [-0.090, -0.014] | [-0.095, -0.002] |
| Held-out 2023-2025 | 4 | Ridge with country effects | -0.048 | [-0.090, -0.014] | [-0.095, -0.002] |
| Held-out 2023-2025 | 4 | Local linear | -0.174 | [-0.215, -0.134] | [-0.311, -0.061] |
| Held-out 2023-2025 | 4 | Seasonal naive | -0.054 | [-0.093, -0.017] | [-0.158, +0.032] |
| Held-out 2023-2025 | 4 | Persistence | -0.054 | [-0.093, -0.017] | [-0.158, +0.032] |
