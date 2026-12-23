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
| Calm 2014-2019 | 1 | Pooled LSTNet | +0.001 | [-0.024, +0.025] | [-0.023, +0.023] |
| Calm 2014-2019 | 1 | Ridge with country seasonal effects | -0.061 | [-0.087, -0.033] | [-0.117, -0.018] |
| Calm 2014-2019 | 1 | Ridge with country effects | -0.064 | [-0.091, -0.035] | [-0.121, -0.020] |
| Calm 2014-2019 | 1 | Local linear | -0.028 | [-0.055, -0.001] | [-0.061, +0.000] |
| Calm 2014-2019 | 1 | SARIMA regression | -0.009 | [-0.050, +0.031] | [-0.045, +0.023] |
| Calm 2014-2019 | 1 | Seasonal naive | -0.453 | [-0.501, -0.401] | [-0.621, -0.307] |
| Calm 2014-2019 | 1 | Persistence | -0.223 | [-0.286, -0.165] | [-0.327, -0.134] |
| Calm 2014-2019 | 4 | Pooled LSTNet | +0.001 | [-0.024, +0.025] | [-0.039, +0.041] |
| Calm 2014-2019 | 4 | Ridge with country seasonal effects | -0.196 | [-0.253, -0.138] | [-0.294, -0.105] |
| Calm 2014-2019 | 4 | Ridge with country effects | -0.196 | [-0.253, -0.138] | [-0.294, -0.105] |
| Calm 2014-2019 | 4 | Local linear | -0.317 | [-0.382, -0.255] | [-0.498, -0.169] |
| Calm 2014-2019 | 4 | Seasonal naive | -0.269 | [-0.339, -0.202] | [-0.419, -0.139] |
| Calm 2014-2019 | 4 | Persistence | -0.269 | [-0.339, -0.202] | [-0.419, -0.139] |
| Pandemic | 1 | Pooled LSTNet | -0.086 | [-0.179, +0.001] | [-0.145, -0.029] |
| Pandemic | 1 | Ridge with country seasonal effects | -0.090 | [-0.194, +0.015] | [-0.163, -0.017] |
| Pandemic | 1 | Ridge with country effects | -0.091 | [-0.194, +0.015] | [-0.163, -0.016] |
| Pandemic | 1 | Local linear | -0.020 | [-0.065, +0.027] | [-0.050, +0.008] |
| Pandemic | 1 | SARIMA regression | -0.130 | [-0.290, +0.003] | [-0.196, -0.077] |
| Pandemic | 1 | Seasonal naive | -0.639 | [-0.795, -0.455] | [-0.934, -0.407] |
| Pandemic | 1 | Persistence | -0.131 | [-0.244, -0.010] | [-0.227, -0.041] |
| Pandemic | 4 | Pooled LSTNet | -0.085 | [-0.143, -0.027] | [-0.132, -0.035] |
| Pandemic | 4 | Ridge with country seasonal effects | -0.094 | [-0.148, -0.039] | [-0.181, -0.010] |
| Pandemic | 4 | Ridge with country effects | -0.094 | [-0.148, -0.039] | [-0.181, -0.010] |
| Pandemic | 4 | Local linear | -0.104 | [-0.308, +0.098] | [-0.234, +0.024] |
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
