### E16. TR1 and TR2, hybrid minus comparator per trajectory (pp), held-out trajectories 2023 Q1-2025 Q4

| Contrast | Trajectories | Mean path MAE difference | Quarter bootstrap upper bound | Economy bootstrap upper bound | Mean path MASE difference | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|
| TR1 Pooled LSTNet | 252 | -0.054 | -0.031 | -0.020 | -0.051 | 0.002 / 0.010 | supported |
| TR1 Local linear | 252 | -0.100 | -0.072 | -0.025 | -0.068 | 0.002 / 0.022 | supported |
| TR1 Ridge with country effects | 252 | -0.052 | -0.009 | -0.012 | -0.058 | 0.025 / 0.025 | supported |
| TR1 Ridge with country seasonal effects | 252 | -0.052 | -0.009 | -0.012 | -0.057 | 0.025 / 0.025 | supported |
| TR1 Seasonal naive | 252 | -0.088 | -0.050 | -0.019 | -0.059 | 0.002 / 0.025 | supported |
| TR1 Persistence | 252 | -0.089 | -0.039 | -0.031 | -0.080 | 0.007 / 0.014 | supported |
| TR2 Pooled LSTNet | 252 | -0.056 | -0.025 | -0.021 |  | 0.002 / 0.007 | supported |
| TR2 Local linear | 252 | -0.020 | -0.004 | +0.011 |  | 0.025 / 0.157 | partially_supported |
| TR2 Ridge with country effects | 252 | -0.037 | -0.009 | +0.001 |  | 0.025 / 0.059 | partially_supported |
| TR2 Ridge with country seasonal effects | 252 | -0.036 | -0.008 | +0.001 |  | 0.025 / 0.059 | partially_supported |

Adjusted p: Benjamini-Hochberg over the E16 family, quarter / economy bootstrap. TR2 rows read the increment MAE.
