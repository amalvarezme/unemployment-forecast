# Architecture factorial (without 2020-2021 folds)

Mean absolute error (percentage points), errors averaged over seeds per cell.

| arm | h1 | h2 | h3 | h4 |
|---|---|---|---|---|
| attention + ridge | 0.409 | 0.560 | 0.686 | 0.791 |
| LSTNet core + ridge | 0.428 | 0.587 | 0.694 | 0.787 |
| attention + highway | 0.437 | 0.604 | 0.695 | 0.728 |
| LSTNet core + highway | 0.428 | 0.578 | 0.651 | 0.679 |
| LSTNet (pooled) | 0.453 | 0.575 | 0.627 | 0.661 |

Paired difference, arm minus `attention + ridge` (negative: the arm is better).

| arm | h | n | difference | 95% quarter bootstrap | 95% country bootstrap | economies where arm is better |
|---|---|---|---|---|---|---|
| LSTNet core + ridge | 1 | 978 | +0.018 | [+0.007, +0.032] | [+0.006, +0.031] | 9/28 |
| LSTNet core + ridge | 2 | 978 | +0.026 | [+0.008, +0.046] | [+0.007, +0.047] | 10/28 |
| LSTNet core + ridge | 3 | 958 | +0.008 | [-0.028, +0.042] | [-0.014, +0.032] | 13/28 |
| LSTNet core + ridge | 4 | 958 | -0.004 | [-0.042, +0.031] | [-0.035, +0.030] | 14/28 |
| attention + highway | 1 | 978 | +0.027 | [+0.009, +0.045] | [+0.008, +0.051] | 10/28 |
| attention + highway | 2 | 978 | +0.043 | [+0.013, +0.073] | [+0.006, +0.081] | 9/28 |
| attention + highway | 3 | 958 | +0.009 | [-0.039, +0.060] | [-0.031, +0.048] | 12/28 |
| attention + highway | 4 | 958 | -0.063 | [-0.120, -0.002] | [-0.124, -0.007] | 16/28 |
| LSTNet core + highway | 1 | 978 | +0.019 | [+0.001, +0.036] | [+0.000, +0.040] | 11/28 |
| LSTNet core + highway | 2 | 978 | +0.018 | [-0.010, +0.044] | [-0.012, +0.053] | 13/28 |
| LSTNet core + highway | 3 | 958 | -0.036 | [-0.085, +0.010] | [-0.080, +0.009] | 21/28 |
| LSTNet core + highway | 4 | 958 | -0.112 | [-0.169, -0.053] | [-0.191, -0.044] | 23/28 |
| LSTNet (pooled) | 1 | 978 | +0.044 | [+0.019, +0.069] | [+0.018, +0.072] | 8/28 |
| LSTNet (pooled) | 2 | 978 | +0.014 | [-0.019, +0.045] | [-0.017, +0.045] | 12/28 |
| LSTNet (pooled) | 3 | 958 | -0.059 | [-0.114, -0.009] | [-0.117, -0.005] | 21/28 |
| LSTNet (pooled) | 4 | 958 | -0.130 | [-0.184, -0.079] | [-0.208, -0.061] | 24/28 |

By group: mean absolute error at one and four quarters.

| arm | Europe h1 | Europe h4 | Balkans h1 | Balkans h4 | Pacific Alliance h1 | Pacific Alliance h4 | Other Latin America h1 | Other Latin America h4 |
|---|---|---|---|---|---|---|---|---|
| attention + ridge | 0.364 | 0.720 | 0.864 | 1.660 | 0.286 | 0.470 | 0.468 | 0.858 |
| LSTNet core + ridge | 0.380 | 0.723 | 0.901 | 1.638 | 0.303 | 0.478 | 0.492 | 0.764 |
| attention + highway | 0.388 | 0.684 | 0.935 | 1.395 | 0.317 | 0.482 | 0.447 | 0.651 |
| LSTNet core + highway | 0.374 | 0.647 | 0.958 | 1.316 | 0.304 | 0.409 | 0.465 | 0.555 |
| LSTNet (pooled) | 0.398 | 0.610 | 0.937 | 1.322 | 0.355 | 0.414 | 0.518 | 0.674 |
