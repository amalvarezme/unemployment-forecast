## With GDP growth

### E19, TB1. Mean absolute error by episode on common cells (pp)

The hybrid was selected on folds 2012-2022: its errors there are optimistic. Folds 2008-2011 took no part in that selection; the design was chosen knowing later data and their training series are short. Pandemic targets carry no reduced weight before they are observed.

#### h = 1

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.469 | 168 | 22 | 0.471 | 184 | 23 |  |
| Great Recession | Pooled LSTNet with GDP | 0.523 | 168 | 22 | 0.531 | 184 | 23 |  |
| Great Recession | Ridge with country seasonal effects with GDP | 0.492 | 168 | 22 | 0.531 | 184 | 23 |  |
| Great Recession | Ridge with country effects with GDP | 0.493 | 168 | 22 | 0.532 | 184 | 23 |  |
| Great Recession | Local linear | 0.547 | 168 | 22 | 0.536 | 176 | 22 | TUR |
| Great Recession | SARIMA regression | 0.515 | 168 | 22 | 0.549 | 176 | 23 |  |
| Great Recession | Seasonal naive | 1.205 | 168 | 22 | 1.200 | 184 | 23 |  |
| Great Recession | Persistence | 0.651 | 168 | 22 | 0.695 | 184 | 23 |  |
| Euro-area debt crisis | Hybrid | 0.406 | 264 | 24 | 0.429 | 310 | 26 |  |
| Euro-area debt crisis | Pooled LSTNet with GDP | 0.469 | 264 | 24 | 0.488 | 310 | 26 |  |
| Euro-area debt crisis | Ridge with country seasonal effects with GDP | 0.479 | 264 | 24 | 0.486 | 310 | 26 |  |
| Euro-area debt crisis | Ridge with country effects with GDP | 0.482 | 264 | 24 | 0.489 | 310 | 26 |  |
| Euro-area debt crisis | Local linear | 0.415 | 264 | 24 | 0.424 | 278 | 24 | CHL MNE |
| Euro-area debt crisis | SARIMA regression | 0.445 | 264 | 24 | 0.479 | 284 | 26 |  |
| Euro-area debt crisis | Seasonal naive | 1.078 | 264 | 24 | 1.076 | 310 | 26 |  |
| Euro-area debt crisis | Persistence | 0.637 | 264 | 24 | 0.646 | 310 | 26 |  |
| Calm 2014-2019 | Hybrid | 0.378 | 612 | 28 | 0.395 | 662 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet with GDP | 0.395 | 612 | 28 | 0.414 | 662 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects with GDP | 0.451 | 612 | 28 | 0.460 | 662 | 28 |  |
| Calm 2014-2019 | Ridge with country effects with GDP | 0.454 | 612 | 28 | 0.464 | 662 | 28 |  |
| Calm 2014-2019 | Local linear | 0.413 | 612 | 28 | 0.409 | 640 | 28 |  |
| Calm 2014-2019 | SARIMA regression | 0.401 | 612 | 28 | 0.408 | 620 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.839 | 612 | 28 | 0.857 | 660 | 28 |  |
| Calm 2014-2019 | Persistence | 0.616 | 612 | 28 | 0.627 | 662 | 28 |  |
| Pandemic | Hybrid | 0.669 | 173 | 24 | 0.678 | 210 | 28 |  |
| Pandemic | Pooled LSTNet with GDP | 0.740 | 173 | 24 | 0.769 | 210 | 28 |  |
| Pandemic | Ridge with country seasonal effects with GDP | 0.784 | 173 | 24 | 0.814 | 210 | 28 |  |
| Pandemic | Ridge with country effects with GDP | 0.784 | 173 | 24 | 0.814 | 210 | 28 |  |
| Pandemic | Local linear | 0.708 | 173 | 24 | 0.741 | 210 | 28 |  |
| Pandemic | SARIMA regression | 0.819 | 173 | 24 | 0.819 | 173 | 24 | CHL DEU DOM URY |
| Pandemic | Seasonal naive | 1.328 | 173 | 24 | 1.436 | 207 | 27 | DEU |
| Pandemic | Persistence | 0.819 | 173 | 24 | 0.843 | 210 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.315 | 324 | 28 | 0.316 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet with GDP | 0.387 | 324 | 28 | 0.395 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects with GDP | 0.368 | 324 | 28 | 0.372 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects with GDP | 0.368 | 324 | 28 | 0.373 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.357 | 324 | 28 | 0.358 | 336 | 28 |  |
| Held-out 2023-2025 | SARIMA regression | 0.328 | 324 | 28 | 0.328 | 324 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.535 | 324 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.442 | 324 | 28 | 0.449 | 336 | 28 |  |

#### h = 2

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.722 | 180 | 23 | 0.746 | 191 | 25 |  |
| Great Recession | Pooled LSTNet with GDP | 0.761 | 180 | 23 | 0.807 | 191 | 25 |  |
| Great Recession | Ridge with country seasonal effects with GDP | 0.707 | 180 | 23 | 0.761 | 191 | 25 |  |
| Great Recession | Ridge with country effects with GDP | 0.708 | 180 | 23 | 0.762 | 191 | 25 |  |
| Great Recession | Local linear | 0.832 | 180 | 23 | 0.832 | 180 | 23 | SRB TUR |
| Great Recession | Seasonal naive | 1.156 | 180 | 23 | 1.199 | 190 | 25 |  |
| Great Recession | Persistence | 0.874 | 180 | 23 | 0.928 | 191 | 25 |  |
| Euro-area debt crisis | Hybrid | 0.579 | 282 | 25 | 0.657 | 320 | 28 |  |
| Euro-area debt crisis | Pooled LSTNet with GDP | 0.605 | 282 | 25 | 0.664 | 320 | 28 |  |
| Euro-area debt crisis | Ridge with country seasonal effects with GDP | 0.656 | 282 | 25 | 0.696 | 320 | 28 |  |
| Euro-area debt crisis | Ridge with country effects with GDP | 0.660 | 282 | 25 | 0.700 | 320 | 28 |  |
| Euro-area debt crisis | Local linear | 0.634 | 282 | 25 | 0.634 | 282 | 25 | CHL MNE SRB |
| Euro-area debt crisis | Seasonal naive | 1.072 | 282 | 25 | 1.092 | 320 | 28 |  |
| Euro-area debt crisis | Persistence | 0.893 | 282 | 25 | 0.909 | 320 | 28 |  |
| Calm 2014-2019 | Hybrid | 0.505 | 655 | 28 | 0.511 | 658 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet with GDP | 0.507 | 655 | 28 | 0.514 | 658 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects with GDP | 0.567 | 655 | 28 | 0.572 | 658 | 28 |  |
| Calm 2014-2019 | Ridge with country effects with GDP | 0.570 | 655 | 28 | 0.575 | 658 | 28 |  |
| Calm 2014-2019 | Local linear | 0.614 | 655 | 28 | 0.615 | 656 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.850 | 655 | 28 | 0.853 | 656 | 28 |  |
| Calm 2014-2019 | Persistence | 0.805 | 655 | 28 | 0.813 | 658 | 28 |  |
| Pandemic | Hybrid | 0.995 | 199 | 27 | 0.989 | 201 | 28 |  |
| Pandemic | Pooled LSTNet with GDP | 1.100 | 199 | 27 | 1.097 | 201 | 28 |  |
| Pandemic | Ridge with country seasonal effects with GDP | 1.229 | 199 | 27 | 1.222 | 201 | 28 |  |
| Pandemic | Ridge with country effects with GDP | 1.229 | 199 | 27 | 1.222 | 201 | 28 |  |
| Pandemic | Local linear | 1.131 | 199 | 27 | 1.120 | 201 | 28 |  |
| Pandemic | Seasonal naive | 1.414 | 199 | 27 | 1.414 | 199 | 27 | DEU |
| Pandemic | Persistence | 1.178 | 199 | 27 | 1.172 | 201 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.421 | 336 | 28 | 0.421 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet with GDP | 0.477 | 336 | 28 | 0.477 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects with GDP | 0.473 | 336 | 28 | 0.473 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects with GDP | 0.474 | 336 | 28 | 0.474 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.482 | 336 | 28 | 0.482 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.564 | 336 | 28 | 0.564 | 336 | 28 |  |

#### h = 3

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.934 | 176 | 22 | 0.940 | 184 | 23 |  |
| Great Recession | Pooled LSTNet with GDP | 0.941 | 176 | 22 | 0.964 | 184 | 23 |  |
| Great Recession | Ridge with country seasonal effects with GDP | 1.000 | 176 | 22 | 1.036 | 184 | 23 |  |
| Great Recession | Ridge with country effects with GDP | 1.000 | 176 | 22 | 1.037 | 184 | 23 |  |
| Great Recession | Local linear | 1.145 | 176 | 22 | 1.145 | 176 | 22 | TUR |
| Great Recession | Seasonal naive | 1.169 | 176 | 22 | 1.200 | 184 | 23 |  |
| Great Recession | Persistence | 1.078 | 176 | 22 | 1.119 | 184 | 23 |  |
| Euro-area debt crisis | Hybrid | 0.682 | 274 | 24 | 0.726 | 306 | 26 |  |
| Euro-area debt crisis | Pooled LSTNet with GDP | 0.662 | 274 | 24 | 0.696 | 306 | 26 |  |
| Euro-area debt crisis | Ridge with country seasonal effects with GDP | 0.779 | 274 | 24 | 0.810 | 306 | 26 |  |
| Euro-area debt crisis | Ridge with country effects with GDP | 0.781 | 274 | 24 | 0.811 | 306 | 26 |  |
| Euro-area debt crisis | Local linear | 0.843 | 274 | 24 | 0.843 | 274 | 24 | CHL MNE |
| Euro-area debt crisis | Seasonal naive | 1.072 | 274 | 24 | 1.062 | 306 | 26 |  |
| Euro-area debt crisis | Persistence | 0.994 | 274 | 24 | 0.997 | 306 | 26 |  |
| Calm 2014-2019 | Hybrid | 0.541 | 632 | 28 | 0.559 | 650 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet with GDP | 0.544 | 632 | 28 | 0.562 | 650 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects with GDP | 0.684 | 632 | 28 | 0.706 | 650 | 28 |  |
| Calm 2014-2019 | Ridge with country effects with GDP | 0.686 | 632 | 28 | 0.708 | 650 | 28 |  |
| Calm 2014-2019 | Local linear | 0.725 | 632 | 28 | 0.725 | 632 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.833 | 632 | 28 | 0.854 | 650 | 28 |  |
| Calm 2014-2019 | Persistence | 0.856 | 632 | 28 | 0.877 | 650 | 28 |  |
| Pandemic | Hybrid | 1.142 | 191 | 27 | 1.140 | 192 | 28 |  |
| Pandemic | Pooled LSTNet with GDP | 1.321 | 191 | 27 | 1.320 | 192 | 28 |  |
| Pandemic | Ridge with country seasonal effects with GDP | 1.374 | 191 | 27 | 1.372 | 192 | 28 |  |
| Pandemic | Ridge with country effects with GDP | 1.374 | 191 | 27 | 1.372 | 192 | 28 |  |
| Pandemic | Local linear | 1.323 | 191 | 27 | 1.317 | 192 | 28 |  |
| Pandemic | Seasonal naive | 1.388 | 191 | 27 | 1.388 | 191 | 27 | DEU |
| Pandemic | Persistence | 1.282 | 191 | 27 | 1.280 | 192 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.474 | 336 | 28 | 0.474 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet with GDP | 0.503 | 336 | 28 | 0.503 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects with GDP | 0.509 | 336 | 28 | 0.509 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects with GDP | 0.509 | 336 | 28 | 0.509 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.594 | 336 | 28 | 0.594 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.569 | 336 | 28 | 0.569 | 336 | 28 |  |

#### h = 4

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 1.072 | 180 | 23 | 1.090 | 192 | 26 |  |
| Great Recession | Pooled LSTNet with GDP | 1.072 | 180 | 23 | 1.096 | 192 | 26 |  |
| Great Recession | Ridge with country seasonal effects with GDP | 1.200 | 180 | 23 | 1.223 | 192 | 26 |  |
| Great Recession | Ridge with country effects with GDP | 1.200 | 180 | 23 | 1.223 | 192 | 26 |  |
| Great Recession | Local linear | 1.375 | 180 | 23 | 1.375 | 180 | 23 | CHE SRB TUR |
| Great Recession | Seasonal naive | 1.156 | 180 | 23 | 1.192 | 192 | 26 |  |
| Great Recession | Persistence | 1.156 | 180 | 23 | 1.192 | 192 | 26 |  |
| Euro-area debt crisis | Hybrid | 0.773 | 286 | 25 | 0.847 | 316 | 28 |  |
| Euro-area debt crisis | Pooled LSTNet with GDP | 0.697 | 286 | 25 | 0.774 | 316 | 28 |  |
| Euro-area debt crisis | Ridge with country seasonal effects with GDP | 0.885 | 286 | 25 | 0.971 | 316 | 28 |  |
| Euro-area debt crisis | Ridge with country effects with GDP | 0.884 | 286 | 25 | 0.971 | 316 | 28 |  |
| Euro-area debt crisis | Local linear | 1.065 | 286 | 25 | 1.065 | 286 | 25 | CHL MNE SRB |
| Euro-area debt crisis | Seasonal naive | 1.036 | 286 | 25 | 1.079 | 316 | 28 |  |
| Euro-area debt crisis | Persistence | 1.036 | 286 | 25 | 1.079 | 316 | 28 |  |
| Calm 2014-2019 | Hybrid | 0.551 | 646 | 28 | 0.551 | 646 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet with GDP | 0.580 | 646 | 28 | 0.580 | 646 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects with GDP | 0.759 | 646 | 28 | 0.759 | 646 | 28 |  |
| Calm 2014-2019 | Ridge with country effects with GDP | 0.759 | 646 | 28 | 0.759 | 646 | 28 |  |
| Calm 2014-2019 | Local linear | 0.899 | 646 | 28 | 0.899 | 646 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.849 | 646 | 28 | 0.849 | 646 | 28 |  |
| Calm 2014-2019 | Persistence | 0.849 | 646 | 28 | 0.849 | 646 | 28 |  |
| Pandemic | Hybrid | 1.238 | 184 | 27 | 1.238 | 184 | 27 |  |
| Pandemic | Pooled LSTNet with GDP | 1.453 | 184 | 27 | 1.453 | 184 | 27 |  |
| Pandemic | Ridge with country seasonal effects with GDP | 1.475 | 184 | 27 | 1.475 | 184 | 27 |  |
| Pandemic | Ridge with country effects with GDP | 1.475 | 184 | 27 | 1.475 | 184 | 27 |  |
| Pandemic | Local linear | 1.441 | 184 | 27 | 1.441 | 184 | 27 |  |
| Pandemic | Seasonal naive | 1.367 | 184 | 27 | 1.367 | 184 | 27 |  |
| Pandemic | Persistence | 1.367 | 184 | 27 | 1.367 | 184 | 27 |  |
| Held-out 2023-2025 | Hybrid | 0.497 | 336 | 28 | 0.497 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet with GDP | 0.502 | 336 | 28 | 0.502 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects with GDP | 0.546 | 336 | 28 | 0.546 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects with GDP | 0.546 | 336 | 28 | 0.546 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.662 | 336 | 28 | 0.662 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |

## Without GDP growth (on record)

### E19, TB1. Mean absolute error by episode on common cells (pp)

The hybrid was selected on folds 2012-2022: its errors there are optimistic. Folds 2008-2011 took no part in that selection; the design was chosen knowing later data and their training series are short. Pandemic targets carry no reduced weight before they are observed.

#### h = 1

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.473 | 168 | 22 | 0.480 | 184 | 23 |  |
| Great Recession | Pooled LSTNet | 0.586 | 168 | 22 | 0.594 | 184 | 23 |  |
| Great Recession | Ridge with country seasonal effects | 0.563 | 168 | 22 | 0.593 | 184 | 23 |  |
| Great Recession | Ridge with country effects | 0.565 | 168 | 22 | 0.594 | 184 | 23 |  |
| Great Recession | Local linear | 0.547 | 168 | 22 | 0.536 | 176 | 22 | TUR |
| Great Recession | SARIMA regression | 0.515 | 168 | 22 | 0.549 | 176 | 23 |  |
| Great Recession | Seasonal naive | 1.205 | 168 | 22 | 1.200 | 184 | 23 |  |
| Great Recession | Persistence | 0.651 | 168 | 22 | 0.695 | 184 | 23 |  |
| Euro-area debt crisis | Hybrid | 0.430 | 264 | 24 | 0.452 | 310 | 26 |  |
| Euro-area debt crisis | Pooled LSTNet | 0.493 | 264 | 24 | 0.512 | 310 | 26 |  |
| Euro-area debt crisis | Ridge with country seasonal effects | 0.507 | 264 | 24 | 0.514 | 310 | 26 |  |
| Euro-area debt crisis | Ridge with country effects | 0.510 | 264 | 24 | 0.518 | 310 | 26 |  |
| Euro-area debt crisis | Local linear | 0.415 | 264 | 24 | 0.424 | 278 | 24 | CHL MNE |
| Euro-area debt crisis | SARIMA regression | 0.445 | 264 | 24 | 0.479 | 284 | 26 |  |
| Euro-area debt crisis | Seasonal naive | 1.078 | 264 | 24 | 1.076 | 310 | 26 |  |
| Euro-area debt crisis | Persistence | 0.637 | 264 | 24 | 0.646 | 310 | 26 |  |
| Calm 2014-2019 | Hybrid | 0.396 | 612 | 28 | 0.409 | 662 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet | 0.391 | 612 | 28 | 0.411 | 662 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects | 0.455 | 612 | 28 | 0.464 | 662 | 28 |  |
| Calm 2014-2019 | Ridge with country effects | 0.458 | 612 | 28 | 0.468 | 662 | 28 |  |
| Calm 2014-2019 | Local linear | 0.413 | 612 | 28 | 0.409 | 640 | 28 |  |
| Calm 2014-2019 | SARIMA regression | 0.401 | 612 | 28 | 0.408 | 620 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.839 | 612 | 28 | 0.857 | 660 | 28 |  |
| Calm 2014-2019 | Persistence | 0.616 | 612 | 28 | 0.627 | 662 | 28 |  |
| Pandemic | Hybrid | 0.689 | 173 | 24 | 0.704 | 210 | 28 |  |
| Pandemic | Pooled LSTNet | 0.775 | 173 | 24 | 0.801 | 210 | 28 |  |
| Pandemic | Ridge with country seasonal effects | 0.779 | 173 | 24 | 0.811 | 210 | 28 |  |
| Pandemic | Ridge with country effects | 0.780 | 173 | 24 | 0.811 | 210 | 28 |  |
| Pandemic | Local linear | 0.708 | 173 | 24 | 0.741 | 210 | 28 |  |
| Pandemic | SARIMA regression | 0.819 | 173 | 24 | 0.819 | 173 | 24 | CHL DEU DOM URY |
| Pandemic | Seasonal naive | 1.328 | 173 | 24 | 1.436 | 207 | 27 | DEU |
| Pandemic | Persistence | 0.819 | 173 | 24 | 0.843 | 210 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.319 | 324 | 28 | 0.320 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet | 0.404 | 324 | 28 | 0.408 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects | 0.363 | 324 | 28 | 0.366 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects | 0.363 | 324 | 28 | 0.367 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.357 | 324 | 28 | 0.358 | 336 | 28 |  |
| Held-out 2023-2025 | SARIMA regression | 0.328 | 324 | 28 | 0.328 | 324 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.535 | 324 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.442 | 324 | 28 | 0.449 | 336 | 28 |  |

#### h = 2

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.702 | 180 | 23 | 0.731 | 191 | 25 |  |
| Great Recession | Pooled LSTNet | 0.812 | 180 | 23 | 0.856 | 191 | 25 |  |
| Great Recession | Ridge with country seasonal effects | 0.802 | 180 | 23 | 0.851 | 191 | 25 |  |
| Great Recession | Ridge with country effects | 0.803 | 180 | 23 | 0.852 | 191 | 25 |  |
| Great Recession | Local linear | 0.832 | 180 | 23 | 0.832 | 180 | 23 | SRB TUR |
| Great Recession | Seasonal naive | 1.156 | 180 | 23 | 1.199 | 190 | 25 |  |
| Great Recession | Persistence | 0.874 | 180 | 23 | 0.928 | 191 | 25 |  |
| Euro-area debt crisis | Hybrid | 0.595 | 282 | 25 | 0.650 | 320 | 28 |  |
| Euro-area debt crisis | Pooled LSTNet | 0.642 | 282 | 25 | 0.687 | 320 | 28 |  |
| Euro-area debt crisis | Ridge with country seasonal effects | 0.702 | 282 | 25 | 0.742 | 320 | 28 |  |
| Euro-area debt crisis | Ridge with country effects | 0.706 | 282 | 25 | 0.745 | 320 | 28 |  |
| Euro-area debt crisis | Local linear | 0.634 | 282 | 25 | 0.634 | 282 | 25 | CHL MNE SRB |
| Euro-area debt crisis | Seasonal naive | 1.072 | 282 | 25 | 1.092 | 320 | 28 |  |
| Euro-area debt crisis | Persistence | 0.893 | 282 | 25 | 0.909 | 320 | 28 |  |
| Calm 2014-2019 | Hybrid | 0.528 | 655 | 28 | 0.533 | 658 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet | 0.511 | 655 | 28 | 0.516 | 658 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects | 0.580 | 655 | 28 | 0.584 | 658 | 28 |  |
| Calm 2014-2019 | Ridge with country effects | 0.582 | 655 | 28 | 0.587 | 658 | 28 |  |
| Calm 2014-2019 | Local linear | 0.614 | 655 | 28 | 0.615 | 656 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.850 | 655 | 28 | 0.853 | 656 | 28 |  |
| Calm 2014-2019 | Persistence | 0.805 | 655 | 28 | 0.813 | 658 | 28 |  |
| Pandemic | Hybrid | 1.067 | 199 | 27 | 1.062 | 201 | 28 |  |
| Pandemic | Pooled LSTNet | 1.165 | 199 | 27 | 1.162 | 201 | 28 |  |
| Pandemic | Ridge with country seasonal effects | 1.206 | 199 | 27 | 1.200 | 201 | 28 |  |
| Pandemic | Ridge with country effects | 1.206 | 199 | 27 | 1.200 | 201 | 28 |  |
| Pandemic | Local linear | 1.131 | 199 | 27 | 1.120 | 201 | 28 |  |
| Pandemic | Seasonal naive | 1.414 | 199 | 27 | 1.414 | 199 | 27 | DEU |
| Pandemic | Persistence | 1.178 | 199 | 27 | 1.172 | 201 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.418 | 336 | 28 | 0.418 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet | 0.495 | 336 | 28 | 0.495 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects | 0.469 | 336 | 28 | 0.469 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects | 0.469 | 336 | 28 | 0.469 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.482 | 336 | 28 | 0.482 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.564 | 336 | 28 | 0.564 | 336 | 28 |  |

#### h = 3

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.897 | 176 | 22 | 0.914 | 184 | 23 |  |
| Great Recession | Pooled LSTNet | 0.971 | 176 | 22 | 0.987 | 184 | 23 |  |
| Great Recession | Ridge with country seasonal effects | 1.081 | 176 | 22 | 1.109 | 184 | 23 |  |
| Great Recession | Ridge with country effects | 1.081 | 176 | 22 | 1.110 | 184 | 23 |  |
| Great Recession | Local linear | 1.145 | 176 | 22 | 1.145 | 176 | 22 | TUR |
| Great Recession | Seasonal naive | 1.169 | 176 | 22 | 1.200 | 184 | 23 |  |
| Great Recession | Persistence | 1.078 | 176 | 22 | 1.119 | 184 | 23 |  |
| Euro-area debt crisis | Hybrid | 0.719 | 274 | 24 | 0.745 | 306 | 26 |  |
| Euro-area debt crisis | Pooled LSTNet | 0.694 | 274 | 24 | 0.721 | 306 | 26 |  |
| Euro-area debt crisis | Ridge with country seasonal effects | 0.859 | 274 | 24 | 0.885 | 306 | 26 |  |
| Euro-area debt crisis | Ridge with country effects | 0.861 | 274 | 24 | 0.887 | 306 | 26 |  |
| Euro-area debt crisis | Local linear | 0.843 | 274 | 24 | 0.843 | 274 | 24 | CHL MNE |
| Euro-area debt crisis | Seasonal naive | 1.072 | 274 | 24 | 1.062 | 306 | 26 |  |
| Euro-area debt crisis | Persistence | 0.994 | 274 | 24 | 0.997 | 306 | 26 |  |
| Calm 2014-2019 | Hybrid | 0.578 | 632 | 28 | 0.588 | 650 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet | 0.559 | 632 | 28 | 0.577 | 650 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects | 0.702 | 632 | 28 | 0.724 | 650 | 28 |  |
| Calm 2014-2019 | Ridge with country effects | 0.705 | 632 | 28 | 0.726 | 650 | 28 |  |
| Calm 2014-2019 | Local linear | 0.725 | 632 | 28 | 0.725 | 632 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.833 | 632 | 28 | 0.854 | 650 | 28 |  |
| Calm 2014-2019 | Persistence | 0.856 | 632 | 28 | 0.877 | 650 | 28 |  |
| Pandemic | Hybrid | 1.200 | 191 | 27 | 1.198 | 192 | 28 |  |
| Pandemic | Pooled LSTNet | 1.362 | 191 | 27 | 1.359 | 192 | 28 |  |
| Pandemic | Ridge with country seasonal effects | 1.367 | 191 | 27 | 1.365 | 192 | 28 |  |
| Pandemic | Ridge with country effects | 1.367 | 191 | 27 | 1.365 | 192 | 28 |  |
| Pandemic | Local linear | 1.323 | 191 | 27 | 1.317 | 192 | 28 |  |
| Pandemic | Seasonal naive | 1.388 | 191 | 27 | 1.388 | 191 | 27 | DEU |
| Pandemic | Persistence | 1.282 | 191 | 27 | 1.280 | 192 | 28 |  |
| Held-out 2023-2025 | Hybrid | 0.474 | 336 | 28 | 0.474 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet | 0.513 | 336 | 28 | 0.513 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects | 0.503 | 336 | 28 | 0.503 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects | 0.503 | 336 | 28 | 0.503 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.594 | 336 | 28 | 0.594 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.569 | 336 | 28 | 0.569 | 336 | 28 |  |

#### h = 4

| Episode | Forecaster | MAE (common) | Common cells | Common economies | MAE (own cells) | Own cells | Own economies | Missing economies |
|---|---|---|---|---|---|---|---|---|
| Great Recession | Hybrid | 0.995 | 180 | 23 | 1.020 | 192 | 26 |  |
| Great Recession | Pooled LSTNet | 1.055 | 180 | 23 | 1.073 | 192 | 26 |  |
| Great Recession | Ridge with country seasonal effects | 1.238 | 180 | 23 | 1.251 | 192 | 26 |  |
| Great Recession | Ridge with country effects | 1.238 | 180 | 23 | 1.251 | 192 | 26 |  |
| Great Recession | Local linear | 1.375 | 180 | 23 | 1.375 | 180 | 23 | CHE SRB TUR |
| Great Recession | Seasonal naive | 1.156 | 180 | 23 | 1.192 | 192 | 26 |  |
| Great Recession | Persistence | 1.156 | 180 | 23 | 1.192 | 192 | 26 |  |
| Euro-area debt crisis | Hybrid | 0.803 | 286 | 25 | 0.857 | 316 | 28 |  |
| Euro-area debt crisis | Pooled LSTNet | 0.739 | 286 | 25 | 0.806 | 316 | 28 |  |
| Euro-area debt crisis | Ridge with country seasonal effects | 0.993 | 286 | 25 | 1.076 | 316 | 28 |  |
| Euro-area debt crisis | Ridge with country effects | 0.993 | 286 | 25 | 1.076 | 316 | 28 |  |
| Euro-area debt crisis | Local linear | 1.065 | 286 | 25 | 1.065 | 286 | 25 | CHL MNE SRB |
| Euro-area debt crisis | Seasonal naive | 1.036 | 286 | 25 | 1.079 | 316 | 28 |  |
| Euro-area debt crisis | Persistence | 1.036 | 286 | 25 | 1.079 | 316 | 28 |  |
| Calm 2014-2019 | Hybrid | 0.580 | 646 | 28 | 0.580 | 646 | 28 |  |
| Calm 2014-2019 | Pooled LSTNet | 0.579 | 646 | 28 | 0.579 | 646 | 28 |  |
| Calm 2014-2019 | Ridge with country seasonal effects | 0.776 | 646 | 28 | 0.776 | 646 | 28 |  |
| Calm 2014-2019 | Ridge with country effects | 0.776 | 646 | 28 | 0.776 | 646 | 28 |  |
| Calm 2014-2019 | Local linear | 0.899 | 646 | 28 | 0.899 | 646 | 28 |  |
| Calm 2014-2019 | Seasonal naive | 0.849 | 646 | 28 | 0.849 | 646 | 28 |  |
| Calm 2014-2019 | Persistence | 0.849 | 646 | 28 | 0.849 | 646 | 28 |  |
| Pandemic | Hybrid | 1.336 | 184 | 27 | 1.336 | 184 | 27 |  |
| Pandemic | Pooled LSTNet | 1.421 | 184 | 27 | 1.421 | 184 | 27 |  |
| Pandemic | Ridge with country seasonal effects | 1.430 | 184 | 27 | 1.430 | 184 | 27 |  |
| Pandemic | Ridge with country effects | 1.430 | 184 | 27 | 1.430 | 184 | 27 |  |
| Pandemic | Local linear | 1.441 | 184 | 27 | 1.441 | 184 | 27 |  |
| Pandemic | Seasonal naive | 1.367 | 184 | 27 | 1.367 | 184 | 27 |  |
| Pandemic | Persistence | 1.367 | 184 | 27 | 1.367 | 184 | 27 |  |
| Held-out 2023-2025 | Hybrid | 0.489 | 336 | 28 | 0.489 | 336 | 28 |  |
| Held-out 2023-2025 | Pooled LSTNet | 0.487 | 336 | 28 | 0.487 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country seasonal effects | 0.537 | 336 | 28 | 0.537 | 336 | 28 |  |
| Held-out 2023-2025 | Ridge with country effects | 0.537 | 336 | 28 | 0.537 | 336 | 28 |  |
| Held-out 2023-2025 | Local linear | 0.662 | 336 | 28 | 0.662 | 336 | 28 |  |
| Held-out 2023-2025 | Seasonal naive | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
| Held-out 2023-2025 | Persistence | 0.543 | 336 | 28 | 0.543 | 336 | 28 |  |
