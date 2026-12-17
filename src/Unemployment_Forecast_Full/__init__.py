"""Full development run of experiments E5 to E9 (protocol v04), separate from the pilot product.

The method itself lives in `Unemployment_Forecast` (proposal r13) and the pilot
computations in `Unemployment_Forecast_Benchmark`; this package holds what the
full run adds on top of them -- the protocol scale, the strata, the inference
records, the run manifest, the design-power check and the per-experiment
completions -- each module declaring the experiments it implements in
`__provenance__`, and every invariant listed there has a matching test under
tests/. Results land in `Unemployment-Forecast-Full/`, never in the pilot's folder.
"""

__all__ = ["steps"]
__backend__ = "torch"

__implementation__ = {
    # One revision per document label, so each skill reads its own lineage.
    "revision": {
        "proposal": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
        "experiments": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    },
    "premises": {
        "prediction": "one-quarter linked unemployment share and Colombian national monthly unemployment rate, in percentage points",
        "statisticalUnit": "target-date block",
        "metric": "MAE in percentage points",
        "direction": "lower",
    },
}

# The ladder a leveled position witness can name. The full product runs at one
# scale only, the protocol's own (`Unemployment_Forecast_Benchmark.experiments.FULL`).
__levels__ = ["full"]

# One computing-and-reporting notebook per experiment, each placed locally (operator
# decision, 2026-12-17: "Todo local"). Every step reads the frozen workspace inputs; E9 also
# reads E8's family-J inputs, because family J spans both experiments (v04 Inference).
__steps__ = {
    "e5": {"module": "Unemployment_Forecast_Full.steps", "function": "e5", "advances": 1, "reads": [],
           "produces": ["Results/e5", "Notebooks/e5.ipynb"], "placement": "local"},
    "e6": {"module": "Unemployment_Forecast_Full.steps", "function": "e6", "advances": 2, "reads": [],
           "produces": ["Results/e6", "Notebooks/e6.ipynb"], "placement": "local"},
    "e7": {"module": "Unemployment_Forecast_Full.steps", "function": "e7", "advances": 3, "reads": [],
           "produces": ["Results/e7", "Notebooks/e7.ipynb"], "placement": "local"},
    "e8": {"module": "Unemployment_Forecast_Full.steps", "function": "e8", "advances": 4, "reads": [],
           "produces": ["Results/e8", "Notebooks/e8.ipynb"], "placement": "local"},
    "e9": {"module": "Unemployment_Forecast_Full.steps", "function": "e9", "advances": 5, "reads": ["Results/e8"],
           "produces": ["Results/e9", "Notebooks/e9.ipynb"], "placement": "local"},
}

__records__: dict = {}
