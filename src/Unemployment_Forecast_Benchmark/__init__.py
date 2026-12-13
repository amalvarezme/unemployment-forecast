"""Local E1 rehearsal. This package has no remote job or full-run entry."""
__benchmark__ = {
    "arms": {
        "ph": {"sections": ["Model", "E1"]},
        "a": {"sections": ["Model", "E1"]},
        "b": {"sections": ["Model", "E1"]},
    },
    "search": {},
    "report": {
        "renderers": ["verdict.render"],
        "conclusions": ["verdict.conclusion"],
        "conclusionEntry": "verdict.conclusions",
        "objectiveEntry": "verdict.objective",
        "components": {"terms": ["loss_data", "log_scale"], "share": "fit_abs_share"},
        "record": "summary.json",
        "records": ["Results/e1", "Results/timing.json", "Results/discussion.json", "Results/qualitative"],
        "figures": [],
        "dimensions": {"mase": "lower", "mae": "lower", "crps": "lower",
                       "loss_data": "diagnostic", "log_scale": "diagnostic",
                       "fit_abs_share": "diagnostic"},
    },
    "distribution": {},
    "entry": {"module": "Unemployment_Forecast_Benchmark.runner", "function": "run"},
}
