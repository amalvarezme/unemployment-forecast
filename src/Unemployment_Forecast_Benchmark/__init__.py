"""Local E1 and paired E2/E3 campaign, plus the legacy E1 pilot."""
__benchmark__ = {
    "arms": {
        "synthetic": {"sections": ["E2", "E3", "Model"]},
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
        "records": ["Results/e1", "Results/timing.json", "Results/discussion.json", "Results/qualitative", "Results/full-v01", "Results/reviewer_report.json", "Results/reviewer_report.md", "Results/panel.json"],
        "figures": [],
        "dimensions": {"mase": "lower", "mae": "lower", "crps": "lower",
                       "loss_data": "diagnostic", "log_scale": "diagnostic",
                       "fit_abs_share": "diagnostic"},
    },
    "distribution": {},
    "entry": {"module": "Unemployment_Forecast_Benchmark.runner", "function": "all_local"},
}
