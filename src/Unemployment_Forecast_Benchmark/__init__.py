"""Phase 4 and E4; the original v01 pilot and results are separate."""
__benchmark__ = {
    "arms": {
        "synthetic": {"sections": ["E2", "E3", "E4", "Model"]},
        "ph": {"sections": ["Model", "E1", "E4"]},
        "a": {"sections": ["Model", "E1", "E4"]},
        "b": {"sections": ["Model", "E1", "E4"]},
    },
    "search": {},
    "report": {
        "renderers": ["verdict.render"],
        "conclusions": ["verdict.conclusion"],
        "conclusionEntry": "verdict.conclusions",
        "objectiveEntry": "verdict.objective",
        "components": {"terms": ["loss_data", "log_scale"], "share": "fit_abs_share"},
        "record": "summary.json",
        "records": ["Results/e1", "Results/timing.json", "Results/discussion.json", "Results/qualitative", "Results/full-v01", "Results/phase4-profile", "Results/full-v03", "Results/reviewer_report.json", "Results/reviewer_report.md", "Results/panel.json"],
        "figures": [],
        "dimensions": {"mase": "lower", "mae": "lower", "crps": "lower",
                       "loss_data": "diagnostic", "log_scale": "diagnostic",
                       "fit_abs_share": "diagnostic"},
    },
    "distribution": {},
    "entry": {"module": "Unemployment_Forecast_Benchmark.phase4", "function": "main"},
}
