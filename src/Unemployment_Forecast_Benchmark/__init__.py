"""Local proof of concept of experiments E5 to E9 (protocol v04). No remote job or full-run entry."""
__benchmark__ = {
    "arms": {
        "e5-oracle": {"sections": ["Model", "E5"], "equations": ["1", "2", "3"]},
        "e6-nested": {"sections": ["Model", "E6"], "equations": ["4", "5", "6"]},
        "e7-coverage": {"sections": ["Model", "Data and evaluation", "E7"], "equations": ["6", "7", "8"]},
        "e8-linked-accounting": {"sections": ["Model", "E8"], "equations": ["6", "7"]},
        "e9-monthly": {"sections": ["Data and evaluation", "E9"], "equations": ["6", "8"]},
    },
    "search": {},
    "report": {
        "renderers": ["verdict.render"],
        "conclusions": ["verdict.conclusion"],
        "conclusionEntry": "verdict.conclusions",
        "objectiveEntry": "verdict.objective",
        "components": {"terms": ["loss_data", "loss_penalty"], "share": "penalty_share"},
        "record": "summary.json",
        "records": ["Results/e5", "Results/e6", "Results/e7", "Results/e8", "Results/e9",
                    "Results/timing.json", "Results/discussion.json"],
        "figures": [],
        "dimensions": {"max_endpoint_discrepancy_pp": "lower", "non_nested": "lower",
                       "adjusted_p": "lower", "violation_share": "lower", "mae_u": "lower",
                       "loss_data": "diagnostic", "loss_penalty": "diagnostic",
                       "penalty_share": "diagnostic"},
    },
    "distribution": {},
    "entry": {"module": "Unemployment_Forecast_Benchmark.runner", "function": "run"},
}
