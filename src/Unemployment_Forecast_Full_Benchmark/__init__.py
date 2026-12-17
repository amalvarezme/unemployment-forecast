"""Harness of the full development run of E5 to E9 (protocol v04, lane D). No remote job."""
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
        "components": {"terms": ["loss_point", "loss_endpoint", "loss_embedding"], "share": "endpoint_share"},
        "record": "summary.json",
        "records": ["Results/e5", "Results/e6", "Results/e7", "Results/e8", "Results/e9",
                    "Results/timing.json", "Results/discussion.json"],
        "figures": [],
        "dimensions": {"max_endpoint_discrepancy_pp": "lower", "proposed_non_nested": "lower",
                       "p_adjusted": "lower", "violation_share": "lower", "U_MAE": "lower",
                       "loss_point": "diagnostic", "loss_endpoint": "diagnostic",
                       "endpoint_share": "diagnostic"},
    },
    "distribution": {},
    "entry": {"module": "Unemployment_Forecast_Full_Benchmark.benchmark", "function": "run"},
}
