"""Render workload and support diagnostics, never pilot rankings."""
from IPython.display import Markdown, display


def objective():
    return ("Check that every scheduled fit returns a usable forecast. "
            "Lower MASE, MAE and CRPS are preferable, but this rehearsal cannot settle H1.")


def render(record):
    rows = [("Scheduled", record["expected_fits"]), ("Succeeded", record["successful_fits"]),
            ("Failed", record["failed_fits"]), ("Matched origins", record["paired_origins"])]
    display(Markdown("| Pilot accounting | Count |\n|---|---:|\n"+
                     "\n".join(f"| {name} | {number} |" for name, number in rows)))


def conclusions(record):
    done = record["successful_fits"]
    total = record["expected_fits"]
    status = "Incomplete coverage" if done != total else "All scheduled fits returned"
    return {"support": f"{status}. Completion fraction: {done/max(total,1):.3f}. "
            "The sparse dates do not support monthly inference or a claim about quarterly panels."}


def conclusion(record):
    return conclusions(record)["support"]
