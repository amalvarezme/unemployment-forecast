"""Pinned R forecast references. Only the training prefix crosses the process boundary."""
import math
import os
from pathlib import Path
import subprocess

R_ROOT = Path(__file__).resolve().parents[2]/".venv/r-local/usr"
VERSION = "9.0.1"
SCRIPT = """
suppressPackageStartupMessages(library(forecast))
stopifnot(as.character(packageVersion("forecast")) == "9.0.1")
input <- file("stdin", open="r")
for (line in readLines(input)) {
    fields <- scan(text=line, quiet=TRUE)
    y <- ts(fields[-(1:4)], frequency=fields[1])
    leads <- fields[2:4]
    models <- list(ets(y, ic="aicc"), auto.arima(y, ic="aicc", approximation=FALSE))
    points <- unlist(lapply(models, function(model) forecast(model, h=max(leads))$mean[leads]))
    stopifnot(length(points)==6, all(is.finite(points)))
    cat(paste(sprintf("%.17g", points), collapse=" "), "\\n")
}
close(input)
"""


def predict(cases):
    """Fit once per input rather than per neural seed, without future y or x."""
    home = R_ROOT/"lib/R"
    env = dict(PATH=os.defpath, R_HOME=str(home), R_LIBS_SITE=str(home/"site-library"),
               LD_LIBRARY_PATH=str(home/"lib"), R_SHARE_DIR=str(R_ROOT/"share/R/share"),
               R_INCLUDE_DIR=str(R_ROOT/"share/R/include"), R_DOC_DIR=str(R_ROOT/"share/doc/R"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LC_ALL="C")
    lines = []
    for c in cases:
        values = [12 if c["track"] == "COL-M" else 4, *c["leads"], *c["raw"][:,0]]
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite input to forecast")
        lines.append(" ".join(map(str, values)))
    proc = subprocess.run([home/"bin/exec/R", "--vanilla", "--slave", "-e", SCRIPT],
                          input="\n".join(lines)+"\n", text=True, capture_output=True,
                          env=env, timeout=900)
    if proc.returncode:
        raise RuntimeError(f"R forecast failed: {proc.stderr[-600:]}")
    results = proc.stdout.splitlines()
    if len(results) != len(lines):
        raise RuntimeError("incomplete R response")
    for line in results:
        values = list(map(float, line.split()))
        if len(values) != 6 or not all(map(math.isfinite, values)):
            raise ValueError("invalid R forecast")
        yield dict(ets=values[:3], auto_arima=values[3:])
