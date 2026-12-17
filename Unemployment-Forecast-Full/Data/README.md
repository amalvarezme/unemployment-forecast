# Full development run inputs (protocol v04, lane D)

The full run reads the same **local, read-only, frozen** inputs as the pilot,
resolved from the workspace layout; nothing is downloaded or uploaded here.

| Input | Default path (from the repository root) | Override |
|---|---|---|
| Eurostat lfsi_long_q linked quarterly E/U/I cells | `../../datasets/international-labour-flows/cells.csv.gz` | `UNEMPLOYMENT_FORECAST_RELEASES` |
| Colombian national monthly ILOSTAT BA:358 triplets | `../../datasets/flow-value-poc/monthly_raw/` (hash-checked by `monthly.series`) | `UNEMPLOYMENT_FORECAST_MONTHLY` |
| Colombian quarterly context channels | `../../datasets/peer-context-pilot/` | `UNEMPLOYMENT_FORECAST_CONTEXT` |

Each run's manifest (`Results/<experiment>/manifest.json`) records the source
file, its hash, the split hashes and the release calendar actually read.
