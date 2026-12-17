"""The full product's seal is the pilot package's own seal, imported rather than copied.

`Unemployment_Forecast.report_digest` hashes every `.py` under `src/`, whichever
package it is called from, so the full run's notebooks print the very line the
pilot's notebooks print for the same tree. Keeping a second copy here would let
the two drift apart; importing it cannot.
"""
from Unemployment_Forecast.report_digest import MARKER, source_digest, stamp

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E5", "E6", "E7", "E8", "E9"],
    "experiments": ["E5", "E6", "E7", "E8", "E9"],
    "invariants": ["full_seal_is_the_pilot_seal"],
}

__all__ = ["MARKER", "source_digest", "stamp"]
