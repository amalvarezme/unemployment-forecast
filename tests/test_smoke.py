"""Level 1: imports and revision stamps for the E1 modules."""

from __future__ import annotations

import importlib

MODULES = [f"Unemployment_Forecast.{name}" for name in
           ("dynamics", "forecast", "data", "attribution", "evaluation", "simulation", "selection", "uncertainty")]
EXPERIMENTS = "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md"
REVISION = "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md"


def _unanswered(value: str) -> bool:
    return "{" + "{" in value


def test_package_imports() -> None:
    for module in MODULES:
        try:
            imported = importlib.import_module(module)
        except ModuleNotFoundError as error:
            if _unanswered(module):
                raise ModuleNotFoundError(
                    f"{error} -- step 9 has not named the module yet; "
                    "`implementation_cli.py` `--stage objects --module <name>` "
                    "writes it and fills its name in here") from error
            raise
        except SyntaxError as error:
            raise AssertionError(
                f"{module} does not parse ({error.msg}, line {error.lineno}); "
                "if it still carries kit placeholders, step 9 has not authored "
                "it yet") from error
        assert imported is not None


def test_every_module_declares_provenance() -> None:
    assert not _unanswered(REVISION), (
        "tests/test_smoke.py does not know the bound revision yet: it was "
        "scaffolded before step 8 declared one. The engine's `--stage objects` "
        "fills it in once `__implementation__['revision']` is declared")
    for module in MODULES:
        provenance = getattr(importlib.import_module(module), "__provenance__", None)
        assert provenance is not None, f"{module} has no __provenance__"
        expected = EXPERIMENTS if module.endswith((".data", ".selection", ".simulation", ".uncertainty")) else REVISION
        assert provenance["revision"] == expected
