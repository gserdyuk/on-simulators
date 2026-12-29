import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
CARDS = sorted((ROOT / "cards").glob("*.json"))


def test_every_simulator_has_a_card():
    modules = {p.stem for p in (ROOT / "src/on_simulators").glob("*.py")} - {"__init__", "structure", "nested"}
    assert modules == {p.stem for p in CARDS}


@pytest.mark.parametrize("path", CARDS, ids=lambda p: p.stem)
def test_card_matches_the_code(path):
    c = json.loads(path.read_text(encoding="utf-8"))
    try:
        module = importlib.import_module(f"on_simulators.{path.stem}")
    except ModuleNotFoundError as e:
        pytest.skip(f"needs {e.name}")
    assert (ROOT / c["code"]).samefile(module.__file__) and c["version"] == module.VERSION
    assert c["not_for"] and c["checks"]
    function, arguments = c["call"][:c["call"].index(")")].split("(")
    parameters = [(n, p) for n, p in inspect.signature(getattr(module, function)).parameters.items() if p.kind != p.VAR_KEYWORD]
    for text, (name, p) in zip(arguments.split(", "), parameters, strict=True):
        assert text.split("=")[0] == name
        assert p.default is inspect.Parameter.empty if "=" not in text else text.split("=")[1] == str(p.default) or float(text.split("=")[1]) == p.default
    names = {}
    exec("\n".join(c["usage"]), names)  # our own file
    if function == "s_parameters":
        assert names["s21_db"].size > 1 and np.all(names["s21_db"] < 0)
