import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from on_simulators import hplane, palace
from on_simulators.structure import Ellipse, Section, Structure

A, B = 22.86e-3, 10.16e-3  # WR-90


def iris(width, thick=2e-3):
    return Section((A - width) / 2, width, thick)


def guide(length, eps=1.0):
    return Section(0, A, length, eps)


FILTER = Structure([guide(15e-3), iris(11e-3), guide(15.5e-3), iris(7.5e-3), guide(15.5e-3), iris(11e-3), guide(15e-3)])


def read_mesh(text):
    rows = text.splitlines()
    n = int(rows[rows.index("$Nodes") + 1])
    start = rows.index("$Nodes") + 2
    points = np.array([[float(v) for v in r.split()[1:]] for r in rows[start:start + n]])
    m = rows.index("$Elements") + 2
    elements = [[int(v) for v in r.split()] for r in rows[m:rows.index("$EndElements")]]
    assert len(elements) == int(rows[m - 1])
    return points, elements


def test_lines():
    x = palace.lines([0, 1, 3], 0.5, sharp=[1])
    assert {0, 1, 3} <= set(x) and np.all(np.diff(x) > 0) and np.diff(x).max() <= 0.5 + 1e-9
    i = int(np.flatnonzero(x == 1)[0])
    assert max(x[i] - x[i - 1], x[i + 1] - x[i]) < 0.12


def test_mesh_has_the_volume_and_the_surface_of_the_filter():
    _, mesh = palace.task(FILTER, 10e9, B)
    points, elements = read_mesh(mesh)
    volume, area = {}, {}
    for _, kind, _, a, _, *at in elements:
        p = points[np.array(at) - 1]
        if kind == 5:
            v = np.linalg.det(p[[1, 3, 4]] - p[0])
            assert v > 0  # the order of the corners
            volume[a] = volume.get(a, 0) + v
        else:
            area[a] = area.get(a, 0) + np.linalg.norm(np.cross(p[1] - p[0], p[3] - p[0]))
    a, b = A * 1e3, B * 1e3
    air = a * 61 + 2 * (11 + 7.5 + 11)
    assert volume == {1: pytest.approx(air * b)}
    assert area[palace.PORT_1] == pytest.approx(a * b) == area[palace.PORT_2]
    steps = 2 * (2 * (a - 11) + a - 7.5)  # both sides of the irises
    assert area[palace.WALL] == pytest.approx(2 * air + (2 * (61 + 6) + steps) * b)


def test_task_with_a_lossy_filling():
    config, _ = palace.task(Structure([guide(0.01), guide(0.005, 2.5 * (1 - 0.01j)), guide(0.01)]), [9e9, 10e9], B)
    assert [(m["Attributes"], m["Permittivity"], m["LossTan"]) for m in config["Domains"]["Materials"]] == [([1], 1, 0), ([2], 2.5, pytest.approx(0.01))]
    assert config["Solver"]["Driven"]["Samples"][0]["Freq"] == [9, 10]
    with pytest.raises(ValueError, match="ellipses"):
        palace.task(Structure([guide(0.03)], [Ellipse(0.01, 0.01, 1e-3, 1e-3, 2)]), 1e10, B)


def test_table():
    f, s11, s21 = palace.read_s("f, |S11|, arg, |S21|, arg\n 10.0, -20.0, 90.0, 0.0, 180.0\n 11.0, 0.0, 0.0, -40.0, 0.0\n")
    assert np.allclose(f, [10e9, 11e9]) and np.allclose(s11, [0.1j, 1]) and np.allclose(s21, [-1, 0.01])


def test_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(palace, "OWN", tmp_path / "own.json")
    assert palace.settings() == json.loads(palace.DEFAULTS.read_text(encoding="utf-8"))
    palace.OWN.write_text('{"host": "10.0.0.1", "processes": 2}', encoding="utf-8")
    got = palace.settings(host="10.0.0.2", user=None)
    assert (got["host"], got["processes"], got["user"]) == ("10.0.0.2", 2, "")
    for bad, message in (({"hots": "x"}, "unknown"), ({"host": "-oProxyCommand=x"}, "host")):
        with pytest.raises(ValueError, match=message):
            palace.settings(**bad)


def test_configuration_with_comments():
    spec = importlib.util.spec_from_file_location("run_palace", Path(__file__).parents[1] / "scripts/run_palace.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.read_config('{"a": "http://x,]", // cm\n "b": [1, 2,],\n}') == {"a": "http://x,]", "b": [1, 2]}


def test_waiting_survives_a_lost_connection(monkeypatch):
    answers = iter([RuntimeError("lost"), "", RuntimeError("lost"), "0\n"])

    def call(command, timeout):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(palace, "_call", call)
    monkeypatch.setattr(palace.time, "sleep", lambda s: None)
    assert palace._wait([], 60) == 0
    monkeypatch.setattr(palace, "_call", lambda *a: (_ for _ in ()).throw(RuntimeError("lost")))
    with pytest.raises(RuntimeError, match="lost"):
        palace._wait([], 60, patience=-1)


@pytest.fixture(scope="module")
def there():
    if not palace.OWN.is_file():
        pytest.skip("no palace.local.json")
    try:
        return palace.version()
    except Exception as e:
        pytest.skip(f"Palace does not answer: {e}")


def test_palace_agrees_with_hplane(there):
    """Two methods by different authors; the sign of S21 is free."""
    f = np.linspace(9.8e9, 10.8e9, 6)
    s11, s21 = palace.simulate(FILTER, f, B)
    h11, h21 = hplane.s_parameters(FILTER, f, modes_per_metre=6000)
    assert abs(s11 - h11).max() < 0.02
    assert min(abs(s21 - h21).max(), abs(s21 + h21).max()) < 0.02


def test_a_failed_run_is_explained(there):
    config, mesh = palace.task(FILTER, 10e9, B)
    where = palace.settings()
    _, ssh, _ = palace._connection(where)
    for order, seconds, message in ((3, 1, "the timeout"), (-1, 60, "ended with")):
        config["Solver"]["Order"] = order
        with pytest.raises(RuntimeError, match=message) as e:
            palace.run(config, mesh, timeout=seconds)
        left = re.search(rf"The folder ({re.escape(where['folder'])}/[\d-]+) is left", str(e.value))[1]
        palace._call([*ssh, f"rm -r {left}"], 30)
