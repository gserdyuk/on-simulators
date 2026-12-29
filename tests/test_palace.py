import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from on_simulators import hplane, palace, planar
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


MM = 1e-3
WIDE, NARROW = 1.2 * MM, 0.27 * MM


def line_with_a_narrow_part(**more):
    """About 50, 100 and 50 ohm."""
    strips = [palace.Rectangle(a * MM, b * MM, -w / 2, w / 2) for a, b, w in ((-5, 0, WIDE), (0, 16, NARROW), (16, 21, WIDE))]
    return palace.Stripline(palace.Rectangle(-5 * MM, 21 * MM, -4 * MM, 4 * MM), 1.574 * MM, strips, er=2.2, **more)


@pytest.mark.parametrize("thickness, tetrahedra", [(0, False), (0.035, False), (0.035, True)])
def test_mesh_of_a_stripline(thickness, tetrahedra):
    board = line_with_a_narrow_part(thickness=thickness * MM, vias=[palace.Rectangle(8 * MM, 8.2 * MM, -0.1 * MM, 0.1 * MM)])
    config, mesh = palace.stripline_task(board, 1e9, nested=False)
    if tetrahedra:
        pytest.importorskip("gmsh")
        mesh = palace.tetrahedra(board, finest=3e-4, growth=1)
    points, elements = read_mesh(mesh)
    volume, area = 0, {}
    for _, kind, _, a, _, *at in elements:
        p = points[np.array(at) - 1]
        if kind == 5:
            volume += np.linalg.det(p[[1, 3, 4]] - p[0])
        elif kind == 4:
            volume += abs(np.linalg.det(p[1:] - p[0])) / 6
        elif kind in (2, 3):
            area[a] = area.get(a, 0) + np.linalg.norm(np.cross(p[1] - p[0], p[-1] - p[0])) / (2 if kind == 2 else 1)
    strips = 10 * 1.2 + 16 * 0.27
    assert volume == pytest.approx((26 * 8 - 0.04) * 0.787 - (strips - 0.04) * thickness / 2)
    assert area[palace.MIRROR] == pytest.approx(26 * 8 - strips)
    assert area[palace.PORT_1] == pytest.approx(8 * 0.787 - 1.2 * thickness / 2) == area[palace.PORT_2]
    assert config["Boundaries"]["PMC"]["Attributes"] == [palace.MIRROR]


def test_a_fan_of_metal():
    """A polygon takes the volume and the surface of its metal away, and only `shapes_task` takes it."""
    pytest.importorskip("gmsh")
    board = line_with_a_narrow_part(thickness=0.035 * MM)
    without = palace.shapes_task(board, 1e9, finest=3e-4, growth=1)[1]
    board.shapes = [[(8 * MM, 0.0), (10 * MM, 3 * MM), (6 * MM, 3 * MM)]]  # its tip lies on the narrow strip
    config, mesh = palace.shapes_task(board, 1e9, finest=3e-4, growth=1)
    assert config["Boundaries"]["PMC"]["Attributes"] == [palace.MIRROR]

    def volume(text):
        points, elements = read_mesh(text)
        return sum(abs(np.linalg.det(points[np.array(e[5:]) - 1][1:] - points[e[5] - 1])) / 6 for e in elements if e[1] == 4)
    outside = 6 * (1 - (0.135 / 3) ** 2)
    assert volume(without) - volume(mesh) == pytest.approx(outside * 0.0175, rel=1e-3)
    with pytest.raises(ValueError, match="shapes_task"):
        palace.stripline_task(board, 1e9)


def test_a_port_needs_one_strip():
    board = line_with_a_narrow_part()
    board.strips.pop()
    with pytest.raises(ValueError, match="port"):
        palace.stripline_task(board, 1e9)


def test_table():
    f, s11, s21 = palace.read_s("f, |S11|, arg, |S21|, arg\n 10.0, -20.0, 90.0, 0.0, 180.0\n 11.0, 0.0, 0.0, -40.0, 0.0\n")
    assert np.allclose(f, [10e9, 11e9]) and np.allclose(s11, [0.1j, 1]) and np.allclose(s21, [-1, 0.01])


def test_tables_of_any_ports_and_of_modes():
    head = "f (GHz), |S[1][2]| (dB), arg(S[1][2]) (deg.), |S[2][2]| (dB), arg(S[2][2]) (deg.), |S[3][2]| (dB), arg(S[3][2]) (deg.)"
    f, s = palace.read_ports(head + "\n 1.0, -20.0, 90.0, 0.0, 180.0, -40.0, 0.0\n")
    assert np.allclose(f, 1e9) and set(s) == {(1, 2), (2, 2), (3, 2)}
    assert np.allclose([s[1, 2][0], s[2, 2][0], s[3, 2][0]], [0.1j, -1, 0.01])
    f, q = palace.read_modes("m, Re{f} (GHz), Im{f} (GHz), Q, Error (Bkwd.), Error (Abs.)\n 1, 0.4, 0.001, 200.0, 1e-9, 1e-9\n 2, 0.5, 0.001, 250.0, 1e-9, 1e-9\n")
    assert np.allclose(f, [0.4e9, 0.5e9]) and np.allclose(q, [200, 250])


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
    answers = iter([RuntimeError("lost"), b"", RuntimeError("lost"), b"0\n"])

    def call(*a):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(palace, "_call", call)
    monkeypatch.setattr(palace.time, "sleep", lambda s: None)
    there = palace.settings(host="x")
    assert palace._wait(there, "2026-1", 60) == "0"
    monkeypatch.setattr(palace, "_call", lambda *a: (_ for _ in ()).throw(RuntimeError("lost")))
    with pytest.raises(RuntimeError, match="lost"):
        palace._wait(there, "2026-1", 60, patience=-1)


def test_only_names_of_runs():
    for bad in ("..", "a b", "2026; rm", "-rf"):
        with pytest.raises(ValueError, match="not a name"):
            palace.remove(bad, host="x")


FAKE = """#!/bin/sh
[ "$1" = --version ] && exit
. ./mesh.msh
mkdir -p out && echo "a,b" > out/port-S.csv
"""


@pytest.fixture
def linux(monkeypatch):
    """A real queue with a false Palace, which does what is written in the "mesh": here on Linux, on Windows in WSL."""
    shell = ["wsl.exe", "-e", "sh", "-c"] if sys.platform == "win32" else ["sh", "-c"]
    try:
        folder = palace._call([*shell, "which flock setsid pkill > /dev/null && mktemp -d /tmp/on-runs-test-XXXXXX"], 60).decode().strip()
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        pytest.skip("no Linux here")
    monkeypatch.setattr(palace, "_there", lambda there, command, timeout=30, data=b"": palace._call([*shell, command], timeout, data))
    monkeypatch.setattr(palace, "OWN", Path("nothing"))
    where = {"folder": folder + "/runs", "command": folder + "/palace"}

    def sh(command):
        return palace._call([*shell, f"cd {folder}/runs && {command}"], 30).decode().strip()
    palace._call([*shell, f"mkdir {folder}/runs; cat > {folder}/palace; chmod +x {folder}/palace"], 30, FAKE.encode())
    yield where, sh
    for r in palace.status(**where):
        if r["state"] in ("queued", "running"):
            palace.cancel(r["name"], **where)
    time.sleep(0.5)
    palace._call([*shell, f"rm -r {folder}"], 30)


CONFIG = {"Problem": {}, "Model": {}}


def states(where):
    return {r["label"]: r["state"] for r in palace.status(**where)}


def test_queue(linux):
    where, sh = linux
    began = time.monotonic()
    names = [palace.submit(CONFIG, f"echo {n} >> ../order; echo log {n}; sleep {s}\n", f"run {n}", expected=30, **where)
             for n, s in enumerate((4, 60, 0, 60))]
    assert time.monotonic() - began < 4  # nobody waited
    assert states(where) == {"run 0": "running", "run 1": "queued", "run 2": "queued", "run 3": "queued"}
    assert palace.status(**where)[0]["limit"] == 60  # twice the expected time
    with pytest.raises(RuntimeError, match="cancel it first"):
        palace.remove(names[0], **where)
    with pytest.raises(TimeoutError, match="goes on"):
        palace.result(names[1], wait=0.1, **where)
    assert palace.cancel(names[3], **where)  # from the queue
    got = palace.result(names[0], **where)
    assert (got["port-S.csv"], got["log"]) == ("a,b\n", "log 0\n")
    time.sleep(1)
    assert states(where)["run 1"] == "running"
    pid = sh(f"cat {names[1]}/pid")
    assert palace.cancel(names[1], **where)  # while it runs
    assert palace.result(names[2], keep=True, **where)["log"] == "log 2\n"
    assert sh(f"pgrep -s {pid} || echo none") == "none"
    assert not palace.cancel(names[2], **where)  # too late
    time.sleep(0.5)
    assert states(where) == {"run 2": "done"}
    assert sh("cat order").split() == ["0", "1", "2"]
    palace.remove(names[2], **where)
    with pytest.raises(LookupError, match="no run"):
        palace.result(names[2], **where)


def test_failures_do_not_stop_the_queue(linux):
    where, sh = linux
    bad = palace.submit(CONFIG, "echo why; exit 3\n", "bad", **where)
    long = palace.submit(CONFIG, "sleep 60\n", "long", expected=0.5, **where)
    good = palace.submit(CONFIG, "", "good", **where)
    palace.result(good, **where)
    assert states(where) == {"bad": "failed", "long": "timeout"}
    with pytest.raises(RuntimeError, match="ended with 3(.|\n)*why"):
        palace.result(bad, **where)
    with pytest.raises(RuntimeError, match="stopped after 1 s, the timeout"):
        palace.result(long, **where)


def test_queue_goes_on_after_a_restart(linux):
    where, sh = linux
    first = palace.submit(CONFIG, "[ $(wc -l < tries) = 2 ] || sleep 60\n", "first", **where)
    second = palace.submit(CONFIG, "", "second", **where)
    never = palace.submit(CONFIG, "", "never", **where)
    sh(f"for n in 1 2 3; do echo start >> {never}/tries; done")  # it was running at three restarts
    time.sleep(1)
    # the worker and the run die at once; the old number now belongs to a stranger
    sh(f"w=$(pgrep -f \"$PWD/queue.sh [w]ork\"); kill -9 $w; pkill -9 -s $(cat {first}/pid); true")
    stranger = sh(f"{{ (cd /; exec nohup setsid sleep 30) > /dev/null 2>&1 & }}; echo $! > {first}/pid; sleep 0.3; cat {first}/pid")
    assert {r["label"]: r["starts"] for r in palace.status(**where)}["first"] in (1, 2)
    palace.result(second, **where)
    assert {r["label"]: (r["state"], r["starts"]) for r in palace.status(**where)}["first"] == ("done", 2)
    assert sh(f"kill {stranger} && echo alive") == "alive"
    with pytest.raises(RuntimeError, match="three times"):
        palace.result(never, **where)


def test_shutdown_waits_for_the_last_run(linux):
    where, sh = linux
    note = "echo {} $(date +%s) >> " + where["folder"] + "/order\n"
    first = palace.submit(CONFIG, "sleep 4; " + note.format("first"), "first", **where)
    palace.shutdown(delay=8, **where | {"poweroff": "ls shutdown; " + note.format("off").strip()})
    palace.submit(CONFIG, note.format("later"), "later", **where)  # after the shutdown was asked for
    assert states(where)["switch the computer off"] == "queued"
    palace.result(first, **where)
    while "later" not in sh("cat order"):
        time.sleep(0.2)
    palace.submit(CONFIG, note.format("last"), "last", **where)  # during the delay
    until = time.monotonic() + 30
    while "off" not in sh("cat order") and time.monotonic() < until:
        time.sleep(0.5)
    order = [line.split() for line in sh("cat order").splitlines()]
    assert [name for name, _ in order] == ["first", "later", "last", "off"]
    assert int(order[3][1]) - int(order[2][1]) >= 7
    time.sleep(0.5)
    assert "No such file" in sh("cat shutdown.log")  # the mark was gone before the command
    assert states(where) == {"later": "done", "last": "done"}


def test_shutdown_called_off_void_and_failed(linux):
    where, sh = linux
    off = where | {"poweroff": f"echo off >> {where['folder']}/order; exit 1"}
    assert not palace.stay_on(**where)
    palace.shutdown(delay=2, **off)
    assert palace.stay_on(**where) and states(where) == {}
    palace.shutdown(delay=2, **off)
    sh("sed -i 1s/.*/another-boot/ shutdown")  # the computer was started again
    assert states(where) == {}
    time.sleep(3)
    assert sh("ls order 2> /dev/null || echo none") == "none"
    palace.shutdown(delay=0, **off)
    time.sleep(1)
    assert states(where) == {"switch the computer off": "failed"} and sh("cat order") == "off"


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
    for order, seconds, message in ((3, 1, "the timeout"), (-1, 60, "ended with")):
        config["Solver"]["Order"] = order
        with pytest.raises(RuntimeError, match=message) as e:
            palace.run(config, mesh, timeout=seconds)
        left = re.search(rf"The folder ({re.escape(where['folder'])}/[\d-]+) is left", str(e.value))[1]
        palace.remove(left.split("/")[-1])


def test_palace_agrees_with_planar(there):
    """A narrow part a quarter wave long reflects by the ratio of the impedances: that of Planar within 1 %."""
    s11, s21 = palace.simulate_stripline(line_with_a_narrow_part(thickness=0.035 * MM), np.linspace(2.8e9, 3.4e9, 7), finest=2e-4)
    z = [planar.modes(planar.Line("stripline", w, 1.574 * MM, 2.2, t=0.035 * MM), 3e9)["single"].z0[0] for w in (WIDE, NARROW)]
    top = abs(s11).max()
    assert np.sqrt((1 + top) / (1 - top)) == pytest.approx(z[1] / z[0], rel=0.01)
    assert abs(s11) ** 2 + abs(s21) ** 2 == pytest.approx(1, abs=1e-6)


def test_nested_boxes_give_the_same(there):
    board, f = line_with_a_narrow_part(thickness=0.035 * MM), [2.8e9, 3.4e9]
    graded, nested = (palace.simulate_stripline(board, f, finest=2e-4, nested=n) for n in (False, True))
    assert abs(np.abs(graded) - np.abs(nested)).max() < 0.01


def test_cancel_stops_everything(there, monkeypatch):
    """An interrupted run must not go on there: the next one would wait for it."""
    seen = []

    def interrupted(where, name, most):
        time.sleep(3)
        seen.append((name, palace._there(where, f"cat {where['folder']}/{name}/pid").decode().strip()))
        raise KeyboardInterrupt
    monkeypatch.setattr(palace, "_wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        palace.run(*palace.task(FILTER, [9.8e9, 10e9, 10.4e9], B, order=4))  # half a minute
    time.sleep(2)
    [(name, pid)] = seen
    assert palace._there(palace.settings(), f"pgrep -c -s {pid}; true").strip() == b"0"
    assert name not in {r["name"] for r in palace.status()}
