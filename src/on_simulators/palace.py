"""Palace (three-dimensional finite elements, by AWS) on another computer, over SSH.

`simulate` takes the waveguide structures of HPlane without ellipses and gives the same S11 and S21: a check of HPlane by
a program written by others. `box_mesh` and `run` are for any task: a mesh of boxes, a Palace configuration, the tables it wrote.

Where Palace is and how much of that computer to use: `palace.default.json` in the root of the repository has the defaults and is in git;
`palace.local.json` next to it, not in git, has your own values; named arguments (`host="192.168.0.7"`) are stronger than both.

    host, user, port    address, name and port of SSH; without a user SSH decides itself
    command             full path of the program `palace` there
    folder              where the runs go, from the home folder there
    processes           MPI processes, best as many as real cores
    timeout             seconds for the solver

SSH must log in by key, without questions. One run at a time: the others wait for a lock on that computer."""
import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .structure import Structure

VERSION = 1  # goes up when results change; also in the card
ROOT = Path(__file__).parents[2]
DEFAULTS, OWN = ROOT / "palace.default.json", ROOT / "palace.local.json"
PORT_1, PORT_2, WALL, MIRROR = 1, 2, 3, 4  # attributes of the boundary; MIRROR: the middle plane of a stripline


@dataclass(frozen=True)
class Rectangle:
    """Seen from the top, metres."""

    x1: float
    x2: float
    y1: float
    y2: float


@dataclass
class Stripline:
    """Strips in the middle between two ground planes in a box with metal side walls. The ports are the ends of the box in x: exactly one
    strip must reach each of them; S-parameters refer to the impedances of these strips."""

    box: Rectangle
    height: float  # between the planes
    strips: list[Rectangle]
    vias: list[Rectangle] = field(default_factory=list)  # from the strip to both planes
    er: float = 1.0
    tan_d: float = 0.0
    thickness: float = 0.0  # of the strips
    sigma: float | None = None  # S/m of all metal, None: ideal


def lines(breaks, step: float, sharp=(), finest: float = 0.1) -> np.ndarray:
    """Grid lines through all `breaks`, at most `step` apart; near the points `sharp`, where the field is singular,
    `finest` of the step."""
    breaks = np.unique(np.round(np.asarray(breaks, float), 12))
    out = [breaks[:1]]
    for a, b in zip(breaks, breaks[1:]):
        x = np.linspace(a, b, 2001)
        size = np.full(x.size, step)
        for s in sharp:
            size = np.minimum(size, step * finest + 0.5 * abs(x - s))
        count = np.append(0, np.cumsum((1 / size[1:] + 1 / size[:-1]) / 2 * np.diff(x)))
        n = int(np.ceil(count[-1] - 1e-9))
        out.append(np.append(np.interp(np.arange(1, n) * count[-1] / n, count, x), b))
    return np.concatenate(out)


def box_mesh(x, y, z, material: np.ndarray, boundary) -> str:
    """Gmsh 2.2 text of the boxes between the lines. `material[i, j, k]`: attribute of a box, 0 if it is metal and left out.
    `boundary(centre)`: attributes of outer faces, by an array of their centres (n, 3)."""
    n = [len(v) for v in (x, y, z)]

    def number(i, j, k):
        return i + n[0] * (j + n[1] * k)
    i, j, k = np.nonzero(material)
    corner = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    boxes = np.stack([number(i + a, j + b, k + c) for a, b, c in corner], 1)
    faces = np.concatenate([boxes[:, f] for f in ([0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5])])
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    faces = faces[first[count == 1]]
    points = np.stack([np.tile(x, n[1] * n[2]), np.tile(np.repeat(y, n[0]), n[2]), np.repeat(z, n[0] * n[1])], 1)
    attribute = boundary(points[faces].mean(axis=1))
    used = np.unique(boxes)
    new = np.zeros(len(points), int)
    new[used] = np.arange(1, used.size + 1)
    text = ["$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes", str(used.size)]
    text += [f"{m} {a:.12g} {b:.12g} {c:.12g}" for m, (a, b, c) in zip(new[used], points[used])]
    text += ["$EndNodes\n$Elements", str(len(faces) + len(boxes))]
    elements = [(3, a, new[f]) for a, f in zip(attribute, faces)] + [(5, a, new[b]) for a, b in zip(material[i, j, k], boxes)]
    text += [f"{m} {kind} 2 {a} {a} {' '.join(map(str, at))}" for m, (kind, a, at) in enumerate(elements, 1)]
    return "\n".join([*text, "$EndElements\n"])


def task(structure: Structure, freq_hz, height: float, order: int = 3, step: float = 4e-3) -> tuple[dict, str]:
    """Configuration and mesh of a waveguide filter; lengths of the mesh are in millimetres."""
    if structure.ellipses:
        raise ValueError("ellipses need a mesh of other shapes, there are only boxes")
    parts, ends = structure.sections, np.append(0, np.cumsum([s.length for s in structure.sections]))
    # where the width changes the walls have edges; there the field is singular
    edges = [(w, end) for a, b, end in zip(parts, parts[1:], ends[1:]) for w in {a.x0, a.x0 + a.width} ^ {b.x0, b.x0 + b.width}]
    x = lines([w for s in parts for w in (s.x0, s.x0 + s.width)], step, {w for w, _ in edges})
    z = lines(ends, step, {end for _, end in edges})
    y = np.linspace(0, height, max(2, int(np.ceil(height / (3 * step))) + 1))  # nothing changes along the height
    fillings = list(dict.fromkeys(complex(s.eps) for s in parts))
    middle_x, middle_z = (x[1:] + x[:-1]) / 2, (z[1:] + z[:-1]) / 2
    material = np.zeros((len(x) - 1, len(y) - 1, len(z) - 1), int)
    for s, a, b in zip(parts, ends, ends[1:]):
        across, along = (middle_x > s.x0) & (middle_x < s.x0 + s.width), (middle_z > a) & (middle_z < b)
        material[np.ix_(across, np.full(len(y) - 1, True), along)] = fillings.index(complex(s.eps)) + 1

    def boundary(centre):
        return np.where(centre[:, 2] < 1e-9, PORT_1, np.where(centre[:, 2] > 1e3 * ends[-1] - 1e-9, PORT_2, WALL))
    materials = [{"Attributes": [n], "Permeability": 1.0, "Permittivity": e.real, "LossTan": -e.imag / e.real} for n, e in enumerate(fillings, 1)]
    return _config(materials, freq_hz, order), box_mesh(1e3 * x, 1e3 * y, 1e3 * z, material, boundary)


def _config(materials: list[dict], freq_hz, order: int, sigma: float | None = None) -> dict:
    config = {
        "Problem": {"Type": "Driven", "Verbose": 1, "Output": "out"},
        "Model": {"Mesh": "mesh.msh", "L0": 1e-3},
        "Domains": {"Materials": materials},
        "Boundaries": {"PEC": {"Attributes": [WALL]}, "WavePort": [{"Index": 1, "Attributes": [PORT_1], "Mode": 1, "Excitation": True},
                                                                   {"Index": 2, "Attributes": [PORT_2], "Mode": 1}]},
        "Solver": {"Order": order, "Device": "CPU",
                   "Driven": {"Samples": [{"Type": "Point", "Freq": [float(f) / 1e9 for f in np.atleast_1d(freq_hz)], "SaveStep": 0}], "AdaptiveTol": 1e-4},
                   "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-8, "MaxIts": 200}}}
    if sigma:
        del config["Boundaries"]["PEC"]
        config["Boundaries"] |= {"Conductivity": [{"Attributes": [WALL], "Conductivity": sigma}], "WavePortPEC": {"Attributes": [WALL]}}
    return config


def stripline_task(board: Stripline, freq_hz, order: int = 2, step: float = 3e-3, finest: float = 1e-4) -> tuple[dict, str]:
    """Configuration and mesh of a printed circuit. Only the upper half is calculated, the field is a mirror image below. `finest`: distance
    of the grid lines at the edges of the strips."""
    box, top = board.box, board.height / 2
    metal = [*board.strips, *board.vias]
    if any(r.x1 < box.x1 - 1e-12 or r.x2 > box.x2 + 1e-12 or r.y1 <= box.y1 or r.y2 >= box.y2 for r in metal):
        raise ValueError("a strip outside of the box")
    for wall, side in ((box.x1, "x1"), (box.x2, "x2")):
        if sum(abs(getattr(r, side) - wall) < 1e-12 for r in board.strips) != 1:
            raise ValueError("exactly one strip must reach every port")
    edge_x = {v for r in metal for v in (r.x1, r.x2)} - {box.x1, box.x2}
    edge_y, thick = {v for r in metal for v in (r.y1, r.y2)}, board.thickness / 2
    x, y = lines([box.x1, box.x2, *edge_x], step, edge_x, finest / step), lines([box.y1, box.y2, *edge_y], step, edge_y, finest / step)
    z = lines([0, thick, top], step, {thick}, finest / step)
    cx, cy, cz = ((v[1:] + v[:-1]) / 2 for v in (x, y, z))

    def covered(rectangles, px, py) -> np.ndarray:
        return np.any([(px > r.x1) & (px < r.x2) & (py > r.y1) & (py < r.y2) for r in rectangles] or [np.zeros(np.broadcast(px, py).shape, bool)], axis=0)
    strips, vias = (covered(r, cx[:, None], cy[None, :]) for r in (metal, board.vias))
    material = np.where(vias[:, :, None] | strips[:, :, None] & (cz < thick), 0, 1)

    def boundary(centre):
        px, py, pz = 1e-3 * centre.T
        below = (pz < 1e-12) & ~covered(metal, px, py)
        return np.select([below, px < box.x1 + 1e-12, px > box.x2 - 1e-12], [MIRROR, PORT_1, PORT_2], WALL)
    material_of = [{"Attributes": [1], "Permeability": 1.0, "Permittivity": board.er, "LossTan": board.tan_d}]
    config = _config(material_of, freq_hz, order, board.sigma)
    config["Boundaries"]["PMC"] = {"Attributes": [MIRROR]}
    # boxes at the edges are long and thin, the default preconditioner then needs many steps
    config["Solver"]["Linear"] |= {"Type": "SuperLU", "ComplexCoarseSolve": True}
    return config, box_mesh(1e3 * x, 1e3 * y, 1e3 * z, material, boundary)


def _call(command: list[str], timeout: float) -> str:
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    if done.returncode:
        raise RuntimeError(f"{command[0]} ended with {done.returncode}:\n{(done.stdout + done.stderr)[-3000:]}")
    return done.stdout


def settings(**where) -> dict:
    """The defaults, over them your own file, over it the arguments that are not None."""
    out = json.loads(DEFAULTS.read_text(encoding="utf-8"))
    own = json.loads(OWN.read_text(encoding="utf-8")) if OWN.is_file() else {}
    for source, given in ((OWN.name, own), ("arguments", where)):
        if unknown := set(given) - set(out):
            raise ValueError(f"{source}: unknown settings {', '.join(sorted(unknown))}; there are {', '.join(out)}")
        out |= {k: v for k, v in given.items() if v is not None}
    if str(out["host"]).startswith("-") or not out["host"]:
        raise ValueError("a host is needed")
    return out


def _connection(there: dict) -> tuple[str, list[str], list[str]]:
    target = f"{there['user']}@{there['host']}" if there["user"] else there["host"]
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    return target, ["ssh", *options, "-p", str(there["port"]), target], ["scp", *options, "-q", "-P", str(there["port"])]


def version(**where) -> str:
    """What answers there: also a check of the connection."""
    there = settings(**where)
    _, ssh, _ = _connection(there)
    return _call([*ssh, f"hostname; nproc; {shlex.quote(there['command'])} --version 2>&1 | grep -E 'Palace version|not found|No such'"], 60).strip()


def _wait(command: list[str], most: float, patience: float = 300) -> int:
    """Asks until there is a number. The connection may be lost for up to `patience` seconds."""
    began = heard = time.monotonic()
    pause = 0.5
    while time.monotonic() - began < most:
        try:
            if answer := _call(command, 30).strip():
                return int(answer)
            heard = time.monotonic()
        except (RuntimeError, subprocess.TimeoutExpired):
            if time.monotonic() - heard > patience:
                raise
        time.sleep(pause)
        pause = min(1.3 * pause, 10)
    raise TimeoutError(f"no result after {most:g} s")


def run(config: dict, mesh: str | bytes, keep: bool = False, **where) -> dict[str, str]:
    """Name of a table -> its text; also "log" and "folder". `keep`: leave the folder there, for example to look at the fields.
    `where`: see `settings`."""
    there = settings(**where)
    target, ssh, scp = _connection(there)
    root, name = there["folder"], f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{time.perf_counter_ns() % 10**6}"
    folder, seconds = f"{root}/{name}", float(there["timeout"])
    config = config | {"Problem": config["Problem"] | {"Output": "out"}, "Model": config["Model"] | {"Mesh": "mesh.msh"}}
    with tempfile.TemporaryDirectory() as here:
        local = Path(here) / name
        local.mkdir()
        (local / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8", newline="\n")
        (local / "mesh.msh").write_bytes(mesh.encode() if isinstance(mesh, str) else mesh)
        _call([*ssh, f"mkdir -p {shlex.quote(root)}"], 30)
        _call([*scp, "-r", str(local), f"{target}:{root}/"], 300)
        work = f"timeout {seconds:g} {shlex.quote(there['command'])} -np {int(there['processes'])} config.json"
        # it runs there on its own, so a lost connection does no harm; the end code appears in a file
        inner = f"flock ../lock {work} > log.txt 2>&1; echo $? > code.new; mv code.new code"
        _call([*ssh, f"cd {shlex.quote(folder)} && (setsid nohup sh -c {shlex.quote(inner)} < /dev/null > /dev/null 2>&1 & echo $! > pid)"], 30)
        try:
            code = _wait([*ssh, f"cat {shlex.quote(folder)}/code 2> /dev/null; true"], seconds + 3600)  # may wait for another run
        except KeyboardInterrupt:  # the whole session: timeout and mpirun make groups of their own
            _call([*ssh, f"pkill -s $(cat {shlex.quote(folder)}/pid); true"], 30)  # it may have ended just now
            raise
        log = _call([*ssh, f"cat {shlex.quote(folder)}/log.txt"], 60)
        if code:
            why = f"stopped after {seconds:g} s, the timeout" if code == 124 else f"ended with {code}"
            raise RuntimeError(f"Palace {why}. The folder {folder} is left there.\n{log[-3000:]}")
        _call([*scp, f"{target}:{folder}/out/*.csv", str(local)], 60)
        tables = {p.name: p.read_text(encoding="utf-8") for p in local.glob("*.csv")}
    if not keep:
        _call([*ssh, f"rm -r {shlex.quote(folder)}"], 30)
    return tables | {"log": log, "folder": folder}


def read_s(table: str) -> tuple[np.ndarray, ...]:
    """Frequencies in hertz and the columns of port-S.csv as complex numbers: S11, S21, ..."""
    rows = np.atleast_2d(np.array([[float(v) for v in line.split(",")] for line in table.strip().splitlines()[1:]]))
    return (rows[:, 0] * 1e9, *(10 ** (rows[:, n] / 20) * np.exp(1j * np.radians(rows[:, n + 1])) for n in range(1, rows.shape[1], 2)))


def simulate(structure: Structure, freq_hz, height: float, order: int = 3, step: float = 4e-3, **where):
    """S11 and S21 of the TE10 mode, as `hplane.s_parameters`. The sign of S21 is free: Palace chooses the direction of the field at
    every port on its own. `where`: see `settings`."""
    return _simulated(task(structure, freq_hz, height, order, step), freq_hz, where)


def simulate_stripline(board: Stripline, freq_hz, order: int = 2, step: float = 3e-3, finest: float = 1e-4, **where):
    """S11 and S21 between the strips at the two ports; the phases include the strips up to the ends of the box."""
    return _simulated(stripline_task(board, freq_hz, order, step, finest), freq_hz, where)


def _simulated(ready: tuple[dict, str], freq_hz, where: dict):
    freq = np.atleast_1d(np.asarray(freq_hz, float))
    f, s11, s21 = read_s(run(*ready, **where)["port-S.csv"])
    if f.size != freq.size or not np.allclose(f, freq, rtol=1e-6):
        raise RuntimeError("Palace calculated other frequencies than asked, they must rise")
    return s11, s21
