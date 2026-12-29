"""Palace (three-dimensional finite elements, by AWS) on another computer, over SSH.

`simulate` takes the waveguide structures of HPlane without ellipses and gives the same S11 and S21: a check of HPlane by
a program written by others. `box_mesh` and `run` are for any task: a mesh of boxes, a Palace configuration, the tables it wrote.

Where Palace is and how much of that computer to use: `palace.default.json` next to this file has the defaults;
`palace.local.json` has your own values: in the root of the repository, not in git, or, if the package is installed, in the folder `.on-simulators`
of your home; the environment variable PALACE_SETTINGS names another file. Named arguments (`host="192.168.0.7"`) are stronger than both.

    host, user, port    address, name and port of SSH; without a user SSH decides itself
    command             full path of the program `palace` there
    folder              where the runs go, from the home folder there
    processes           MPI processes, best as many as real cores
    timeout             seconds for the solver, if nothing is said about the expected time
    poweroff            command that switches that computer off, for `shutdown`

SSH must log in by key, without questions.

The runs stand in a queue on that computer and go one at a time, also without the connection (`palace_queue.sh`):

    name = submit(*task(filter, freq, height), label="filter", expected=60)    returns at once
    status()                                                                   all runs there
    tables = result(name)                                                      waits, brings the tables, removes the run
    cancel(name)
    shutdown()                                                                 switches that computer off when no run is left

`expected`: your estimate in seconds; the run is stopped after twice this time. `run` and `simulate` do all this and wait."""
import io
import json
import os
import shlex
import re
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .nested import HALVES, nested_mesh
from .structure import Structure

VERSION = 2  # goes up when results change; also in the card
ROOT = Path(__file__).parents[2]
QUEUE = Path(__file__).with_name("palace_queue.sh")
DEFAULTS = Path(__file__).with_name("palace.default.json")
OWN = Path(os.environ.get("PALACE_SETTINGS") or (ROOT if (ROOT / "pyproject.toml").is_file() else Path.home() / ".on-simulators") / "palace.local.json")
PORT_1, PORT_2, WALL, MIRROR = 1, 2, 3, 4  # attributes of the boundary; MIRROR: the middle plane of a stripline


@dataclass(frozen=True)
class Rectangle:
    """Seen from the top, metres."""

    x1: float
    x2: float
    y1: float
    y2: float


@dataclass(frozen=True)
class Mitre:
    """A slanted cut of an outer corner of a strip: the metal in the triangle from the corner x, y to x + dx and to y + dy is away."""

    x: float
    y: float
    dx: float  # negative if the strip goes to the left from the corner
    dy: float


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
    mitres: list[Mitre] = field(default_factory=list)
    shapes: list[list[tuple[float, float]]] = field(default_factory=list)  # more metal: corners x, y of polygons, for `shapes_task` only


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


def tetrahedra(board: Stripline, step: float = 3e-3, finest: float = 1e-4, growth: float = 0.5) -> str:
    """Gmsh 2.2 text of the upper half of the board, with the attributes of `stripline_task`; needs the package gmsh. The elements are
    `finest` at the edges of the strips and grow by `growth` of the distance to them, up to `step`: only there, not across the board.
    For straight strips boxes are better (see BACKLOG.md); this is a start for round and slanted shapes."""
    import gmsh
    box, top, thick = board.box, 1e3 * board.height / 2, 1e3 * board.thickness / 2
    if thick <= 0:
        raise ValueError("strips without thickness are possible only with boxes")
    gmsh.initialize(["-v", "0"], interruptible=False)  # else it fails outside of the main thread
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ

        def block(r: Rectangle, height: float):
            return 3, occ.addBox(1e3 * r.x1, 1e3 * r.y1, 0, 1e3 * (r.x2 - r.x1), 1e3 * (r.y2 - r.y1), height)
        def prism(corners):
            points = [occ.addPoint(1e3 * x, 1e3 * y, 0) for x, y in corners]
            sides = [occ.addLine(a, b) for a, b in zip(points, points[1:] + points[:1])]
            return next(e for e in occ.extrude([(2, occ.addPlaneSurface([occ.addCurveLoop(sides)]))], 0, 0, thick) if e[0] == 3)
        if board.mitres:
            raise ValueError("no mitres here, draw the strip as one of `shapes`")
        metal = [*(block(r, thick) for r in board.strips), *map(prism, board.shapes), *(block(r, top) for r in board.vias)]
        air, _ = occ.cut([block(box, top)], metal)
        occ.synchronize()
        ends, eps = (1e3 * box.x1, 1e3 * box.x2), 1e-5
        groups, edges = {PORT_1: [], PORT_2: [], WALL: [], MIRROR: []}, []
        for _, face in gmsh.model.getBoundary(air, oriented=False):
            x1, _, z1, x2, _, z2 = gmsh.model.getBoundingBox(2, face)
            at = PORT_1 if abs(x2 - ends[0]) < eps else PORT_2 if abs(x1 - ends[1]) < eps else MIRROR if abs(z2) < eps else WALL
            groups[at].append(face)
        for _, curve in gmsh.model.getEntities(1):
            x1, y1, z1, x2, y2, z2 = gmsh.model.getBoundingBox(1, curve)
            outer = [abs(a - b) < eps for a, b in ((x2, ends[0]), (x1, ends[1]), (y2, 1e3 * box.y1), (y1, 1e3 * box.y2), (z1, top))]
            on_strip = abs(z1 - thick) < eps and abs(z2 - thick) < eps
            if on_strip or z2 - z1 > thick + eps and not any(outer):  # the vertical ones are those of the vias
                edges.append(curve)
        for attribute, faces in groups.items():
            gmsh.model.addPhysicalGroup(2, faces, attribute)
        gmsh.model.addPhysicalGroup(3, [v for _, v in air], 1)
        field = gmsh.model.mesh.field
        distance, size = field.add("Distance"), field.add("MathEval")
        field.setNumbers(distance, "CurvesList", edges)
        field.setNumber(distance, "Sampling", max(20, int(np.ceil(4 * max(ends[1] - ends[0], 1e3 * (box.y2 - box.y1)) / (1e3 * finest)))))
        field.setString(size, "F", f"min({1e3 * step}, {1e3 * finest} + {growth} * F{distance})")
        field.setAsBackgroundMesh(size)
        for name in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
            gmsh.option.setNumber(name, 0)
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "mesh.msh"
            gmsh.write(str(file))
            return file.read_text(encoding="utf-8")
    finally:
        gmsh.finalize()


def _edges(plan: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Edges of the metal seen from the top, `plan[i, j]` between the lines. Two tables, of those across x and across y: place, from, to."""
    out = []
    for p, along, across in ((plan, x, y), (plan.T, y, x)):
        rows = []
        for i in np.flatnonzero((p[1:] != p[:-1]).any(axis=1)):
            change = np.diff(np.concatenate([[0], (p[i] != p[i + 1]).astype(int), [0]]))
            rows += [(along[i + 1], across[a], across[b]) for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1))]
        out.append(np.array(rows).reshape(-1, 3))
    return out


def _cells(axes, edges, thick: float, step: float, finest: float):
    """The rule of `lines` for the boxes of `nested_mesh`, but with the true distance to the edges of the strips, not along one axis only."""
    def gap(low, high, a, b):  # between two intervals
        return np.maximum(0, np.maximum(a - high, low - b))

    def wanted(box, axis: int) -> float:
        low, high = ([v[side[end]] for v, side in zip(axes, box)] for end in (0, 1))
        at = low[axis] + (high[axis] - low[axis]) * (np.arange(32) + 0.5) / 32
        if axis < 2:
            place, a, b = edges[axis].T
            aside = np.hypot(gap(low[1 - axis], high[1 - axis], a, b), max(0, low[2] - thick))
            far = np.hypot(at[:, None] - place, aside).min(axis=1, initial=np.inf)
        else:
            aside = min(np.hypot(gap(low[d], high[d], e[:, 0], e[:, 0]), gap(low[1 - d], high[1 - d], e[:, 1], e[:, 2])).min(initial=np.inf)
                        for d, e in enumerate(edges))
            far = np.hypot(at - thick, aside)
        return (high[axis] - low[axis]) * np.mean(1 / np.minimum(step, finest + 0.5 * far))
    return wanted


def _mirrored(x, y, mitres: list[Mitre], tolerance: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Lines added so that every mitre goes from corner to corner of the cells: a line that crosses it in x has a partner in y."""
    lists = [sorted(x), sorted(y)]
    while True:
        more = [[], []]
        for m in mitres:
            sides = ((m.x, m.dx), (m.y, m.dy))
            for d, ((a, da), (b, db)) in enumerate((sides, sides[::-1])):
                for v in lists[d]:
                    part = (v - a) / da
                    if -1e-9 <= part <= 1 + 1e-9:
                        partner = b + (1 - part) * db
                        if min(abs(partner - w) for w in lists[1 - d] + more[1 - d]) > tolerance:
                            more[1 - d].append(partner)
        if not any(more):
            return np.array(lists[0]), np.array(lists[1])
        lists = [sorted(a + b) for a, b in zip(lists, more)]


def _slanted(x, y, mitres: list[Mitre]) -> np.ndarray:
    """For `nested_mesh`: which cells a mitre cuts, and from which corner to which."""
    kind = np.zeros((len(x) - 1, len(y) - 1), int)
    for m in mitres:
        for i in np.flatnonzero(abs(((x[1:] + x[:-1]) / 2 - m.x) / m.dx - 0.5) < 0.5):
            low, high = sorted(m.y + (1 - (x[k] - m.x) / m.dx) * m.dy for k in (i, i + 1))
            j = int(np.argmin(abs(y - low)))
            if abs(y[j] - low) > 1e-8 or abs(y[j + 1] - high) > 1e-8 or kind[i, j]:
                raise RuntimeError("a mitre misses the corners of the cells")
            kind[i, j] = 2 if m.dx * m.dy > 0 else 1
    return kind


def stripline_task(board: Stripline, freq_hz, order: int = 2, step: float = 3e-3, finest: float = 1e-4, nested: bool = True) -> tuple[dict, str]:
    """Configuration and mesh of a printed circuit. Only the upper half is calculated, the field is a mirror image below. `finest`: distance
    of the grid lines at the edges of the strips. `nested`: small boxes only near the strips, not from wall to wall (see `nested.py`); mitres need it."""
    box, top = board.box, board.height / 2
    metal = [*board.strips, *board.vias]
    if any(r.x1 < box.x1 - 1e-12 or r.x2 > box.x2 + 1e-12 or r.y1 <= box.y1 or r.y2 >= box.y2 for r in metal):
        raise ValueError("a strip outside of the box")
    for wall, side in ((box.x1, "x1"), (box.x2, "x2")):
        if sum(abs(getattr(r, side) - wall) < 1e-12 for r in board.strips) != 1:
            raise ValueError("exactly one strip must reach every port")
    if board.shapes:
        raise ValueError("shapes need shapes_task")
    if board.mitres and not nested:
        raise ValueError("mitres need nested boxes")
    edge_x = {v for r in metal for v in (r.x1, r.x2)} - {box.x1, box.x2}
    edge_y, thick = {v for r in metal for v in (r.y1, r.y2)}, board.thickness / 2
    edge_x, edge_y = _mirrored(edge_x | {v for m in board.mitres for v in (m.x, m.x + m.dx)}, edge_y | {v for m in board.mitres for v in (m.y, m.y + m.dy)}, board.mitres)
    x, y = lines([box.x1, box.x2, *edge_x], step, edge_x, finest / step), lines([box.y1, box.y2, *edge_y], step, edge_y, finest / step)
    x, y = _mirrored(x, y, board.mitres)
    z = lines([0, thick, top], step, {thick}, finest / step)
    cx, cy, cz = ((v[1:] + v[:-1]) / 2 for v in (x, y, z))

    def covered(rectangles, px, py) -> np.ndarray:
        return np.any([(px > r.x1) & (px < r.x2) & (py > r.y1) & (py < r.y2) for r in rectangles] or [np.zeros(np.broadcast(px, py).shape, bool)], axis=0)

    def strip(px, py) -> np.ndarray:
        """Metal in the layer of the strips."""
        away = [((px - m.x) / m.dx > 0) & ((py - m.y) / m.dy > 0) & ((px - m.x) / m.dx + (py - m.y) / m.dy < 1) for m in board.mitres]
        return covered(board.strips, px, py) & ~np.any(away or [False], axis=0) | covered(board.vias, px, py)

    def layers(px, py) -> np.ndarray:
        return np.where(covered(board.vias, px, py)[:, :, None] | strip(px, py)[:, :, None] & (cz < thick), 0, 1)
    material = layers(cx[:, None], cy[None, :])

    def boundary(centre):
        px, py, pz = 1e-3 * centre.T
        below = (pz < 1e-12) & ~strip(px, py)
        return np.select([below, px < box.x1 + 1e-12, px > box.x2 - 1e-12], [MIRROR, PORT_1, PORT_2], WALL)
    material_of = [{"Attributes": [1], "Permeability": 1.0, "Permittivity": board.er, "LossTan": board.tan_d}]
    config = _config(material_of, freq_hz, order, board.sigma)
    config["Boundaries"]["PMC"] = {"Attributes": [MIRROR]}
    # boxes at the edges are long and thin, the default preconditioner then needs many steps
    config["Solver"]["Linear"] |= {"Type": "SuperLU", "ComplexCoarseSolve": True}
    if nested:
        kind, halves = _slanted(x, y, board.mitres), [material.copy(), material.copy()]
        for i, j in zip(*np.nonzero(kind)):
            for m, triangle in zip(halves, HALVES[kind[i, j]]):
                px, py = (np.array([[np.mean([v[a + c[d]] for c in triangle])]]) for d, (v, a) in enumerate(((x, i), (y, j))))
                m[i, j] = layers(px, py)[0, 0]
        wanted = _cells((x, y, z), _edges(strip(cx[:, None], cy[None, :]), x, y), thick, step, finest)
        return config, nested_mesh(1e3 * x, 1e3 * y, 1e3 * z, halves[0], boundary, wanted, (PORT_1, PORT_2), (kind, halves[1]))
    return config, box_mesh(1e3 * x, 1e3 * y, 1e3 * z, material, boundary)


def shapes_task(board: Stripline, freq_hz, order: int = 2, step: float = 3e-3, finest: float = 1e-4, growth: float = 0.5) -> tuple[dict, str]:
    """As `stripline_task`, for a board with `shapes`: tetrahedra instead of boxes. Slower than boxes at the same accuracy."""
    config = _config([{"Attributes": [1], "Permeability": 1.0, "Permittivity": board.er, "LossTan": board.tan_d}], freq_hz, order, board.sigma)
    config["Boundaries"]["PMC"] = {"Attributes": [MIRROR]}
    config["Solver"]["Linear"] |= {"Type": "SuperLU", "ComplexCoarseSolve": True}
    return config, tetrahedra(board, step, finest, growth)


def _call(command: list[str], timeout: float, data: bytes = b"") -> bytes:
    done = subprocess.run(command, capture_output=True, timeout=timeout, input=data)
    if done.returncode:
        raise RuntimeError(f"{command[0]} ended with {done.returncode}:\n{(done.stdout + done.stderr).decode(errors='replace')[-3000:]}")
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


def _there(there: dict, command: str, timeout: float = 30, data: bytes = b"") -> bytes:
    """What the shell command writes on that computer."""
    target = f"{there['user']}@{there['host']}" if there["user"] else there["host"]
    return _call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", str(there["port"]), target, command], timeout, data)


def _queue(there: dict, action: str, name: str = "", timeout: float = 30) -> bytes:
    if name and not re.fullmatch(r"\d[\d-]+", name):
        raise ValueError(f"not a name of a run: {name}")
    got = _there(there, f"cd {shlex.quote(there['folder'])} 2> /dev/null && [ -e queue.sh ] || exit 0; sh ./queue.sh {action} {name}", timeout)
    if name and got.strip() in (b"gone", b""):
        if got or action == "result":
            raise LookupError(f"there is no run {name}, it was cancelled or removed")
    return got


def version(**where) -> str:
    """What answers there: also a check of the connection."""
    there = settings(**where)
    command = f"hostname; nproc; {shlex.quote(there['command'])} --version 2>&1 | grep -E 'Palace version|not found|No such'"
    return _there(there, command, 60).decode(errors="replace").strip()


def submit(config: dict, mesh: str | bytes, label: str = "", expected: float | None = None, **where) -> str:
    """Puts a run into the queue and returns its name. `expected`: seconds, the limit is twice as much and is stronger than `timeout`.
    `where`: see `settings`."""
    there = settings(**where)
    name = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}"
    limit = 2 * expected if expected else float(there["timeout"])
    config = config | {"Problem": config["Problem"] | {"Output": "out"}, "Model": config["Model"] | {"Mesh": "mesh.msh"}}
    files = {"queue.new": QUEUE.read_text(encoding="utf-8"), "config.json": json.dumps(config, indent=1), "mesh.msh": mesh,
             "command": f"exec timeout {limit:g} {shlex.quote(there['command'])} -np {int(there['processes'])} config.json\n",
             "limit": f"{limit:.0f}\n", "label": " ".join(label.split()) + "\n"}
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz", compresslevel=1) as tar:
        for file, content in files.items():
            content = content.encode() if isinstance(content, str) else content
            info = tarfile.TarInfo(file)
            info.size, info.mtime = len(content), int(time.time())
            tar.addfile(info, io.BytesIO(content))
    root = shlex.quote(there["folder"])
    # the script is replaced at once, a running one is not disturbed
    _there(there, f"mkdir -p {root} && cd {root} && mkdir {name} && tar xzf - -C {name} && mv {name}/queue.new queue.sh && sh ./queue.sh add {name}",
           300, archive.getvalue())
    return name


def status(**where) -> list[dict]:
    """The runs there in the order of the queue. `state`: queued, running, done, failed, timeout, cancelled (it is being stopped) or
    lost (three starts without an end); `starts` is more than one after a restart of that computer. After `shutdown` the last row has the
    name "shutdown": queued, or failed if the command did not work."""
    rows = [line.split("\t") for line in _queue(settings(**where), "status").decode(errors="replace").splitlines()]
    names = {"0": "done", "124": "timeout"}
    return [{"name": name, "state": names.get(state, "failed" if state.isdigit() else state), "seconds": int(seconds), "limit": int(limit),
             "starts": int(starts), "label": label} for name, state, seconds, limit, starts, label in rows]


def cancel(name: str, **where) -> bool:
    """Stops the run or takes it out of the queue; False if it had ended before."""
    return _queue(settings(**where), "cancel", name).strip() != b"ended"


def remove(name: str, **where) -> None:
    """Deletes a run that has ended."""
    if _queue(settings(**where), "remove", name).strip() == b"waiting":
        raise RuntimeError(f"{name} has not ended, cancel it first")


def shutdown(delay: float = 60, **where) -> None:
    """Switches that computer off when no run is left, also runs added later, and `delay` seconds have passed. The results stay there on the
    disk until `result` brings them. A restart of that computer or `stay_on` calls it off. The command is the setting `poweroff`; by
    default sudo must allow it without a password."""
    there = settings(**where)
    command, root = there["poweroff"], shlex.quote(there["folder"])
    if "\n" in command or not command.strip():
        raise ValueError("poweroff has to be one line")
    if command.startswith("sudo -n "):
        try:
            _there(there, f"sudo -n -l {command.removeprefix('sudo -n ')}")
        except RuntimeError as e:
            raise RuntimeError(f"{there['host']} does not let itself be switched off without a password: {command}. See the README.") from e
    _there(there, f"mkdir -p {root} && cd {root} && cat > queue.new && mv queue.new queue.sh && sh ./queue.sh off {max(0, round(delay))} {shlex.quote(command)}",
           data=QUEUE.read_text(encoding="utf-8").encode())


def stay_on(**where) -> bool:
    """Calls `shutdown` off; False if there was none."""
    return _queue(settings(**where), "on").strip() == b"kept"


def _wait(there: dict, name: str, most: float | None, patience: float = 900) -> str:
    """The code of the end. The connection may be lost for up to `patience` seconds, enough for a restart of that computer."""
    began = heard = time.monotonic()
    pause = 0.5
    while most is None or time.monotonic() - began < most:
        try:
            if answer := _queue(there, "poll", name).strip():
                return answer.decode()
            heard = time.monotonic()
        except (RuntimeError, subprocess.TimeoutExpired):
            if time.monotonic() - heard > patience:
                raise
        time.sleep(pause)
        pause = min(1.3 * pause, 10)
    raise TimeoutError(f"{name} has not ended after {most:g} s, it goes on there")


def result(name: str, keep: bool = False, wait: float | None = None, **where) -> dict[str, str]:
    """Name of a table -> its text; also "log" and "folder". Waits for the end, at most `wait` seconds. `keep`: leave the folder there, for
    example to look at the fields; a failed run is always left."""
    there = settings(**where)
    folder, code = f"{there['folder']}/{name}", _wait(there, name, wait)
    if code == "lost":
        raise RuntimeError(f"Palace started three times and never ended, did the computer restart? The folder {folder} is left there.")
    with tarfile.open(fileobj=io.BytesIO(_queue(there, "result", name, 300))) as tar:
        tables = {Path(m.name).name: tar.extractfile(m).read().decode(errors="replace") for m in tar if m.isfile()}
    log = tables.pop("log.txt")
    if code != "0":
        limit = _there(there, f"cat {shlex.quote(folder)}/limit").decode().strip()
        why = f"stopped after {limit} s, the timeout" if code == "124" else f"ended with {code}"
        raise RuntimeError(f"Palace {why}. The folder {folder} is left there.\n{log[-3000:]}")
    if not keep:
        remove(name, **where)
    return tables | {"log": log, "folder": folder}


def run(config: dict, mesh: str | bytes, keep: bool = False, label: str = "", expected: float | None = None, **where) -> dict[str, str]:
    """`submit` and `result`; an interruption cancels the run."""
    name = submit(config, mesh, label, expected, **where)
    try:
        return result(name, keep, **where)
    except KeyboardInterrupt:
        cancel(name, **where)
        raise


def read_s(table: str) -> tuple[np.ndarray, ...]:
    """Frequencies in hertz and the columns of port-S.csv as complex numbers: S11, S21, ..."""
    rows = np.atleast_2d(np.array([[float(v) for v in line.split(",")] for line in table.strip().splitlines()[1:]]))
    return (rows[:, 0] * 1e9, *(10 ** (rows[:, n] / 20) * np.exp(1j * np.radians(rows[:, n + 1])) for n in range(1, rows.shape[1], 2)))


def _columns(table: str) -> tuple[list[str], np.ndarray]:
    head, *rows = table.strip().splitlines()
    return [h.strip() for h in head.split(",")], np.array([[float(v) for v in r.split(",")] for r in rows]).reshape(len(rows), -1)


def read_ports(table: str) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Frequencies in hertz and {(to, from): complex S} of port-S.csv, by the names of its columns: any number of ports, one or more of them excited."""
    names, rows = _columns(table)
    found = {}
    for n, name in enumerate(names):
        if m := re.search(r"S\[(\d+)\]\[(\d+)\]", name):
            found.setdefault((int(m[1]), int(m[2])), {})["arg" in name.lower()] = rows[:, n]
    return rows[:, 0] * 1e9, {k: 10 ** (v[False] / 20) * np.exp(1j * np.radians(v[True])) for k, v in found.items()}


def read_modes(table: str) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies in hertz and Q of the resonances in eig.csv."""
    names, rows = _columns(table)
    at = lambda word: next(n for n, name in enumerate(names) if name.startswith(word))
    return rows[:, at("Re{f}")] * 1e9, rows[:, at("Q")]


def simulate(structure: Structure, freq_hz, height: float, order: int = 3, step: float = 4e-3, **where):
    """S11 and S21 of the TE10 mode, as `hplane.s_parameters`. The sign of S21 is free: Palace chooses the direction of the field at
    every port on its own. `where`: `label` and `expected` of `submit`, and `settings`."""
    return _simulated(task(structure, freq_hz, height, order, step), freq_hz, where)


def simulate_stripline(board: Stripline, freq_hz, order: int = 2, step: float = 3e-3, finest: float = 1e-4, nested: bool = True, **where):
    """S11 and S21 between the strips at the two ports; the phases include the strips up to the ends of the box. `where`: as in `simulate`."""
    return _simulated(stripline_task(board, freq_hz, order, step, finest, nested), freq_hz, where)


def _simulated(ready: tuple[dict, str], freq_hz, where: dict):
    freq = np.atleast_1d(np.asarray(freq_hz, float))
    f, s11, s21 = read_s(run(*ready, **where)["port-S.csv"])
    if f.size != freq.size or not np.allclose(f, freq, rtol=1e-6):
        raise RuntimeError("Palace calculated other frequencies than asked, they must rise")
    return s11, s21
