"""The mesh is read here as MFEM does it: hanging corners are found by their parents only, never by coordinates."""
import numpy as np
import pytest

from on_simulators import palace
from on_simulators.nested import FACES, cuts

MM = 1e-3
R = palace.Rectangle
EDGES = [(0, 1), (1, 2), (3, 2), (0, 3), (4, 5), (5, 6), (7, 6), (4, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def ring(thickness=0.035):
    """Two strips side by side, a corner and a via: small things far from each other."""
    strips = [R(0, 12, 5, 5.5), R(11.5, 12, 5, 12), R(4, 20, 4.4, 4.9)]
    return palace.Stripline(box=R(0, 20 * MM, 0, 15 * MM), height=1.6 * MM, thickness=thickness * MM, er=2.2,
                            strips=[R(*(v * MM for v in (r.x1, r.x2, r.y1, r.y2))) for r in strips],
                            vias=[R(4.1 * MM, 4.4 * MM, 4.5 * MM, 4.8 * MM)])


class Mesh:
    def __init__(self, text):
        assert text.startswith("MFEM NC mesh v1.1\n")
        words = text.split("\n")
        at = {name: words.index(name) for name in ("elements", "boundary", "vertex_parents", "coordinates")}

        def rows(name, skip=2):
            n = int(words[at[name] + 1])
            return [r.split() for r in words[at[name] + skip:at[name] + skip + n]]
        elements = [[int(v) for v in r] for r in rows("elements")]
        self.halves = {n: e[4:] for n, e in enumerate(elements) if e[3]}
        self.leaves = {n: e[4:] for n, e in enumerate(elements) if not e[3]}
        self.outer = {frozenset(map(int, r[2:])): int(r[0]) for r in rows("boundary")}
        self.node = {}
        self.points = [np.array(r, float) for r in rows("coordinates", 3)]
        parents = {int(r[0]): (int(r[1]), int(r[2]), float(r[3])) for r in rows("vertex_parents")}
        assert sorted(parents) == list(range(len(self.points), len(self.points) + len(parents)))  # first those with coordinates

        def point(i):
            if i < len(self.points):
                return self.points[i]
            a, b, s = parents[i]
            assert a < b and 0 < s < 1
            return (1 - s) * point(a) + s * point(b)
        self.points = np.array([point(i) for i in range(len(self.points) + len(parents))])
        for i, (a, b, _) in parents.items():
            assert (a, b) not in self.node
            self.node[a, b] = i
        self.edges = {tuple(sorted((c[a], c[b]))) for c in self.leaves.values() for a, b in EDGES}
        self.faces = {}
        for n, c in self.leaves.items():
            for f in FACES:
                self.faces.setdefault(frozenset(c[k] for k in f), []).append((n, [c[k] for k in f]))

    def middle(self, a, b):
        """As the table of nodes in MFEM: a hanging corner, or only an edge."""
        key = tuple(sorted((a, b)))
        return self.node.get(key, key if key in self.edges else None)

    def parts(self, v, level=0):
        """The small faces on a large one, as NCMesh::TraverseQuadFace."""
        if level and frozenset(v) in self.faces:
            return [frozenset(v)]
        e = [self.node.get(tuple(sorted((v[k], v[(k + 1) % 4])))) for k in range(4)]
        upright = e[0] is not None and e[2] is not None and self.middle(e[0], e[2]) is not None
        level_ = e[1] is not None and e[3] is not None and self.middle(e[1], e[3]) is not None
        assert not (upright and level_)
        if upright:
            return self.parts([v[0], e[0], e[2], v[3]], level + 1) + self.parts([e[0], v[1], v[2], e[2]], level + 1)
        if level_:
            return self.parts([v[0], v[1], e[1], e[3]], level + 1) + self.parts([e[3], e[1], v[2], v[3]], level + 1)
        return []

    def edge_parts(self, a, b, level=0):
        m = self.node.get(tuple(sorted((a, b))))
        own = {tuple(sorted((a, b)))} if level and tuple(sorted((a, b))) in self.edges else set()
        return own if m is None else own | self.edge_parts(a, m, level + 1) | self.edge_parts(m, b, level + 1)

    def area(self, face):
        p = self.points[self.faces[face][0][1]]
        return np.linalg.norm(np.cross(p[1] - p[0], p[3] - p[0]))


def check(mesh: Mesh) -> dict:
    p = mesh.points
    assert len({tuple(np.round(v, 9)) for v in p}) == len(p)
    halves = [h for half in mesh.halves.values() for h in half]
    assert len(halves) == len(set(halves))
    roots = len(mesh.halves) + len(mesh.leaves) - len(halves)
    assert min(halves) >= roots  # the roots come first
    volume = 0
    for c in mesh.leaves.values():
        v = np.linalg.det(p[c][[1, 3, 4]] - p[c][0])
        assert v > 0
        volume += v
    # every face: two boxes, or a wall, or a part of a large face, or a large face with parts all over it
    small = {}
    for face, owners in mesh.faces.items():
        parts = mesh.parts(owners[0][1])
        assert len(owners) == 1 or not parts
        if parts:
            assert sum(map(mesh.area, parts)) == pytest.approx(mesh.area(face))
            for q in parts:
                assert q not in small
                small[q] = face
    for face, owners in mesh.faces.items():
        assert (len(owners) == 2) + (face in mesh.outer) + (face in small) + bool(mesh.parts(owners[0][1])) == 1
    # every corner on an edge is known to this edge
    ends = np.array(sorted(mesh.edges))
    for a, b in ends:
        d = int(np.argmax(abs(p[b] - p[a])))
        others = [e for e in range(3) if e != d]
        low, high = sorted((p[a][d], p[b][d]))
        on = np.flatnonzero(np.all(abs(p[:, others] - p[a][others]) < 1e-9, axis=1) & (p[:, d] > low + 1e-9) & (p[:, d] < high - 1e-9))
        assert set(on) <= {v for e in mesh.edge_parts(a, b) for v in e}
    areas = {}
    for face, a in mesh.outer.items():
        areas[a] = areas.get(a, 0) + mesh.area(face)
    return {"volume": volume, "areas": areas}


def graded(board):
    """The same numbers of the graded mesh."""
    rows = palace.stripline_task(board, 1e9)[1].splitlines()
    n, m = rows.index("$Nodes"), rows.index("$Elements")
    p = np.array([[float(v) for v in r.split()[1:]] for r in rows[n + 2:rows.index("$EndNodes")]])
    volume, areas, boxes = 0, {}, 0
    for r in rows[m + 2:rows.index("$EndElements")]:
        _, kind, _, a, _, *at = map(int, r.split())
        c = p[np.array(at) - 1]
        if kind == 5:
            volume, boxes = volume + np.linalg.det(c[[1, 3, 4]] - c[0]), boxes + 1
        else:
            areas[a] = areas.get(a, 0) + np.linalg.norm(np.cross(c[1] - c[0], c[3] - c[0]))
    return {"volume": volume, "areas": areas}, boxes


def test_cuts():
    c = cuts(np.array([0, 1, 2, 4, 8.0]))
    assert c == {(0, 4): 3, (0, 3): 2, (0, 2): 1}


@pytest.mark.parametrize("thickness", [0.035, 0])
def test_nested_mesh(thickness):
    board = ring(thickness)
    config, text = palace.stripline_task(board, 1e9, nested=True)
    mesh, (same, boxes) = Mesh(text), graded(board)
    found = check(mesh)
    assert found["volume"] == pytest.approx(same["volume"])
    assert found["areas"] == {a: pytest.approx(v) for a, v in same["areas"].items()}
    assert len(mesh.leaves) < 0.6 * boxes
    hanging = set(mesh.node.values())
    assert not any(face & hanging for face, a in mesh.outer.items() if a in (palace.PORT_1, palace.PORT_2))
    assert config == palace.stripline_task(board, 1e9)[0]
