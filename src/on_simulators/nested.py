"""A mesh of boxes where small boxes lie inside of large ones, for Palace.

    uniform    equal boxes
    graded     lines from wall to wall, denser where the field changes fast: `palace.box_mesh`
    nested     the boxes of the graded mesh, glued together where small ones are not needed: `nested_mesh`

Corners of small boxes then hang on the faces and edges of large ones. The format of Gmsh cannot say this, that of MFEM (the library
under Palace) can: "MFEM NC mesh v1.1", with the halves of every box and the two ends of the edge on which a corner hangs.

Every axis has one tree of cuts, the same for all boxes: a box ends only where the tree cuts. So two neighbours either fit or one side is
divided further, as MFEM needs it."""
import numpy as np

CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FACES = [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]  # of the corners, as MFEM has them
Box = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]  # first and last line in x, y, z


def cuts(line: np.ndarray) -> dict[tuple[int, int], int]:
    """Where an interval between two lines is cut: at the line nearest to its middle."""
    out, todo = {}, [(0, len(line) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a > 1:
            inner = line[a + 1:b]
            m = a + 1 + int(np.argmin(abs(inner - (line[a] + line[b]) / 2)))
            out[a, b] = m
            todo += [(a, m), (m, b)]
    return out


class _Tree:
    """Boxes and their halves. `boxes[n]`, `halves[n]`: None or (axis, low, high), `parent[n]`."""

    def __init__(self, axes, material: np.ndarray, wanted):
        self.cut, self.material = [cuts(v) for v in axes], material
        self.boxes, self.halves, self.parent = [tuple((0, len(v) - 1) for v in axes)], [None], [-1]
        todo = [0]
        while todo:
            n = todo.pop()
            box, inside = self.boxes[n], self.inside(n)
            if inside.max() == 0:
                continue
            free = [d for d in range(3) if box[d][1] - box[d][0] > 1]
            cells = {d: wanted(box, d) for d in free}
            if inside.min() != inside.max():
                free = [d for d in free if np.diff(inside, axis=d).any()]
            else:
                free = [d for d in free if cells[d] > 1 + 1e-6]
            if free:
                todo += self.split(n, max(free, key=cells.get))

    def inside(self, n: int) -> np.ndarray:
        return self.material[tuple(slice(*side) for side in self.boxes[n])]

    def split(self, n: int, axis: int) -> tuple[int, int]:
        box = self.boxes[n]
        a, b = box[axis]
        m = self.cut[axis][a, b]
        for side in ((a, m), (m, b)):
            self.boxes.append((*box[:axis], side, *box[axis + 1:]))
            self.halves.append(None)
            self.parent.append(n)
        self.halves[n] = axis, len(self.boxes) - 2, len(self.boxes) - 1
        return self.halves[n][1:]

    def leaves(self) -> list[int]:
        return [n for n, h in enumerate(self.halves) if h is None and self.inside(n).max() > 0]

    def fill(self, around: np.ndarray, kind: int) -> bool:
        """Continue every line that ends inside of the walls of this `kind` up to their borders. True if something was divided."""
        there = {}  # box: axis across the wall
        for n in self.leaves():
            for d in range(3):
                beside = [[side[0] + 1] * 2 for side in self.boxes[n]]
                beside[d] = [self.boxes[n][d][0], self.boxes[n][d][1] + 1]
                if (around[tuple(beside)] == kind).any():
                    there[n] = d
        used = [{end for n, d in there.items() if d != e for end in self.boxes[n][e]} for e in range(3)]
        todo, before = list(there.items()), len(self.boxes)
        while todo:
            n, d = todo.pop()
            for e in range(3):
                if e != d and used[e].intersection(range(self.boxes[n][e][0] + 1, self.boxes[n][e][1])):
                    todo += [(m, d) for m in self.split(n, e)]
                    break
        return len(self.boxes) > before

    def fit(self, around: np.ndarray) -> None:
        """Divide until every face and every edge touches only one kind of surroundings, and of two faces that touch one contains the other.
        `around`: 0 for boxes, else a number of the kind of metal or wall; one layer larger than the material on every side."""
        while True:
            again, owner = {}, np.full(self.material.shape, -1)
            for n in self.leaves():
                box = self.boxes[n]
                owner[tuple(slice(*side) for side in box)] = n
                for d in range(3):
                    if box[d][1] - box[d][0] < 2:
                        continue
                    u, v = (e for e in range(3) if e != d)
                    wide = around[tuple(slice(a, b + 2) for a, b in box)]
                    shell = np.moveaxis(wide, (d, u, v), (0, 1, 2))[1:-1]
                    if (shell[1:] != shell[:-1]).any():  # the box itself is 0 everywhere
                        again[n] = d
                        break
            for d in range(3):
                layers = np.moveaxis(owner, d, 0)
                pairs = np.unique(np.stack([layers[:-1].ravel(), layers[1:].ravel()], 1), axis=0)
                u, v = (e for e in range(3) if e != d)
                for n, m in pairs[(pairs[:, 0] != pairs[:, 1]) & (pairs.min(1) >= 0)]:
                    size = [[self.boxes[k][e][1] - self.boxes[k][e][0] for e in (u, v)] for k in (n, m)]
                    if (size[0][0] - size[1][0]) * (size[0][1] - size[1][1]) < 0:
                        again.setdefault(int(n if size[0][0] > size[1][0] else m), u)
            if not again:
                return
            for n, d in again.items():
                self.split(n, d)


def _corners(box: Box) -> list[tuple[int, int, int]]:
    return [tuple(box[d][c[d]] for d in range(3)) for c in CORNERS]


def _parents(boxes: list[Box], cut, shape) -> dict:
    """The corners which hang on an edge, or on a line across a face: corner -> its two parents on the same line."""
    corners = {c for box in boxes for c in _corners(box)}
    interval = [{m: ab for ab, m in c.items()} for c in cut]
    used = [np.zeros(shape, bool) for _ in range(3)]  # parts of lines which are edges of boxes
    hang, on_face = {}, {}
    for box in boxes:
        for d in range(3):
            u, v = (e for e in range(3) if e != d)
            (a, b), at = box[d], [0, 0, 0]
            for at[u] in box[u]:
                for at[v] in box[v]:
                    part = list(at)
                    part[d] = slice(a, b)
                    used[d][tuple(part)] = True
                    for at[d] in range(a + 1, b):
                        if tuple(at) in corners and hang.setdefault(tuple(at), d) != d:
                            raise RuntimeError(f"the corner {at} hangs on two edges")
            for at[d] in box[d]:
                for at[u] in range(box[u][0] + 1, box[u][1]):
                    for at[v] in range(box[v][0] + 1, box[v][1]):
                        if tuple(at) in corners:
                            on_face[tuple(at)] = on_face.get(tuple(at), {u, v}) & {u, v}
    for c, axes in on_face.items():
        if c not in hang:
            for d in sorted(axes):
                a, b = interval[d][c[d]]
                if used[d][tuple(slice(a, b) if e == d else c[e] for e in range(3))].all():
                    hang[c] = d
                    break
            else:
                raise RuntimeError(f"no line across the face for the corner {c}")
    return {c: tuple((*c[:d], end, *c[d + 1:]) for end in interval[d][c[d]]) for c, d in hang.items()}


def nested_mesh(x, y, z, material: np.ndarray, boundary, wanted, ports=()) -> str:
    """MFEM text of boxes made of those between the lines. `material` and `boundary` as in `palace.box_mesh`.
    `wanted(box, axis)`: how many cells the box should have along the axis; it stays whole up to 1. `box`: numbers of its lines.
    `ports`: attributes of walls where no corner may hang. MFEM 4.10 takes the wave ports out as a mesh of their own and there cannot yet
    read faces divided along one axis."""
    axes = [np.asarray(v, float) for v in (x, y, z)]
    middle = [(v[1:] + v[:-1]) / 2 for v in axes]
    around = np.zeros([len(v) + 1 for v in axes], int)
    around[1:-1, 1:-1, 1:-1] = np.where(material == 0, -1, 0)
    for d in range(3):
        for end in (0, -1):
            at = list(middle)
            at[d] = axes[d][[end]]
            kinds = boundary(np.stack([v.ravel() for v in np.meshgrid(*at, indexing="ij")], 1)).reshape([len(v) for v in at])
            where = [slice(1, -1)] * 3
            where[d] = [0] if end == 0 else [around.shape[d] - 1]
            around[tuple(where)] = kinds
    tree = _Tree(axes, material, wanted)
    tree.fit(around)
    while any([tree.fill(around, kind) for kind in ports]):
        tree.fit(around)

    # boxes with metal somewhere inside are left out, their halves without it are then the roots
    whole = [False] * len(tree.boxes)
    for n in reversed(range(len(whole))):  # halves come after their box
        whole[n] = all(whole[m] for m in tree.halves[n][1:]) if tree.halves[n] else bool(tree.inside(n).max())
    roots = [n for n in range(len(whole)) if whole[n] and (tree.parent[n] < 0 or not whole[tree.parent[n]])]
    order = roots + [n for n in range(len(whole)) if whole[n] and tree.parent[n] >= 0 and whole[tree.parent[n]]]
    new = {n: i for i, n in enumerate(order)}
    leaves = [n for n in order if tree.halves[n] is None]
    boxes = [tree.boxes[n] for n in leaves]
    parents = _parents(boxes, tree.cut, [len(v) for v in axes])
    corners = sorted({c for box in boxes for c in _corners(box)}, key=lambda c: (c in parents, c[::-1]))
    number = {c: i for i, c in enumerate(corners)}

    text = ["MFEM NC mesh v1.1\n\ndimension\n3\n\nelements", str(len(order))]
    for n in order:
        half = tree.halves[n]
        if half:
            text.append(f"0 {tree.inside(n).flat[0]} 5 {1 << half[0]} {new[half[1]]} {new[half[2]]}")
        else:
            text.append(f"0 {tree.inside(n).flat[0]} 5 0 " + " ".join(str(number[c]) for c in _corners(tree.boxes[n])))
    outer, centres = [], []
    for box in boxes:
        c = _corners(box)
        for d in range(3):
            for end, step in ((0, 0), (1, 1)):
                beside = [side[0] + 1 for side in box]
                beside[d] = box[d][end] + step
                if around[tuple(beside)]:
                    face = next(f for f in FACES if all(CORNERS[k][d] == end for k in f))
                    outer.append([number[c[k]] for k in face])
                    centres.append([axes[e][box[e][end]] if e == d else axes[e][list(box[e])].mean() for e in range(3)])
    text += ["\nboundary", str(len(outer))]
    text += [f"{a} 3 {' '.join(map(str, f))}" for a, f in zip(boundary(np.array(centres)), outer)]
    if parents:
        text += ["\nvertex_parents", str(len(parents))]
        for c in corners[len(corners) - len(parents):]:
            p, q = sorted(parents[c], key=number.get)
            d = next(e for e in range(3) if p[e] != q[e])
            text.append(f"{number[c]} {number[p]} {number[q]} {(axes[d][c[d]] - axes[d][p[d]]) / (axes[d][q[d]] - axes[d][p[d]]):.17g}")
    top = corners[:len(corners) - len(parents)]
    text += ["\ncoordinates", str(len(top)), "3", *(" ".join(f"{axes[d][c[d]]:.17g}" for d in range(3)) for c in top)]
    return "\n".join([*text, "\nmfem_mesh_end\n"])
