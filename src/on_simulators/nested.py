"""A mesh of boxes where small boxes lie inside of large ones, for Palace.

    uniform    equal boxes
    graded     lines from wall to wall, denser where the field changes fast: `palace.box_mesh`
    nested     the boxes of the graded mesh, glued together where small ones are not needed: `nested_mesh`

Corners of small boxes then hang on the faces and edges of large ones. The format of Gmsh cannot say this, that of MFEM (the library
under Palace) can: "MFEM NC mesh v1.1", with the halves of every box and the two ends of the edge on which a corner hangs.

Every axis has one tree of cuts, the same for all boxes: a box ends only where the tree cuts. So two neighbours either fit or one side is
divided further, as MFEM needs it.

Where a strip has a slanted edge, seen from the top, the boxes along it are cut from corner to corner into two prisms, in all layers: a prism
fits to a box with its upright sides only."""
import numpy as np

CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FACES = [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]  # of the corners, as MFEM has them
EDGES = [(0, 1), (1, 2), (3, 2), (0, 3), (4, 5), (5, 6), (7, 6), (4, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
PRISM_FACES = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
PRISM_EDGES = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
HALVES = {1: [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))],  # of a box seen from the top, cut from corner 0, 0 to 1, 1
          2: [((0, 0), (1, 0), (0, 1)), ((1, 0), (1, 1), (0, 1))]}  # and from 1, 0 to 0, 1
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

    def __init__(self, axes, material: np.ndarray, wanted, cut):
        """`material`: any number of its own for every kind of cell, 0 is metal. `cut[i, j]`: a cell that must stay alone in its layer."""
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
            elif cut[box[0][0], box[1][0]] and inside[:, :, 0].size > 1:
                free = [d for d in free if d < 2]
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


def _corners(box: Box, half=None) -> list[tuple[int, int, int]]:
    """Of a box, or of the prism over a half of it."""
    plan = [(c[0], c[1], c[2]) for c in CORNERS] if half is None else [(*c, k) for k in (0, 1) for c in half]
    return [tuple(box[d][c[d]] for d in range(3)) for c in plan]


def _parents(elements: list[list[tuple]], cut, shape) -> dict:
    """The corners which hang on an edge, or on a line across a face: corner -> its two parents on the same line. `elements`: their corners."""
    corners = {c for element in elements for c in element}
    interval = [{m: ab for ab, m in c.items()} for c in cut]
    used = [np.zeros(shape, bool) for _ in range(3)]  # parts of lines which are edges of elements
    hang, on_face = {}, {}
    for e in elements:
        for p, q in EDGES if len(e) == 8 else PRISM_EDGES:
            along = [d for d in range(3) if e[p][d] != e[q][d]]
            if len(along) > 1:
                continue  # the slanted ones are cut nowhere
            d, at = along[0], list(e[p])
            a, b = sorted((e[p][d], e[q][d]))
            used[d][tuple(slice(a, b) if k == d else at[k] for k in range(3))] = True
            for at[d] in range(a + 1, b):
                if tuple(at) in corners and hang.setdefault(tuple(at), d) != d:
                    raise RuntimeError(f"the corner {at} hangs on two edges")
        if len(e) == 8:  # the sides of prisms are one cell wide, no corner is inside
            for d in range(3):
                u, v = (k for k in range(3) if k != d)
                at = [0, 0, 0]
                for at[d] in (e[0][d], e[6][d]):
                    for at[u] in range(e[0][u] + 1, e[6][u]):
                        for at[v] in range(e[0][v] + 1, e[6][v]):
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


def nested_mesh(x, y, z, material: np.ndarray, boundary, wanted, ports=(), slanted=None) -> str:
    """MFEM text of boxes made of those between the lines. `material` and `boundary` as in `palace.box_mesh`.
    `wanted(box, axis)`: how many cells the box should have along the axis; it stays whole up to 1. `box`: numbers of its lines.
    `ports`: attributes of walls where no corner may hang. MFEM 4.10 takes the wave ports out as a mesh of their own and there cannot yet
    read faces divided along one axis.
    `slanted`: (kind, material_2) for edges from corner to corner of the cells. kind[i, j]: 0 or the number in `HALVES`; the cells of this
    column are cut into halves, the first of `material`, the second of `material_2`."""
    axes = [np.asarray(v, float) for v in (x, y, z)]
    kind, second = slanted or (np.zeros(material.shape[:2], int), material)
    many = int(max(material.max(), second.max())) + 1
    own = np.where(kind[:, :, None] > 0, material + many * second + many ** 2 * kind[:, :, None] * ((material > 0) | (second > 0)), material)
    metal = np.where(kind[:, :, None] > 0, (material == 0) + 2 * (second == 0), 3 * (material == 0))  # 1: the first half, 2: the second, 3: all
    middle = [(v[1:] + v[:-1]) / 2 for v in axes]
    around = np.zeros([len(v) + 1 for v in axes], int)
    around[1:-1, 1:-1, 1:-1] = -np.where(metal % 3, metal + 4 * kind[:, :, None], metal)
    for d in range(3):
        for end in (0, -1):
            at = list(middle)
            at[d] = axes[d][[end]]
            kinds = boundary(np.stack([v.ravel() for v in np.meshgrid(*at, indexing="ij")], 1)).reshape([len(v) for v in at])
            where = [slice(1, -1)] * 3
            where[d] = [0] if end == 0 else [around.shape[d] - 1]
            around[tuple(where)] = kinds
    tree = _Tree(axes, own, wanted, kind > 0)
    tree.fit(around)
    while any([tree.fill(around, wall) for wall in ports]):
        tree.fit(around)

    def halves(n: int) -> list:
        """What stands in a box without halves of its own: (attribute, None) or up to two of (attribute, triangle)."""
        i, j, k = (side[0] for side in tree.boxes[n])
        if not kind[i, j]:
            return [(material[i, j, k], None)]
        return [(m[i, j, k], half) for m, half in zip((material, second), HALVES[kind[i, j]]) if m[i, j, k]]

    # boxes with metal or prisms somewhere inside are left out, their halves without them are then the roots
    whole = [False] * len(tree.boxes)
    for n in reversed(range(len(whole))):  # halves come after their box
        i, j = (tree.boxes[n][d][0] for d in range(2))
        whole[n] = all(whole[m] for m in tree.halves[n][1:]) if tree.halves[n] else bool(tree.inside(n).max()) and not kind[i, j]
    roots, inner, todo = [], [], [0]
    while todo:  # neighbours stay near each other in the list
        n = todo.pop()
        if whole[n]:
            roots.append((n, None))
            below = [n]
            while below:
                m = below.pop()
                if tree.halves[m]:
                    inner += [(k, None) for k in tree.halves[m][1:]]
                    below += tree.halves[m][:0:-1]
        elif tree.halves[n]:
            todo += tree.halves[n][:0:-1]
        elif tree.inside(n).max():
            roots += [(n, h) for h in halves(n)]
    order = roots + inner
    new = {n: i for i, (n, prism) in enumerate(order) if prism is None}
    leaves = [(n, prism) for n, prism in order if tree.halves[n] is None]
    elements = [_corners(tree.boxes[n], prism and prism[1]) for n, prism in leaves]
    parents = _parents(elements, tree.cut, [len(v) for v in axes])
    corners = sorted({c for e in elements for c in e}, key=lambda c: (c in parents, c[::-1]))
    number = {c: i for i, c in enumerate(corners)}

    text = ["MFEM NC mesh v1.1\n\ndimension\n3\n\nelements", str(len(order))]
    at = iter(elements)
    for n, prism in order:
        half = tree.halves[n]
        if half:
            first = tuple(side[0] for side in tree.boxes[n])
            text.append(f"0 {material[first]} 5 {1 << half[0]} {new[half[1]]} {new[half[2]]}")
        else:
            attribute, shape = prism or halves(n)[0]
            text.append(f"0 {attribute} {5 if shape is None else 6} 0 " + " ".join(str(number[c]) for c in next(at)))

    def open_to_metal(cell, d: int, end: int) -> bool:
        """Does the cell show metal or a wall at its side `end` of the axis `d`; cells are counted as in `around`."""
        seen = around[tuple(cell)]
        if seen >= 0 or seen == -3:
            return seen != 0
        triangle = HALVES[-seen // 4][-seen % 4 - 1]
        return sum(c[d] == end for c in triangle) == 2

    outer, centres = [], []
    for (n, prism), e in zip(leaves, elements):
        first = [side[0] for side in tree.boxes[n]]
        for face in FACES if len(e) == 8 else PRISM_FACES:
            p = [e[k] for k in face]
            flat = [d for d in range(3) if len({c[d] for c in p}) == 1]
            if not flat:  # between the halves of a box
                touches = len(halves(n)) == 1
            else:
                d = flat[0]
                end = int(p[0][d] > first[d])
                beside = [v + 1 for v in first]
                beside[d] = p[0][d] + end
                if len(face) == 3:  # the same half in the next layer
                    seen = around[tuple(beside)]
                    mine = 1 + HALVES[kind[first[0], first[1]]].index(prism[1])
                    touches = seen > 0 or seen < 0 and (seen == -3 or -seen % 4 == mine)
                else:
                    touches = open_to_metal(beside, d, 1 - end)
            if touches:
                outer.append([number[c] for c in p])
                centres.append([np.mean([axes[d][c[d]] for c in p]) for d in range(3)])
    text += ["\nboundary", str(len(outer))]
    text += [f"{a} {len(f) - 1} {' '.join(map(str, f))}" for a, f in zip(boundary(np.array(centres)), outer)]
    if parents:
        text += ["\nvertex_parents", str(len(parents))]
        for c in corners[len(corners) - len(parents):]:
            p, q = sorted(parents[c], key=number.get)
            d = next(e for e in range(3) if p[e] != q[e])
            text.append(f"{number[c]} {number[p]} {number[q]} {(axes[d][c[d]] - axes[d][p[d]]) / (axes[d][q[d]] - axes[d][p[d]]):.17g}")
    top = corners[:len(corners) - len(parents)]
    text += ["\ncoordinates", str(len(top)), "3", *(" ".join(f"{axes[d][c[d]]:.17g}" for d in range(3)) for c in top)]
    return "\n".join([*text, "\nmfem_mesh_end\n"])
