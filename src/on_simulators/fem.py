"""Three-dimensional full-wave finite elements on this computer (NGSolve), reduced to a small model between lumped ports.

Solves curl curl E - k^2 er E = source on a mesh of Gmsh at a few anchor frequencies and projects the matrices on those solutions. The
reduced model then gives the impedance matrix at any frequency in the range of the anchors in microseconds, with er, tan d and the
conductivity of the metal still free. Outer boundaries that are neither metal nor a port are magnetic walls: no radiation.

    model = reduce("block.msh", "ceramic", "ground|pad_.*", {"port_A": ((1, 0, 0), 1.5)}, 33, [300e6, 460e6, 620e6])   about a minute
    z = Reduced(model, 33, tan_d=7.5e-4, sigma=4e7).z(freq_hz)                                                        at once

`reduce` needs the package ngsolve (extra `fem`), `Reduced` only numpy; the model is a dict of arrays, `np.savez` keeps it."""
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

VERSION = 1  # goes up when results change; also in the card
C0 = 299792458.0
MU0 = 4e-7 * np.pi


def reduce(mesh: str | Path, dielectric: str, conductors: str, ports: Mapping[str, tuple[Sequence[float], float]], er: float,
           anchors_hz: Sequence[float], order: int = 2, unit: float = 1e-3) -> dict:
    """`mesh`: file of Gmsh, format 2.2, with named groups; `unit`: metres in its unit of length. `dielectric`: the volume filled with it, all others are air.
    `conductors`: regular expression for the names of the metal surfaces, of zero thickness. `ports`: name of a surface ->
    direction (x, y, z) from the ground to the terminal and width across the current, in units of the mesh."""
    import ngsolve as ng
    from netgen.read_gmsh import ReadGmsh

    m = ng.Mesh(ReadGmsh(str(mesh)))
    missing = set(ports) - set(m.GetBoundaries())
    if missing:
        raise ValueError(f"port surfaces not in the mesh: {missing}")
    if dielectric not in m.GetMaterials():
        raise ValueError(f"no volume called {dielectric} in the mesh")
    fes = ng.HCurl(m, order=order, dirichlet=conductors)
    u, v = fes.TnT()
    inside = m.MaterialCF({dielectric: 1.0}, default=0.0)
    form = lambda expr: ng.BilinearForm(expr, symmetric=True).Assemble().mat
    K, Mc, Ma = form(ng.curl(u) * ng.curl(v) * ng.dx), form(inside * u * v * ng.dx), form((1 - inside) * u * v * ng.dx)
    loads = []
    for name, (d, width) in ports.items():
        f = ng.LinearForm(fes)
        f += ng.CF(tuple(c / width for c in d)) * v.Trace() * ng.ds(name)
        loads.append(f.Assemble().vec)
    sols, A = [], K.CreateMatrix()
    with ng.TaskManager():
        for f0 in anchors_hz:
            k2 = (2 * np.pi * f0 / C0 * unit) ** 2
            A.AsVector().data = K.AsVector() - er * k2 * Mc.AsVector() - k2 * Ma.AsVector()
            inv = A.Inverse(fes.FreeDofs(), inverse="sparsecholesky")
            for b in loads:
                x, r = b.CreateVector(), b.CreateVector()
                x.data = inv * b
                r.data = b - A * x  # one refinement step: the LDLt has no pivoting
                x.data += inv * r
                sols.append(x.FV().NumPy().copy())
            del inv
    X = np.array(sols)
    _, s, Q = np.linalg.svd(X / np.linalg.norm(X, axis=1)[:, None], full_matrices=False)
    Q = Q[s > 1e-9 * s[0]]

    x, y = loads[0].CreateVector(), loads[0].CreateVector()

    def project(B):
        rows = []
        for q in Q:
            x.FV().NumPy()[:] = q
            y.data = B * x
            rows.append(Q @ y.FV().NumPy())
        rows = np.array(rows)
        return (rows + rows.T) / 2

    # tangential magnetic field on the metal, for conductor loss and internal inductance
    n, curls = ng.specialcf.normal(3), []
    for q in Q:
        gf = ng.GridFunction(fes)
        gf.vec.FV().NumPy()[:] = q
        c = ng.BoundaryFromVolumeCF(ng.curl(gf))
        curls.append(c - (c * n) * n)
    R = np.zeros((len(Q), len(Q)))
    with ng.TaskManager():
        for i in range(len(Q)):
            for j in range(i + 1):
                R[i, j] = R[j, i] = ng.Integrate(curls[i] * curls[j], m, ng.BND, order=2 * order, definedon=m.Boundaries(conductors))
    b = np.array([Q @ f.FV().NumPy() for f in loads]).T
    return {"K": project(K), "Mc": project(Mc), "Ma": project(Ma), "R": R, "b": b,
            "anchors_hz": np.array(anchors_hz), "ndof": fes.ndof, "ports": np.array(list(ports)), "unit": unit}


class Reduced:
    """The small model with its materials. `sigma`: conductivity of the metal, S/m; None: ideal metal."""

    def __init__(self, model: Mapping, er: float, tan_d: float = 0.0, sigma: float | None = None):
        self.model, self.er, self.tan_d, self.sigma = model, er, tan_d, sigma
        self.unit = float(model.get("unit", 1e-3))

    def z(self, freq_hz) -> np.ndarray:
        """Impedance matrix between all ports, (frequency, to, from)."""
        k, inside, outside, metal, b = (np.asarray(self.model[n]) for n in ("K", "Mc", "Ma", "R", "b"))
        out = []
        for f in np.atleast_1d(freq_hz):
            w = 2 * np.pi * f
            a = k - (w / C0 * self.unit) ** 2 * (self.er * (1 - 1j * self.tan_d) * inside + outside)
            if self.sigma:
                skin = np.sqrt(2 / (w * MU0 * self.sigma)) / self.unit
                a = a - (1 - 1j) * skin / 2 * metal  # first-order surface impedance
            out.append(1j * w * MU0 * self.unit * b.T @ np.linalg.solve(a, b.astype(complex)))
        return np.array(out)

    def s(self, freq_hz, ohm: float = 50.0) -> np.ndarray:
        """S matrix with the same impedance at every port."""
        z = self.z(freq_hz) / ohm
        one = np.eye(z.shape[1])
        return (z - one) @ np.linalg.inv(z + one)

    def modes(self) -> np.ndarray:
        """Resonances in hertz with open ports, without loss; good only near the anchors."""
        k, inside, outside = (np.asarray(self.model[n]) for n in ("K", "Mc", "Ma"))
        root = np.linalg.inv(np.linalg.cholesky(self.er * inside + outside))
        k2 = np.linalg.eigvalsh(root @ k @ root.T) / self.unit**2
        return np.sqrt(k2[k2 > 0.1]) * C0 / 2 / np.pi  # below 15 MHz: static fields, not resonances
