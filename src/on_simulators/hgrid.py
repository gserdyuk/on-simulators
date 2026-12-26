"""HGrid: S-parameters of an H-plane waveguide structure on a plain grid of finite differences.

The same two-dimensional problem as in HPlane, the field Ey(x, z), solved by another method: only the description
of the structure is shared. Slower and less accurate, but it does not depend on the shape in principle. Limits: both ports are the same guide, all other sections lie inside it, and
the side walls fall on grid nodes. Step positions along z are rounded to the grid, permittivity is averaged."""
import numpy as np

from .structure import C0, Ellipse, Section, Structure  # noqa: F401 - callers import the shapes from here

VERSION = 1  # raise it when results change, also in cards/hgrid.json


def _grid(structure: Structure, h: float):
    port, last = structure.sections[0], structure.sections[-1]
    if (port.x0, port.width) != (last.x0, last.width):
        raise ValueError("the ports must be the same guide")
    for s in structure.sections:
        nodes = np.array([s.x0 - port.x0, s.x0 + s.width - port.x0]) / h
        if np.any(np.abs(nodes - np.round(nodes)) > 1e-6) or nodes[0] < -1e-6 or nodes[1] > port.width / h + 1e-6:
            raise ValueError(f"the walls of {s} are not on the grid or outside the port guide")
    total = sum(s.length for s in structure.sections)
    x = port.x0 + np.arange(1, round(port.width / h)) * h
    z = np.arange(int(np.ceil(total / h - 1e-9)) + 1) * h
    eps, inside = np.zeros((z.size, x.size), complex), (np.arange(8) + 0.5) / 8 - 0.5
    for dz in inside:
        for dx in inside:
            px, pz = x[None] + dx * h, np.clip(z[:, None] + dz * h, 0, total - 1e-12)
            here, start = np.ones(eps.shape, complex), 0.0
            for s in structure.sections:
                here = np.where((pz >= start) & (pz < start + s.length), s.eps, here)
                start += s.length
            for e in structure.ellipses:
                here = np.where(((px - e.x) / e.rx) ** 2 + ((pz - e.z) / e.rz) ** 2 < 1, e.eps, here)
            eps += here / inside.size**2
    metal, start = np.zeros(eps.shape, bool), 0.0
    for s in structure.sections:  # the plane of a step belongs to both sections, so its metal does too
        along = (z >= start - 1e-9) & (z <= start + s.length + 1e-9)
        across = (x <= s.x0 + 1e-9) | (x >= s.x0 + s.width - 1e-9)
        metal |= along[:, None] & across[None]
        start += s.length
    return eps, metal, z[-1] - total


def s_parameters(structure: Structure, freq_hz, h: float = 0.5e-3):
    """(S11, S21) of the TE10 mode, reference planes at the outer ends, time dependence exp(+jwt)."""
    eps, metal, extra = _grid(structure, h)
    n = eps.shape[1]
    laplace = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    across, shapes = np.linalg.eigh(laplace)
    result = []
    for f in np.atleast_1d(freq_hz):
        k2 = (2 * np.pi * f / C0 * h) ** 2
        c = (2 + across - k2) / 2 + 0j  # every mode of the empty guide changes by a factor r per step
        root = np.sqrt(c * c - 1)
        r = np.where(np.abs(c - root) <= np.abs(c + root), c - root, c + root)
        r[0] = c[0] - 1j * np.sqrt(1 - c[0] ** 2)  # TE10 travels away from the structure
        port = shapes @ np.diag(r) @ shapes.T
        transfer, step = [], port  # field in row j = transfer[j] @ field in row j - 1
        for j in range(eps.shape[0] - 1, -1, -1):
            free = ~metal[j]
            matrix = laplace + 2 * np.eye(n) - np.diag(k2 * eps[j]) - step
            step = np.zeros((n, n), complex)
            step[np.ix_(free, free)] = np.linalg.inv(matrix[np.ix_(free, free)])
            transfer.append(step)
        transfer.reverse()
        wave = shapes[:, 0]
        field = np.linalg.solve(np.eye(n) - transfer[0] @ port, transfer[0] @ ((1 / r[0] - r[0]) * wave))
        s11 = wave @ field - 1
        for step in transfer[1:]:
            field = step @ field
        result.append((s11, wave @ field * r[0] ** (-extra / h)))  # the grid may end a little after the output
    return tuple(np.array(result).T)
