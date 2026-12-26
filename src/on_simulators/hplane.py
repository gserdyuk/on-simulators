"""HPlane: S-parameters of a rectangular waveguide filter that does not change along the height (H-plane structure).

Only the TEm0 modes exist then, so one component of the field, Ey(x, z), is enough: a two-dimensional problem.
In every part of the guide the field is expanded in sines across the width; along the length the parts are joined
as multiport admittance matrices, which stays stable for strongly decaying modes. Metal is ideal."""
import numpy as np

from .structure import C0, Ellipse, Section, Structure  # noqa: F401 - callers import the shapes from here

VERSION = 1  # raise it when results change, also in cards/hplane.json


def _sines(width: float, modes: int) -> np.ndarray:
    return np.arange(1, modes + 1) * np.pi / width


def _overlap(a: Section, na: int, b: Section, nb: int, x1, x2) -> np.ndarray:
    """Integral from x1 to x2 of the normalized modes of a (rows) and b (columns)."""
    p, q = _sines(a.width, na)[:, None], _sines(b.width, nb)[None, :]

    def cosine(k, shift):  # integral of cos(k x + shift); the limit for k = 0 is included in sinc
        half, middle = (x2 - x1) / 2, (x2 + x1) / 2
        return 2 * half * np.cos(k * middle + shift) * np.sinc(k * half / np.pi)

    return (cosine(p - q, q * b.x0 - p * a.x0) - cosine(p + q, -p * a.x0 - q * b.x0)) / np.sqrt(a.width * b.width)


def _uniform(kx, k0, eps, length):
    g = np.sqrt(kx**2 - k0[:, None] ** 2 * eps + 0j)
    grow = np.exp(-g * length)
    same, cross = g * (1 + grow**2) / (1 - grow**2), -2 * g * grow / (1 - grow**2)
    eye = np.eye(kx.size)
    return same[:, :, None] * eye, cross[:, :, None] * eye


def _slice(kx, k0, eps_matrix, length):
    """The same for a thin slice where the permittivity depends on x: power series of the hyperbolic functions."""
    u = (np.diag(kx**2) - k0[:, None, None] ** 2 * eps_matrix) * length**2
    term = np.broadcast_to(np.eye(kx.size, dtype=complex), u.shape)
    cosh, sinh = term.copy(), term.copy()
    for k in range(1, 12):
        term = term @ u / ((2 * k - 1) * (2 * k))
        cosh += term
        sinh += term / (2 * k + 1)
    inverse = np.linalg.inv(sinh) / length
    return inverse @ cosh, -inverse


def _join(a, b):
    a11, a12, a21, a22 = a
    b11, b12, b21, b22 = b
    middle = np.linalg.inv(a22 + b11)
    left, right = a12 @ middle, b21 @ middle
    return a11 - left @ a21, -left @ b12, -right @ a21, b22 - right @ b12


def s_parameters(structure: Structure, freq_hz, modes_per_metre: float = 550, step: float = 0.5e-3):
    """(S11, S21) for the first mode, reference planes at the outer ends. Time dependence exp(+jwt),
    so a lossy material has eps = er * (1 - 1j * tan_d)."""
    k0 = 2 * np.pi * np.atleast_1d(np.asarray(freq_hz, float)) / C0
    count = lambda s: max(3, round(s.width * modes_per_metre))
    total, before, z = None, None, 0.0
    for s in structure.sections:
        n = count(s)
        kx = _sines(s.width, n)
        end = z + s.length
        cuts = {z, end}
        for e in structure.ellipses:
            cuts |= {min(max(c, z), end) for c in (e.z - e.rz, e.z + e.rz)}
        cuts = sorted(cuts)
        part = None
        for lo, hi in zip(cuts, cuts[1:]):
            if hi - lo < 1e-9:
                continue
            inside = [e for e in structure.ellipses if e.z - e.rz < (lo + hi) / 2 < e.z + e.rz]
            if not inside:
                same, cross = _uniform(kx, k0, s.eps, hi - lo)
                part = _join(part, (same, cross, cross, same)) if part else (same, cross, cross, same)
                continue
            pieces = int(np.ceil((hi - lo) / step))
            d = (hi - lo) / pieces
            for i in range(pieces):
                eps = s.eps * np.eye(n, dtype=complex)
                for e in inside:
                    for node, weight in zip(*np.polynomial.legendre.leggauss(4)):  # average over the slice
                        t = (lo + d * (i + 0.5 + node / 2) - e.z) / e.rz
                        half = e.rx * np.sqrt(max(0.0, 1 - t * t))
                        x1, x2 = max(e.x - half, s.x0), min(e.x + half, s.x0 + s.width)
                        if x2 > x1:
                            eps += weight / 2 * (e.eps - s.eps) * _overlap(s, n, s, n, x1, x2)
                same, cross = _slice(kx, k0, eps, d)
                part = _join(part, (same, cross, cross, same)) if part else (same, cross, cross, same)
        if total is None:
            total = part
        else:
            x1, x2 = max(before.x0, s.x0), min(before.x0 + before.width, s.x0 + s.width)
            p = _overlap(before, count(before), s, n, x1, x2)
            # At a step the field is zero on the metal, so the wide side is expressed through the narrow one.
            if s.width <= before.width:
                a11, a12, a21, a22 = total
                total = _join((a11, a12 @ p, p.T @ a21, p.T @ a22 @ p), part)
            else:
                b11, b12, b21, b22 = part
                total = _join(total, (p @ b11 @ p.T, p @ b12, b21 @ p.T, b22))
        before, z = s, end
    first, last = structure.sections[0], structure.sections[-1]
    g1, g2 = (np.sqrt(_sines(s.width, count(s)) ** 2 - k0[:, None] ** 2 + 0j) for s in (first, last))
    n = g1.shape[1]
    y11, y12, y21, y22 = total
    y = np.block([[y11 + g1[:, :, None] * np.eye(n), y12], [y21, y22 + g2[:, :, None] * np.eye(g2.shape[1])]])
    source = np.zeros((k0.size, y.shape[1], 1), complex)
    source[:, 0, 0] = 2 * g1[:, 0]
    e = np.linalg.solve(y, source)[:, :, 0]
    return e[:, 0] - 1, e[:, n] * np.sqrt(g2[:, 0] / g1[:, 0])
