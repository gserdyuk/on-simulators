"""Planar: impedance, effective permittivity and loss of microstrip and stripline, one strip or a pair.

The electrostatic problem in the cross-section is solved for the charge on the surface of the strips (method of
moments). The Green's function contains the grounded substrate or both ground planes, so only the strips are
divided into panels. A symmetric pair is one strip with a mirror image: same sign for the even mode, opposite for
the odd one. Everything else follows from the capacitance with and without the dielectric. Quasi-static: only the
effective permittivity of microstrip gets a correction for frequency. Besides
straight uniform lines there are two ends of a line: an open end, from the charge of a strip of finite length, and a
via to the ground, by a published formula."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import numpy as np

from .structure import C0

VERSION = 1  # raise it when results change, also in cards/planar.json
EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi


@dataclass(frozen=True)
class Line:
    """Cross-section in metres. `h` is the substrate height of microstrip, the distance between the planes of
    stripline (the strip is in the middle). `s` is the gap of a pair of equal strips, None for one strip."""

    kind: Literal["microstrip", "stripline"]
    w: float
    h: float
    er: float
    s: float | None = None
    t: float = 0.0
    tan_d: float = 0.0
    sigma: float | None = None  # S/m, None: ideal metal

    def __post_init__(self):
        if self.kind not in ("microstrip", "stripline"):
            raise ValueError(f"unknown kind of line: {self.kind}")
        if min(self.w, self.h) <= 0 or self.t < 0 or (self.s is not None and self.s <= 0):
            raise ValueError("w, h and s must be positive, t must not be negative")
        if self.er < 1 or self.tan_d < 0:
            raise ValueError("er must be at least 1 and tan_d not negative")
        if self.kind == "stripline" and self.t >= self.h:
            raise ValueError("the strip does not fit between the planes")
        if self.sigma is not None and (self.sigma <= 0 or self.t == 0):
            raise ValueError("loss in metal needs a positive sigma and a real thickness t")


@dataclass(frozen=True)
class Mode:
    """Arrays with one value per frequency."""

    z0: np.ndarray  # ohm, quasi-static
    er_eff: np.ndarray
    alpha: np.ndarray  # Np/m, metal and dielectric; no radiation
    freq_hz: np.ndarray

    @property
    def beta(self) -> np.ndarray:
        return 2 * np.pi * self.freq_hz * np.sqrt(self.er_eff) / C0

    @property
    def q(self) -> np.ndarray:
        """Unloaded quality factor of a resonator made of this line, infinite without loss."""
        with np.errstate(divide="ignore"):
            return self.beta / (2 * self.alpha)

    def degrees(self, length: float) -> np.ndarray:
        return np.degrees(self.beta * length)


def _panels(line: Line, n: int):
    """Ends of the panels, shorter towards the corners, and whether they are vertical. The strip starts at x0."""
    x0 = -line.w / 2 if line.s is None else line.s / 2
    y0 = line.h if line.kind == "microstrip" else (line.h - line.t) / 2
    graded = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    x, faces = x0 + line.w * graded, []
    faces.append((x[:-1], x[1:], np.full(n, y0), np.full(n, y0)))
    if line.t:
        side = y0 + line.t * (1 - np.cos(np.linspace(0, np.pi, n // 2 + 1))) / 2
        full = np.full(n, y0 + line.t)
        faces.append((x[:-1], x[1:], full, full))
        for edge in (x0, x0 + line.w):
            column = np.full(side.size - 1, edge)
            faces.append((column, column, side[:-1], side[1:]))
    return [np.concatenate(c) for c in zip(*faces)]


def _log(x, y, x1, x2, y1, y2):
    """Integral of ln(r) over a horizontal or vertical panel, seen from the point (x, y)."""
    upright = x1 == x2
    a = np.where(upright, y1 - y, x1 - x)
    b = np.where(upright, y2 - y, x2 - x)
    d = np.where(upright, x1 - x, y1 - y)

    def antiderivative(u):
        r2 = u * u + d * d
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r2 > 0, u / 2 * np.log(r2) - u, 0) + d * np.arctan2(u * np.sign(d), np.abs(d))
    return antiderivative(b) - antiderivative(a)


def _microstrip(line: Line, er: float, x, y, x1, x2, y1, y2):
    """Times 2 pi eps0. The images of a charge above a grounded slab lie below its surface, y is counted from it."""
    y, y1, y2 = y - line.h, y1 - line.h, y2 - line.h
    k = (er - 1) / (er + 1)
    total = -_log(x, y, x1, x2, y1, y2) + k * _log(x, -y, x1, x2, y1, y2)
    count = 1 if k == 0 else min(3000, int(np.ceil(np.log(1e-10) / np.log(k))) + 1)
    for n in range(1, count + 1):
        total += (1 - k * k) * (-k) ** (n - 1) * _log(x, -y - 2 * n * line.h, x1, x2, y1, y2)
    return total


def _stripline(line: Line, er: float, x, y, x1, x2, y1, y2):
    """Times 2 pi eps0. The singular part is integrated exactly, the smooth rest with three Gauss points."""
    scale, total = np.pi / line.h, -_log(x, y, x1, x2, y1, y2)
    length = np.hypot(x2 - x1, y2 - y1)
    for node, weight in zip(*np.polynomial.legendre.leggauss(3)):
        px, py = (x1 + x2) / 2 + node * (x2 - x1) / 2, (y1 + y2) / 2 + node * (y2 - y1) / 2
        dx = np.where(np.hypot(px - x, py - y) == 0, 1e-9 * line.h, px - x)
        sh = np.sinh(scale * dx / 2) ** 2
        near = (sh + np.sin(scale * (py - y) / 2) ** 2) / (dx * dx + (py - y) ** 2)
        far = sh + np.sin(scale * (py + y) / 2) ** 2
        total += weight * length / 2 * np.log(far / near) / 2
    return total / er


@lru_cache(maxsize=4096)
def _capacitance(line: Line, er: float, sign: int, n: int) -> float:
    """F/m of one strip; sign +1 even, -1 odd, 0 a single strip."""
    x1, x2, y1, y2 = _panels(line, n)
    x, y = ((x1 + x2) / 2)[:, None], ((y1 + y2) / 2)[:, None]
    green = _microstrip if line.kind == "microstrip" else _stripline
    matrix = green(line, er, x, y, x1, x2, y1, y2)
    if sign:
        matrix = matrix + sign * green(line, er, x, y, -x2, -x1, y1, y2)
    charge = np.linalg.solve(matrix, np.full(x1.size, 2 * np.pi * EPS0))
    return float(charge @ np.hypot(x2 - x1, y2 - y1))


def _dispersion(line: Line, er_eff: float, f: np.ndarray) -> np.ndarray:
    """Kirschning and Jansen 1982, for a single microstrip; for the modes of a pair it is an approximation."""
    if line.kind == "stripline" or line.er == 1:
        return np.full(f.shape, er_eff)
    u, er, fh = line.w / line.h, line.er, f / 1e9 * line.h * 1e3  # GHz mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fh) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-((fh / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - np.exp(-((er / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fh) ** 1.5763
    return er - (er - er_eff) / (1 + p)


def modes(line: Line, freq_hz, n: int = 40) -> dict[str, Mode]:
    """{"single": Mode} for one strip, {"even": Mode, "odd": Mode} for a pair. `n` is the number of panels on the
    width of the strip."""
    f = np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(f <= 0):
        raise ValueError("frequency must be positive")
    shape = replace(line, tan_d=0.0, sigma=None)
    result = {}
    for name, sign in (("single", 0),) if line.s is None else (("even", 1), ("odd", -1)):
        c, air = _capacitance(shape, line.er, sign, n), _capacitance(shape, 1.0, sign, n)
        static, z0 = c / air, 1 / (C0 * np.sqrt(c * air))
        er_eff, alpha = _dispersion(line, static, f), np.zeros(f.shape)
        if line.tan_d:
            up, down = line.er * 1.01, max(1.0, line.er * 0.99)
            slope = (_capacitance(shape, up, sign, n) - _capacitance(shape, down, sign, n)) / (up - down) / air
            alpha += np.pi * f * line.tan_d * line.er * slope / (C0 * np.sqrt(static))
        if line.sigma:
            # Wheeler's rule: the resistance is the growth of the inductance when all metal surfaces step back
            step = 0.01 * line.t
            inductance = []
            for d in (step, -step):
                moved = replace(shape, w=line.w - 2 * d, t=line.t - 2 * d, h=line.h + 2 * d,
                                s=None if line.s is None else line.s + 2 * d)
                inductance.append(1 / (C0**2 * _capacitance(moved, 1.0, sign, n)))
            surface = np.sqrt(np.pi * f * MU0 / line.sigma)
            alpha += surface / MU0 * (inductance[0] - inductance[1]) / (2 * step) / (2 * z0)
        result[name] = Mode(np.full(f.shape, z0), er_eff, alpha, f)
    return result


@dataclass(frozen=True)
class OpenEnd:
    """Extra capacitance of an open end, in farads, beyond that of the uniform line up to its edge."""

    ground: float
    mutual: float  # to the second strip of a pair, which goes on past the end; 0 for one strip


def _patch(x, z, d, half_x, half_z):
    """Integral of 1/r over a rectangle; (x, z, d) is the way from its centre to the point, d across the metal."""
    total = 0.0
    for sx in (1, -1):
        for sz in (1, -1):
            u, v = x + sx * half_x, z + sz * half_z
            part = u * np.arcsinh(v / np.hypot(u, d)) + v * np.arcsinh(u / np.hypot(v, d))
            if d:
                part = part - d * np.arctan(u * v / (d * np.sqrt(u * u + v * v + d * d)))
            total = total + sx * sz * part
    return total


def _images(line: Line):
    """(coefficient, distance) of a thin strip and its images, for a potential in units of 1 / (4 pi eps0)."""
    if line.kind == "stripline":
        n = np.arange(1, 81)
        sign = 2.0 * (-1.0) ** n
        sign[-1] /= 2  # half of the last term of an alternating series
        return [(1 / line.er, 0.0), *zip(sign / line.er, n * line.h)]
    k = (line.er - 1) / (line.er + 1)
    count = 1 if k == 0 else int(np.ceil(np.log(1e-7) / np.log(k))) + 1
    return [(1 - k, 0.0), *((-(1 - k * k) * (-k) ** (n - 1), 2 * n * line.h) for n in range(1, count + 1))]


@lru_cache(maxsize=1024)
def _finite(line: Line, middle: int, n: int) -> tuple[float, float, float]:
    """Half of the length of a finite strip, half of its charge at 1 V and half of the charge of its neighbour at 0 V."""
    size = (line.h if line.kind == "microstrip" else line.h / 2) + line.w / 2
    near = 3 * size * (1 - np.cos(np.linspace(0, np.pi / 2, n + 1)))  # shorter patches towards the end
    step = near[-1] - near[-2]
    half = near[-1] + middle * step
    along = np.concatenate([np.arange(middle) * step, half - near[::-1]])
    across = line.w * (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    strips = [(across, along)]
    if line.s is not None:
        strips.append((across + line.w + line.s, np.concatenate([along, half + near[1:]])))
    x1, x2, z1, z2, driven = [], [], [], [], []
    for number, (xs, zs) in enumerate(strips):
        a, b = np.meshgrid(xs[:-1], zs[:-1], indexing="ij")
        c, d = np.meshgrid(xs[1:], zs[1:], indexing="ij")
        for target, values in zip((x1, z1, x2, z2), (a, b, c, d)):
            target.append(values.ravel())
        driven.append(np.full(a.size, number == 0))
    x1, x2, z1, z2, driven = map(np.concatenate, (x1, x2, z1, z2, driven))
    x, z, half_x, half_z = (x1 + x2) / 2, (z1 + z2) / 2, (x2 - x1) / 2, (z2 - z1) / 2
    area, largest = 4 * half_x * half_z, 2 * max(half_x.max(), half_z.max())
    dx, matrix = x[:, None] - x, np.zeros((x.size, x.size))
    for dz in (z[:, None] - z, z[:, None] + z):  # the other half of the length is a mirror image
        r2 = dx * dx + dz * dz
        for value, distance in _images(line):
            if distance > 5 * largest:
                matrix += value * area / np.sqrt(r2 + distance**2)
            else:
                matrix += value * _patch(dx, dz, distance, half_x, half_z)
    charge = np.linalg.solve(matrix, 4 * np.pi * EPS0 * driven) * area
    return half, float(charge[driven].sum()), float(charge[~driven].sum())


def open_end(line: Line, n: int = 12) -> OpenEnd:
    """Static charge of a thin strip of finite length, minus the same charge per metre as in its middle. For a pair
    one strip ends and the other goes on, as in an edge-coupled filter. Thickness, loss and radiation are ignored."""
    shape = replace(line, t=0.0, tan_d=0.0, sigma=None)
    (a, own_a, other_a), (b, own_b, other_b) = _finite(shape, 2, n), _finite(shape, 4, n)
    own = own_a - (own_b - own_a) / (b - a) * a
    other = other_a - (other_b - other_a) / (b - a) * a
    return OpenEnd(ground=own + other, mutual=-other)


def via_inductance(h: float, d: float) -> float:
    """Henry. One round metal via of diameter `d` from the strip of microstrip to the ground at the depth `h`:
    the formula of Goldfarb and Pucel (1991), verified by its authors for h < 0.03 of the free-space wavelength."""
    if min(h, d) <= 0:
        raise ValueError("h and d must be positive")
    r = d / 2
    slant = np.hypot(r, h)
    return float(MU0 / (2 * np.pi) * (h * np.log((h + slant) / r) + 1.5 * (r - slant)))
