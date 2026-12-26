"""Planar: impedance, effective permittivity and loss of microstrip and stripline, one strip or a pair.

The electrostatic problem in the cross-section is solved for the charge on the surface of the strips (method of
moments). The Green's function contains the grounded substrate or both ground planes, so only the strips are
divided into panels. A symmetric pair is one strip with a mirror image: same sign for the even mode, opposite for
the odd one. Everything else follows from the capacitance with and without the dielectric. Quasi-static: only the
effective permittivity of microstrip gets a correction for frequency. Besides
straight uniform lines there are two ends of a line: an open end, from the charge of a strip of finite length, and a
via to the ground, by a published formula, and two joints: a step in width and a right-angle bend. Several strips side
by side, also of different widths, are described by their capacitance matrices."""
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


def _panels(line: Line, n: int, x0: float | None = None):
    """Ends of the panels, shorter towards the corners. The strip starts at x0."""
    if x0 is None:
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


def _rectangles(xs, zs):
    a, b = np.meshgrid(xs[:-1], zs[:-1], indexing="ij")
    c, d = np.meshgrid(xs[1:], zs[1:], indexing="ij")
    return a.ravel(), c.ravel(), b.ravel(), d.ravel()


def _charges(line: Line, x1, x2, z1, z2, driven) -> np.ndarray:
    """Charge of every rectangle of thin metal; the driven ones are at 1 V, the others at 0 V. The structure is
    repeated as a mirror image at negative z. Only the substrate is taken from `line`."""
    x, z, half_x, half_z = (x1 + x2) / 2, (z1 + z2) / 2, (x2 - x1) / 2, (z2 - z1) / 2
    area, largest = 4 * half_x * half_z, 2 * max(half_x.max(), half_z.max())
    dx, matrix = x[:, None] - x, np.zeros((x.size, x.size))
    for dz in (z[:, None] - z, z[:, None] + z):
        r2 = dx * dx + dz * dz
        for value, distance in _images(line):
            if distance > 5 * largest:
                matrix += value * area / np.sqrt(r2 + distance**2)
            else:
                matrix += value * _patch(dx, dz, distance, half_x, half_z)
    return np.linalg.solve(matrix, 4 * np.pi * EPS0 * driven) * area


def _across(w: float, n: int) -> np.ndarray:
    return w * (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2


def _reach(line: Line) -> float:
    """How far along the strip an end is felt, roughly."""
    return (line.h if line.kind == "microstrip" else line.h / 2) + line.w / 2


@lru_cache(maxsize=1024)
def _finite(line: Line, middle: int, n: int) -> tuple[float, float, float]:
    """Half of the length of a finite strip, half of its charge at 1 V and half of the charge of its neighbour at 0 V."""
    near = 3 * _reach(line) * (1 - np.cos(np.linspace(0, np.pi / 2, n + 1)))  # shorter patches towards the end
    step = near[-1] - near[-2]
    half = near[-1] + middle * step
    along = np.concatenate([np.arange(middle) * step, half - near[::-1]])
    strips = [_rectangles(_across(line.w, n), along)]
    if line.s is not None:
        beyond = np.concatenate([along, half + near[1:]])
        strips.append(_rectangles(_across(line.w, n) + line.w + line.s, beyond))
    driven = np.arange(sum(s[0].size for s in strips)) < strips[0][0].size
    charge = _charges(line, *map(np.concatenate, zip(*strips)), driven)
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


@dataclass(frozen=True)
class Step:
    """A step in width: a capacitance to the ground at the step and an inductance in series with it."""

    capacitance: float
    inductance: float


@lru_cache(maxsize=1024)
def _stepped(wide: Line, narrow_w: float, more_wide: int, more_narrow: int, n: int) -> tuple[float, float, float]:
    """Lengths of the wide and of the narrow part and the charge of one half of a strip that is wide in the middle."""
    narrow = replace(wide, w=narrow_w)
    ends = [2 * _reach(line) * (1 - np.cos(np.linspace(0, np.pi, n + 1))) for line in (wide, narrow)]  # fine at both ends
    steps = [np.diff(e).max() for e in ends]
    # uniform patches are added in the middle of a part, so that everything near the step and the end stays the same
    parts = [np.concatenate([e[:n // 2 + 1], e[n // 2] + s * np.arange(1, more + 1), e[n // 2 + 1:] + s * more])
             for e, s, more in zip(ends, steps, (more_wide, more_narrow))]
    length = parts[0][-1]
    rectangles = [_rectangles(_across(wide.w, n) - wide.w / 2, parts[0]),
                  _rectangles(_across(narrow_w, n) - narrow_w / 2, length + parts[1])]
    x1, x2, z1, z2 = map(np.concatenate, zip(*rectangles))
    return length, parts[1][-1], float(_charges(wide, x1, x2, z1, z2, np.ones(x1.size)).sum())


def _excess(wide: Line, narrow_w: float, n: int) -> float:
    """Charge at 1 V of the step together with the open end of the narrow part, beyond that of uniform lines."""
    a, b, charge = _stepped(wide, narrow_w, 0, 0, n)
    a2, _, longer_wide = _stepped(wide, narrow_w, 2, 0, n)
    _, b2, longer_narrow = _stepped(wide, narrow_w, 0, 2, n)
    return charge - (longer_wide - charge) / (a2 - a) * a - (longer_narrow - charge) / (b2 - b) * b


def _step_inductance(line: Line, w1: float, w2: float) -> float:
    """Gupta, Garg and Bahl (1979), good to 5 % for w1/w2 <= 5 and w2/h = 1. It does not depend on the dielectric.
    Between the planes of stripline there is no such formula here: 0."""
    if line.kind == "stripline":
        return 0.0
    ratio = w1 / w2
    return max(0.0, 1e-9 * line.h * (40.5 * (ratio - 1) - 75 * np.log10(ratio) + 0.2 * (ratio - 1) ** 2))


def step(line: Line, other_w: float, n: int = 12) -> Step:
    """A thin strip changes its width from line.w to `other_w`, both parts have a common axis."""
    if line.s is not None:
        raise ValueError("a step is calculated for one strip only")
    if other_w <= 0:
        raise ValueError("the width must be positive")
    w1, w2 = max(line.w, other_w), min(line.w, other_w)
    if w1 == w2:
        return Step(0.0, 0.0)
    wide = replace(line, w=w1, t=0.0, tan_d=0.0, sigma=None)
    # the open end at the far side of the narrow part is taken away with the same patches, so no step gives zero
    capacitance = _excess(wide, w2, n) - _excess(replace(wide, w=w2), w2, n)
    return Step(capacitance, _step_inductance(line, w1, w2))


@dataclass(frozen=True)
class Bend:
    """A right-angle bend: an inductance in each arm and a capacitance to the ground between them."""

    capacitance: float
    inductance: float


def bend(line: Line, mitred: bool = False) -> Bend:
    """Microstrip only, formulas of Kirschning, Jansen and Koster for w/h from 0.2 to 6, er from 2.36 to 10.4, up to
    14 GHz. `mitred`: half of the diagonal is cut off."""
    if line.kind != "microstrip" or line.s is not None:
        raise ValueError("a bend is calculated for one strip of microstrip only")
    u, er = line.w / line.h, line.er
    if mitred:
        c, inductance = (3.93 * er + 0.62) * u + 7.6 * er + 3.80, 440 * (1 - 1.062 * np.exp(-0.177 * u**0.947))
    else:
        c, inductance = (10.35 * er + 2.5) * u + 2.6 * er + 5.64, 220 * (1 - 1.35 * np.exp(-0.18 * u**1.39))
    return Bend(float(c * line.w * 1e-12), float(max(0.0, inductance * line.h * 1e-9)))


def capacitance_matrices(line: Line, widths: tuple[float, ...], gaps: tuple[float, ...], n: int = 24):
    """(C, C without the dielectric) in F/m of strips side by side, quasi-static. `line` gives the substrate and the
    thickness, its own width and gap are not used."""
    if len(gaps) != len(widths) - 1 or min((*widths, *gaps)) <= 0:
        raise ValueError("there must be a positive gap between every two strips of positive width")
    strips, x0 = [], 0.0
    for w, gap in zip(widths, (*gaps, 0.0)):
        strips.append(_panels(replace(line, w=w, s=None), n, x0))
        x0 += w + gap
    x1, x2, y1, y2 = map(np.concatenate, zip(*strips))
    owner = np.repeat(np.arange(len(widths)), [s[0].size for s in strips])
    length = np.hypot(x2 - x1, y2 - y1)
    x, y = ((x1 + x2) / 2)[:, None], ((y1 + y2) / 2)[:, None]
    green = _microstrip if line.kind == "microstrip" else _stripline
    at_one_volt = (owner[:, None] == np.arange(len(widths))) * 2 * np.pi * EPS0
    result = []
    for er in (line.er, 1.0):
        charge = np.linalg.solve(green(line, er, x, y, x1, x2, y1, y2), at_one_volt) * length[:, None]
        c = np.array([charge[owner == i].sum(axis=0) for i in range(len(widths))])
        result.append((c + c.T) / 2)
    return tuple(result)
