"""One microstrip line by the published formulas, from scikit-rf (`MLine`): Hammerstad and Jensen, dispersion of Kirschning and Jansen,
loss of the metal with its roughness and of the dielectric. Faster than `planar`, which calculates the field and knows pairs of strips.

Needs the package scikit-rf (extra `rf`)."""
from dataclasses import dataclass, asdict

import numpy as np
import skrf
from scipy.optimize import brentq
from skrf.media import MLine

VERSION = 1  # goes up when results change; also in the card


@dataclass(frozen=True)
class Substrate:
    name: str
    h_m: float
    er: float
    tand: float
    t_m: float = 35e-6
    rho: float = 1.72e-8  # copper
    rough_m: float = 1e-6
    f_spec_hz: float = 1e9  # frequency at which er / tand are specified

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def mline(sub: Substrate, frequency: skrf.Frequency, w_m: float, z0_port: float | None = 50.0) -> MLine:
    return MLine(
        frequency=frequency,
        z0_port=z0_port,
        w=w_m,
        h=sub.h_m,
        t=sub.t_m,
        ep_r=sub.er,
        tand=sub.tand,
        rho=sub.rho,
        rough=sub.rough_m,
        f_epr_tand=sub.f_spec_hz,
    )


def _at(sub: Substrate, w_m: float, f_hz: float) -> MLine:
    return mline(sub, skrf.Frequency(f_hz, f_hz, 1, "Hz"), w_m)


def z0_of_width(sub: Substrate, w_m: float, f_hz: float) -> float:
    return float(np.real(_at(sub, w_m, f_hz).z0_characteristic[0]))


def beta_of_width(sub: Substrate, w_m: float, f_hz: float) -> float:
    """Phase constant (rad/m) at f_hz."""
    return float(np.imag(_at(sub, w_m, f_hz).gamma[0]))


def width_for_z0(sub: Substrate, z0: float, f_hz: float) -> float:
    """Strip width giving characteristic impedance z0 at f_hz (Z0 falls monotonically with w)."""
    lo, hi = sub.h_m * 1e-3, sub.h_m * 30
    zlo, zhi = z0_of_width(sub, lo, f_hz), z0_of_width(sub, hi, f_hz)
    if not (zhi < z0 < zlo):
        raise ValueError(f"Z0={z0} ohm outside realizable range {zhi:.1f}..{zlo:.1f} ohm")
    return brentq(lambda w: z0_of_width(sub, w, f_hz) - z0, lo, hi, xtol=1e-9)
