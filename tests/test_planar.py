from dataclasses import replace

import numpy as np
import pytest

from on_simulators.planar import (MU0, Line, Step, _finite, bend, capacitance_matrices, modes, open_end, step,
                                   via_inductance)
from on_simulators.structure import C0

ETA0 = C0 * MU0
MM = 1e-3
LOW = 1e6  # Hz, no dispersion


def one(line, f=LOW):
    return modes(line, f)["single"]


def ratio(k):
    """K(k) / K(k'), elliptic integrals through the arithmetic-geometric mean."""
    def mean(a, b):
        for _ in range(40):
            a, b = (a + b) / 2, np.sqrt(a * b)
        return a
    return mean(1, k) / mean(1, np.sqrt(1 - k * k))


@pytest.mark.parametrize("wb", [0.1, 0.5, 2])
def test_stripline_against_the_exact_formula(wb):
    k = np.tanh(np.pi * wb / 2)
    m = one(Line("stripline", wb * MM, 1 * MM, 4))
    assert m.z0[0] == pytest.approx(ETA0 / 4 / 2 / ratio(k), rel=1e-3)
    assert m.er_eff[0] == pytest.approx(4)


@pytest.mark.parametrize("wb, sb", [(0.5, 0.1), (0.3, 0.02), (1, 0.5)])
def test_coupled_stripline_against_the_exact_formula(wb, sb):
    a, b = np.tanh(np.pi * wb / 2), np.tanh(np.pi * (wb + sb) / 2)
    got = modes(Line("stripline", wb * MM, 1 * MM, 4, s=sb * MM), LOW)
    assert got["even"].z0[0] == pytest.approx(ETA0 / 4 / 2 / ratio(a * b), rel=2e-3)
    assert got["odd"].z0[0] == pytest.approx(ETA0 / 4 / 2 / ratio(a / b), rel=2e-3)


# Z0 from Steer, Microwave and RF Design, vol. 2, Table 3-2 (Hammerstad and Jensen). The effective er is calculated
# here by the formula of the book: for w/h <= 0.1 its column in the table agrees neither with the formula nor with Z0
@pytest.mark.parametrize("er, u, z0", [
    (1, 0.01, 401.1), (1, 1, 126.5), (2, 1, 98.64), (10, 0.01, 165.8), (10, 0.1, 107.0), (10, 1, 48.86),
    (10, 10, 9.93), (20, 1, 35.07)])
def test_microstrip_against_the_published_table(er, u, z0):
    m = one(Line("microstrip", u * MM, 1 * MM, er))
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    er_eff = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    assert m.er_eff[0] == pytest.approx(er_eff, rel=2e-3)
    assert m.z0[0] == pytest.approx(z0, rel=2e-3)


# the same book, Table 5-2, er = 4: s/h, w/h, Z0e, Z0o, effective er of the modes
@pytest.mark.parametrize("g, u, z0e, z0o, ee, eo", [
    (0.1, 1.57, 74.12, 33.72, 3.20, 2.61), (0.5, 1.90, 61.26, 40.74, 3.27, 2.72), (1, 1.99, 56.61, 44.20, 3.27, 2.80),
    (3, 2.05, 51.62, 48.46, 3.20, 2.93)])
def test_coupled_microstrip_against_the_published_table(g, u, z0e, z0o, ee, eo):
    m = modes(Line("microstrip", u * MM, 1 * MM, 4, s=g * MM), LOW)
    got = [m["even"].z0[0], m["odd"].z0[0], m["even"].er_eff[0], m["odd"].er_eff[0]]
    assert got == pytest.approx([z0e, z0o, ee, eo], rel=0.013)  # the formulas of the table are good to 1 %


def test_far_strips_do_not_see_each_other():
    pair, alone = modes(Line("microstrip", 1 * MM, 1 * MM, 4, s=50 * MM), LOW), one(Line("microstrip", 1 * MM, 1 * MM, 4))
    assert pair["even"].z0[0] == pytest.approx(alone.z0[0], rel=1e-3)
    assert pair["odd"].z0[0] == pytest.approx(alone.z0[0], rel=1e-3)


@pytest.mark.parametrize("u, er", [(0.5, 10), (1, 4.3), (2, 3)])
def test_dispersion_against_another_formula(u, er):
    """Kobayashi, as in the same book, Eqs. (4.6)-(4.11)."""
    f = np.array([3e9, 10e9, 20e9])
    line = Line("microstrip", u * 0.5 * MM, 0.5 * MM, er)
    e0 = one(line).er_eff[0]
    fb = 47.746e6 / line.h / np.sqrt(er - e0) * np.arctan(er * np.sqrt((e0 - 1) / (er - e0)))
    fa = fb / (0.75 + (0.75 - 0.332 * er**-1.73) * u)
    m0 = 1 + 1 / (1 + np.sqrt(u)) + 0.32 * (1 + np.sqrt(u)) ** -3
    mc = 1 + 1.4 / (1 + u) * (0.15 - 0.235 * np.exp(-0.45 * f / fa)) if u <= 0.7 else 1.0
    want = er - (er - e0) / (1 + (f / fa) ** np.minimum(m0 * mc, 2.32))
    assert one(line, f).er_eff == pytest.approx(want, rel=0.01)


def test_dielectric_loss():
    f = np.array([1e9, 5e9])
    m = one(Line("stripline", 0.5 * MM, 1 * MM, 4.3, tan_d=0.01), f)
    assert m.alpha == pytest.approx(np.pi * f / C0 * 0.01 * np.sqrt(4.3), rel=1e-6)
    assert m.q == pytest.approx([100, 100], rel=1e-6)
    m, er = one(Line("microstrip", 1 * MM, 1 * MM, 4.3, tan_d=0.01), LOW), 4.3
    e = m.er_eff[0]
    assert m.alpha[0] == pytest.approx(np.pi * LOW / C0 * 0.01 * er * (e - 1) / np.sqrt(e) / (er - 1), rel=0.03)


def test_metal_loss_of_a_wide_strip_is_that_of_parallel_plates():
    w, h, sigma, f = 50 * MM, 1 * MM, 5.8e7, 1e9
    m = one(Line("microstrip", w, h, 1, t=0.1 * MM, sigma=sigma), f)
    surface = np.sqrt(np.pi * f * MU0 / sigma)
    assert m.alpha[0] == pytest.approx(surface / (ETA0 * h), rel=0.05)
    assert one(Line("microstrip", w, h, 1, t=0.1 * MM, sigma=sigma), 4 * f).alpha[0] == pytest.approx(2 * m.alpha[0])


def test_the_number_of_panels_is_enough():
    line = Line("microstrip", 2.352 * MM, 1.6 * MM, 4.3, s=0.477 * MM, t=0.035 * MM, sigma=5.8e7)
    for name, m in modes(line, 2.6e9).items():
        fine = modes(line, 2.6e9, n=80)[name]
        assert [m.z0[0], m.er_eff[0], m.alpha[0]] == pytest.approx([fine.z0[0], fine.er_eff[0], fine.alpha[0]], rel=3e-3)


@pytest.mark.parametrize("bad", [{"w": 0}, {"kind": "slotline"}, {"er": 0.5}, {"s": 0}, {"sigma": 5.8e7}])
def test_wrong_input_is_refused(bad):
    with pytest.raises(ValueError):
        Line(**{"kind": "microstrip", "w": MM, "h": MM, "er": 4, **bad})


def extension(line):
    """Length that has the same capacitance as the open end."""
    m = one(line)
    return open_end(line).ground * C0 * m.z0[0] / np.sqrt(m.er_eff[0])


@pytest.mark.parametrize("er", [2.3, 4.3, 10])
@pytest.mark.parametrize("u", [0.3, 1, 2, 4])
def test_open_end_of_microstrip_against_a_formula(er, u):
    """Kirschning, Jansen and Koster (1981), good to 2.5 %."""
    line = Line("microstrip", u * MM, 1 * MM, er)
    e, p = one(line).er_eff[0], u**0.8544
    q1 = 0.434907 * (e**0.81 + 0.26) / (e**0.81 - 0.189) * (p + 0.236) / (p + 0.87)
    q2 = 1 + u**0.371 / (2.358 * er + 1)
    q3 = 1 + 0.5274 * np.arctan(0.084 * u ** (1.9413 / q2)) / e**0.9236
    q4 = 1 + 0.0377 * np.arctan(0.067 * u**1.456) * (6 - 5 * np.exp(0.036 * (1 - er)))
    q5 = 1 - 0.218 * np.exp(-7.5 * u)
    assert extension(line) == pytest.approx(q1 * q3 * q5 / q4 * MM, rel=0.08)


def test_open_end_of_wide_stripline_against_the_exact_limit():
    assert extension(Line("stripline", 3 * MM, 1 * MM, 2.5)) == pytest.approx(np.log(2) / np.pi * MM, rel=0.2)


def test_open_end_next_to_another_strip():
    line = {"kind": "microstrip", "w": 2 * MM, "h": 1 * MM, "er": 4.3}
    alone, near, far = open_end(Line(**line)), open_end(Line(**line, s=0.2 * MM)), open_end(Line(**line, s=10 * MM))
    assert alone.mutual == 0 and far.ground == pytest.approx(alone.ground, rel=0.01)
    assert abs(far.mutual) < 0.01 * alone.ground  # numerical noise
    assert near.mutual > 0.1 * near.ground and near.ground < alone.ground


def test_charge_per_metre_agrees_with_the_cross_section():
    line = Line("microstrip", 2 * MM, 1 * MM, 4.3)
    short, long = _finite(line, 2, 12), _finite(line, 4, 12)
    m = one(line)
    assert (long[1] - short[1]) / (long[0] - short[0]) == pytest.approx(np.sqrt(m.er_eff[0]) / C0 / m.z0[0], rel=0.01)


def test_via():
    h, d = 0.635 * MM, 0.3 * MM
    assert 0.1e-9 < via_inductance(h, d) < 0.3e-9
    assert via_inductance(h, 2 * d) < via_inductance(h, d) < via_inductance(2 * h, d)
    thin = MU0 * h / (2 * np.pi) * (np.log(2 * h / 1e-9) - 1.5)
    assert via_inductance(h, 2e-9) == pytest.approx(thin, rel=1e-4)
    with pytest.raises(ValueError):
        via_inductance(h, 0)


def test_several_strips_against_a_pair_and_one_strip():
    base = Line("microstrip", 1 * MM, 1 * MM, 4.3, t=0.035 * MM)
    c, air = capacitance_matrices(base, (1 * MM, 1 * MM), (0.3 * MM,), n=40)
    pair = modes(Line("microstrip", 1 * MM, 1 * MM, 4.3, s=0.3 * MM, t=0.035 * MM), LOW)
    for name, sign in (("even", 1), ("odd", -1)):
        own, own_air = c[0, 0] + sign * c[0, 1], air[0, 0] + sign * air[0, 1]
        assert pair[name].z0[0] == pytest.approx(1 / (C0 * np.sqrt(own * own_air)), rel=1e-6)
    far, _ = capacitance_matrices(base, (1 * MM, 2 * MM, 0.5 * MM), (60 * MM, 60 * MM))
    for i, w in enumerate((1, 2, 0.5)):
        m = one(Line("microstrip", w * MM, 1 * MM, 4.3, t=0.035 * MM))
        assert far[i, i] == pytest.approx(np.sqrt(m.er_eff[0]) / C0 / m.z0[0], rel=2e-3)
    with pytest.raises(ValueError):
        capacitance_matrices(base, (MM, MM), ())


@pytest.mark.parametrize("er, u1, u2, want, tolerance", [(5, 2, 1, 9.62, 0.1), (5, 3, 1, 28.04, 0.1), (2.3, 2, 1, 6.0, 0.15),
                                                         (10, 2, 1, 12.86, 0.35), (10, 3, 1, 37.27, 0.35)])
def test_capacitance_of_a_step(er, u1, u2, want, tolerance):
    """The formula of Gupta, Garg and Bahl (1979), good to 10 %, for h = 1 mm; at er = 10 it is lower than here."""
    formula = ((10.1 * np.log10(er) + 2.33) * u1 / u2 - 12.6 * np.log10(er) - 3.17) * np.sqrt(u1 * u2)
    assert formula == pytest.approx(want, abs=0.01)
    got = step(Line("microstrip", u1 * MM, MM, er), u2 * MM)
    assert got.capacitance * 1e15 == pytest.approx(want, rel=tolerance)


def test_step_in_the_limits():
    line = Line("microstrip", MM, MM, 4.3)
    assert step(line, MM) == Step(0.0, 0.0)
    small, large = step(line, 0.95 * MM), step(line, 0.3 * MM)
    end = open_end(line).ground
    assert 0 < small.capacitance < 0.01 * end < large.capacitance < end
    assert 0 < small.inductance < large.inductance
    assert step(replace(line, w=0.3 * MM), MM) == large  # the direction does not matter


def test_bend():
    line = Line("microstrip", 0.6 * MM, 0.6 * MM, 9.8)
    square, mitred = bend(line), bend(line, mitred=True)
    # the capacitance is close to that of a square of the line
    m = one(line)
    per_metre = np.sqrt(m.er_eff[0]) / C0 / m.z0[0]
    assert 0.5 < square.capacitance / (per_metre * line.w) < 1.5
    assert 0 < mitred.capacitance < square.capacitance and square.inductance >= 0 and mitred.inductance > 0
    with pytest.raises(ValueError):
        bend(Line("stripline", MM, MM, 4))
