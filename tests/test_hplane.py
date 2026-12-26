import numpy as np
import pytest

from on_simulators import hgrid
from on_simulators.hplane import C0, Ellipse, Section, Structure, s_parameters

A, F = 0.058, np.array([3.3e9, 3.7e9, 4.2e9])


def test_dielectric_slab_matches_the_formula():
    eps, d = 3.55 * (1 - 0.0053j), 0.02
    s11, s21 = s_parameters(Structure([Section(0, A, 0.01), Section(0, A, d, eps), Section(0, A, 0.01)]), F)
    k0 = 2 * np.pi * F / C0
    g0, g = (np.sqrt((np.pi / A) ** 2 - k0**2 * e + 0j) for e in (1, eps))
    r, t = (g0 - g) / (g0 + g), np.exp(-g * d)
    port = np.exp(-2 * g0 * 0.01)
    assert s11 == pytest.approx(port * r * (1 - t**2) / (1 - r**2 * t**2))
    assert s21 == pytest.approx(port * t * (1 - r**2) / (1 - r**2 * t**2))


def test_lossless_structure_keeps_the_power():
    post = [Ellipse(0.015, 0.0195, 0.014, 0.01, 3.0)]  # it enters the port guide
    s11, s21 = s_parameters(Structure([Section(0, A, 0.01), Section(0, 0.03, 0.03), Section(0, A, 0.01)], post), F)
    assert np.abs(s11) ** 2 + np.abs(s21) ** 2 == pytest.approx(1)


def test_hgrid_on_a_slab_and_on_the_power():
    eps, d = 2.55 * (1 - 0.0053j), 0.02
    slab = Structure([Section(0, A, 0.01), Section(0, A, d, eps), Section(0, A, 0.0102)])  # ends between two nodes
    assert np.abs(np.array(hgrid.s_parameters(slab, F)) - np.array(s_parameters(slab, F))).max() < 0.01
    post = [Ellipse(0.015, 0.0195, 0.014, 0.01, 3.0)]
    step = Structure([Section(0, A, 0.01), Section(0, 0.03, 0.03), Section(0, A, 0.01)], post)
    s11, s21 = hgrid.s_parameters(step, F, 1e-3)
    assert np.abs(s11) ** 2 + np.abs(s21) ** 2 == pytest.approx(1)
