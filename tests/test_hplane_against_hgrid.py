"""HPlane against HGrid, which calculates the field by another method. The three filters are from arXiv 1909.00723, Tables I-III, with er = 2.55
and without loss. The width of the port guide is 58 mm instead of 58.17 mm so that the walls fall on the grid."""
import numpy as np
import pytest

from on_simulators.hgrid import s_parameters as reference
from on_simulators.hplane import Ellipse, Section, Structure, s_parameters

A, W = 0.058, 0.030


def chain(sections, start, gaps, radii, eps):
    ellipses, z = [], start
    for gap, r in zip(gaps, radii):
        ellipses.append(Ellipse(W / 2, z + (gap + r) * 1e-3, 0.014, r * 1e-3, eps))
        z += (gap + 2 * r) * 1e-3
    return Structure(sections, ellipses)


def air_holes(l1, l2, l3, l4, r1, r2, r3, er=2.55):
    ends = [Section(0, A, 0.010), Section(0, A, 0.007, er)]
    return chain([*ends, Section(0, W, 0.258847, er), *ends[::-1]], 0.017,
                 [l1, l2, l3, l4, l3, l2], [r1, r2, r3, r3, r2, r1], 1.0)


def posts(er=2.55):
    port = Section(0, A, 0.015)
    return chain([port, Section(0, W, 0.245016), port], 0.015, [-0.439, 24.6, 28.474, 28.474, 24.6],
                 [13.619, 14.208, 14.219, 14.208, 13.619], er)


FILTERS = {
    "holes 120 MHz": air_holes(0, 22.11, 23.23, 23.13, 4.859, 14.54, 16.86),
    "posts 120 MHz": posts(),
    "holes 175 MHz": air_holes(8.25, 22.059, 23.255, 23.411, 6.752, 11.702, 13.623),
}


def test_steps_and_holes_with_loss():
    er = 3.55 * (1 - 0.0053j)
    wide, block = Section(0, A, 0.012), Section(0, A, 0.007, er)
    holes = [Ellipse(0.015, 0.031, 0.014, 0.008, 1.0), Ellipse(0.015, 0.063, 0.014, 0.012, 1.0)]
    structure, f = Structure([wide, block, Section(0, W, 0.06, er), block, wide], holes), [3.3e9, 3.7e9, 4.2e9]
    ours = np.array(s_parameters(structure, f))
    coarse, fine = (np.abs(np.array(reference(structure, f, h)) - ours).max() for h in (1e-3, 0.5e-3))
    assert fine < 0.015 and fine < coarse  # the difference is that of the grid


@pytest.mark.parametrize("name", FILTERS)
def test_filters(name):
    f = np.array([3.60, 3.64, 3.68, 3.72, 3.80]) * 1e9
    ours, other = (np.array(s) for s in (s_parameters(FILTERS[name], f), reference(FILTERS[name], f)))
    print(name, "S11, S21 in dB\n", *(np.round(20 * np.log10(np.abs(s)), 2) for s in (ours, other)), sep="\n")
    print("largest difference: complex", np.abs(ours - other).max(), "magnitude", np.abs(np.abs(ours) - np.abs(other)).max())
    assert np.abs(np.abs(ours) - np.abs(other)).max() < 0.05


def test_hgrid_refuses_walls_off_the_grid():
    port = Section(0, 0.05817, 0.01)
    with pytest.raises(ValueError, match="grid"):
        reference(Structure([port, port]), [3.7e9])
