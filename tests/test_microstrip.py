import pytest

pytest.importorskip("skrf")
from on_simulators.microstrip import Substrate, width_for_z0, z0_of_width
from on_simulators.planar import Line, modes

FR4 = Substrate("FR4", 1.6e-3, 4.4, 0.02)


@pytest.mark.parametrize("z0", [15.0, 50.0, 120.0])
def test_width_for_z0_and_back(z0):
    assert z0_of_width(FR4, width_for_z0(FR4, z0, 1e9), 1e9) == pytest.approx(z0, abs=0.01)


def test_50_ohm_on_fr4_is_about_3_mm():
    assert width_for_z0(FR4, 50.0, 1e9) == pytest.approx(3.0e-3, rel=0.05)


def test_impossible_impedance():
    with pytest.raises(ValueError, match="outside"):
        width_for_z0(FR4, 1.0, 1e9)


@pytest.mark.parametrize("ratio", [0.3, 1.0, 3.0, 8.0])
def test_agrees_with_the_field_of_planar(ratio):
    """At 100 MHz, where dispersion is nothing."""
    w = ratio * FR4.h_m
    field = modes(Line("microstrip", w=w, h=FR4.h_m, er=FR4.er, t=1e-6), 1e8)["single"].z0[0]
    thin = Substrate("thin", FR4.h_m, FR4.er, 0.0, t_m=1e-6, rough_m=0, f_spec_hz=1e8)
    assert z0_of_width(thin, w, 1e8) == pytest.approx(field, rel=0.01)
