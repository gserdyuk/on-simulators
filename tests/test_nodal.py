import numpy as np
import pytest

from on_simulators import nodal
from on_simulators.nodal import Element, Port

F0 = 2e9
F = np.linspace(0.31e9, 5.03e9, 48)  # no line is exactly half a wave: there the formulas below divide by zero


def part(name, kind, nodes, **values):
    return Element(kind, nodes, values, name)


def device(*elements, rs=50, rl=50):
    return list(elements), [Port("in", rs, "a"), Port("out", rl, "z")]


def s_parameters(circuit, freq, **more):
    return nodal.s_parameters(*circuit, freq, **more)


def s21(circuit, freq, **more):
    return s_parameters(circuit, freq, **more)[1]


def chain(matrices):
    total = matrices[0]
    for m in matrices[1:]:
        total = total @ m
    a, b, c, d = total[:, 0, 0], total[:, 0, 1], total[:, 1, 0], total[:, 1, 1]
    return a, b, c, d


def line_abcd(z0, deg, q=np.inf):
    g = np.radians(deg) * F / F0 * (1j + 1 / (2 * q))
    return np.array([[np.cosh(g), z0 * np.sinh(g)], [np.sinh(g) / z0, np.cosh(g)]]).transpose(2, 0, 1)


def shunt_abcd(y):
    return np.array([[np.ones_like(y), 0 * y], [y, np.ones_like(y)]]).transpose(2, 0, 1)


@pytest.mark.parametrize("q", [np.inf, 80])
def test_lines_and_stubs_against_a_chain_of_two_ports(q):
    facts = device(part("T1", "line", ["a", "b"], z0=70, deg=60, f=F0), part("O1", "open_stub", ["b"], z0=40, deg=45, f=F0),
                   part("T2", "line", ["b", "z"], z0=30, deg=110, f=F0), part("S1", "short_stub", ["z"], z0=25, deg=90, f=F0),
                   rl=75)
    g = lambda deg: np.radians(deg) * F / F0 * (1j + 1 / (2 * q))
    a, b, c, d = chain([line_abcd(70, 60, q), shunt_abcd(np.tanh(g(45)) / 40), line_abcd(30, 110, q),
                        shunt_abcd(1 / np.tanh(g(90)) / 25)])
    want = 2 * np.sqrt(50 * 75) / (a * 75 + b + c * 50 * 75 + d * 50)
    assert np.allclose(s21(facts, F, line_q=None if q == np.inf else q), want)


def test_half_wave_line_is_transparent():
    facts = device(part("T1", "line", ["a", "z"], z0=12, deg=180, f=F0))
    assert s21(facts, F0)[0] == pytest.approx(-1)


def test_coupled_section_with_two_open_ends_against_its_impedance_matrix():
    ze, zo, te, to = 90, 40, np.radians(88) * F / F0, np.radians(80) * F / F0
    facts = device(part("S1", "coupled_lines", ["a", "free1", "free2", "z"], z0e=ze, z0o=zo, deg=88, deg_o=80, f=F0))
    z11 = -0.5j * (ze / np.tan(te) + zo / np.tan(to))
    z21 = -0.5j * (ze / np.sin(te) - zo / np.sin(to))
    assert np.allclose(s21(facts, F), 2 * 50 * z21 / ((z11 + 50) ** 2 - z21**2))


def test_without_deg_o_both_modes_have_the_same_length():
    nodes = ["a", "free1", "free2", "z"]
    same = [s21(device(part("S1", "coupled_lines", nodes, z0e=90, z0o=40, deg=90, f=F0, **more)), F) for more in ({}, {"deg_o": 90})]
    assert np.allclose(*same)


def test_uncoupled_pair_is_a_plain_line():
    pair = device(part("S1", "coupled_lines", ["a", "z", "0", "0"], z0e=60, z0o=60, deg=70, f=F0))
    assert np.allclose(s21(pair, F), s21(device(part("T1", "line", ["a", "z"], z0=60, deg=70, f=F0)), F))


def test_edge_coupled_filter_designed_by_inverters():
    """Impedances of arXiv 2110.04118, Table 1: four resonators, 2.58 GHz."""
    z = [(72.2092, 38.8915), (54.6432, 46.0886), (53.3393, 47.0556), (54.6435, 46.0884), (72.2092, 38.8915)]
    n = ["a", "n1", "n2", "n3", "n4", "z"]
    facts = device(*[part(f"S{i}", "coupled_lines", [n[i], f"p{i}", f"q{i}", n[i + 1]], z0e=e, z0o=o, deg=90, f=2.58e9)
                     for i, (e, o) in enumerate(z)])
    f = np.linspace(2.3e9, 2.86e9, 561)
    loss = -20 * np.log10(np.abs(s21(facts, f)))
    band = f[loss < 3]
    assert (band[0] + band[-1]) / 2 == pytest.approx(2.58e9, rel=1e-3) and loss.min() < 0.01
    lossy = -20 * np.log10(np.abs(s21(facts, f, line_q=lambda f: 200 * np.sqrt(f / 2.58e9))))
    assert lossy.min() > 1


def test_wrong_quality_factor_is_refused():
    with pytest.raises(ValueError):
        s21(device(part("T1", "line", ["a", "z"], z0=50, deg=90, f=F0)), F, line_q=0)


def test_reflection_of_a_lossless_circuit():
    facts = device(part("T1", "line", ["a", "b"], z0=70, deg=60, f=F0), part("O1", "open_stub", ["b"], z0=40, deg=45, f=F0),
                   part("T2", "line", ["b", "z"], z0=30, deg=110, f=F0), rl=75)
    s11, s21_ = s_parameters(facts, F)
    assert np.allclose(np.abs(s11) ** 2 + np.abs(s21_) ** 2, 1)
    load = device(part("R1", "R", ["a", "z"], R=1e-6), rl=100)
    assert s_parameters(load, F0)[0][0] == pytest.approx(1 / 3)


def test_two_coupled_strips_agree_with_the_pair():
    c0 = 299792458.0
    (ze, ee), (zo, eo) = (74.0, 3.2), (34.0, 2.6)
    ce, co, ae, ao = (np.sqrt(v) / c0 / z for z, v in ((ze, ee), (zo, eo), (ze * np.sqrt(ee), 1), (zo * np.sqrt(eo), 1)))
    nodes = ["a", "free1", "free2", "z"]
    strips = part("S", "coupled_strips", nodes, length=0.02, c11=(ce + co) / 2, c22=(ce + co) / 2, c12=(ce - co) / 2,
                  air11=(ae + ao) / 2, air22=(ae + ao) / 2, air12=(ae - ao) / 2)
    deg = lambda e: 360 * F0 * 0.02 * np.sqrt(e) / c0
    pair = part("S", "coupled_lines", nodes, z0e=ze, z0o=zo, deg=deg(ee), deg_o=deg(eo), f=F0)
    assert np.allclose(s_parameters(device(strips), F, line_q=90), s_parameters(device(pair), F, line_q=90))


def test_transformer_scales_the_load():
    facts = device(part("T1", "transformer", ["a", "0", "z", "0"], n=2), rl=50)  # the source sees 4 * 50 ohm
    s11, through = s_parameters(facts, F)
    assert np.allclose(s11, 0.6) and np.allclose(through, 0.8)
    turned = device(part("T1", "transformer", ["a", "0", "0", "z"], n=2), rl=50)
    assert np.allclose(s21(turned, F), -0.8)


def test_balanced_circuit_equals_its_half():
    r = part("R2", "R", ["z", "0"], R=1e3)
    half = device(part("L1", "L", ["a", "z"], L=5e-9), part("C1", "C", ["z", "0"], C=2e-12), r)
    full = [part("L1", "L", ["a", "z"], L=5e-9), part("L2", "L", ["a2", "z2"], L=5e-9), part("C1", "C", ["z", "z2"], C=1e-12), part("R1", "R", ["z2", "0"], R=1e3), r]
    ports = [Port("in", 100, "a", "a2"), Port("out", 100, "z", "z2")]
    assert np.allclose(s_parameters((full, ports), F), s_parameters(half, F))


def test_a_third_port_is_terminated():
    """A plain junction of three 50 ohm lines: every port sees 25 ohm."""
    r = [part("R1", "R", ["a", "z"], R=1e-6), part("R2", "R", ["a", "c"], R=1e-6)]
    facts = device(*r)
    facts[1].append(Port("third", node="c"))
    s11, through = s_parameters(facts, F)
    assert np.allclose(s11, -1 / 3) and np.allclose(through, 2 / 3)


def test_loop_of_ideal_transformers_is_not_singular():
    """Two equal transformers in parallel: how the current is shared is undefined, the response is not."""
    twins = [part(name, "transformer", ["a", "0", "z", "0"], n=2) for name in ("T1", "T2")]
    s11, through = s_parameters(device(*twins), np.linspace(1e6, 1e10, 2000))
    assert np.allclose(s11, 0.6, atol=1e-6) and np.allclose(through, 0.8, atol=1e-6)


def test_part_that_floats_behind_transformers():
    parts = [part("T1", "transformer", ["a", "0", "p", "m"], n=1), part("L1", "L", ["p", "q"], L=5e-9),
             part("T2", "transformer", ["q", "m", "z", "0"], n=1)]
    direct = device(part("L1", "L", ["a", "z"], L=5e-9))
    assert np.allclose(s_parameters(device(*parts), F), s_parameters(direct, F), atol=1e-6)


def test_loss_of_coils_and_capacitors():
    parts = [part("L1", "L", ["a", "z"], L=5e-9), part("C1", "C", ["z", "0"], C=2e-12)]
    w = 2 * np.pi * F
    a, b, c, d = chain([np.array([[np.ones_like(F), w * 5e-9 * (1j + 1 / 40)], [0 * F, np.ones_like(F)]]).transpose(2, 0, 1),
                        shunt_abcd(w * 2e-12 * (1j + 1 / 200))])
    got = s_parameters(device(*parts), F, coil_q=40, capacitor_q=200)[1]
    assert np.allclose(got, 2 / (a + b / 50 + c * 50 + d))


def test_chain_of_r_l_c_with_inner_nodes():
    """A real capacitor: 0.3 ohm, 0.5 nH and 10 pF in a row, to the ground."""
    parts = [part("R", "R", ["a", "p"], R=0.3), part("L", "L", ["p", "q"], L=0.5e-9), part("C", "C", ["q", "0"], C=10e-12), part("T", "line", ["a", "z"], z0=50, deg=30, f=F0)]
    w = 2 * np.pi * F
    y = 1 / (0.3 + 1j * w * 0.5e-9 + 1 / (1j * w * 10e-12))
    assert np.allclose(np.abs(s21(device(*parts), F)), np.abs(2 / (2 + 50 * y)))


def test_what_is_not_known_is_refused():
    with pytest.raises(ValueError, match="D1: diode"):
        s21(device(part("D1", "diode", ["a", "z"])), F)
    with pytest.raises(ValueError, match="positive"):
        s21(device(part("R1", "R", ["a", "z"], R=1)), 0)
