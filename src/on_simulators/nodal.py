"""S-parameters of a circuit by nodal analysis: L, C, R, ideal transformers, transmission lines, stubs and coupled lines between any nodes.

Any number of inner nodes and of ports. Transmission lines are kept as equations between the voltages and currents of their ends. Unlike an
admittance matrix this has no infinite values, also for a line of exactly half a wave.

    parts = [Element("R", ("in", "a"), {"R": 0.3}), Element("L", ("a", "b"), {"L": 0.5e-9}), Element("C", ("b", "0"), {"C": 10e-12})]
    s11, s21 = s_parameters(parts, [Port("in"), Port("out")], freq_hz)

Node "0" is the ground."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

VERSION = 1  # goes up when results change; also in the card
LINES = ("line", "open_stub", "short_stub", "coupled_lines", "coupled_strips")
C0 = 299792458.0

TINY = 1e-10  # leak and winding resistance against the port impedance: far below any real loss


@dataclass(frozen=True)
class Element:
    """kind: nodes; values in SI units, electrical lengths in degrees at the frequency f

    L, C, R: two; L, C, R
    transformer: primary +, -, secondary +, -; n = V1 / V2
    line: two; z0, deg, f
    open_stub, short_stub: one; z0, deg, f
    coupled_lines: start and end of one strip, start and end of the other; z0e, z0o, deg, f, optional deg_o for the odd mode
    coupled_strips: start and end of every strip; length, c11, c12, c22, ... with and air11, air12, air22, ... without the dielectric, F/m"""

    kind: str
    nodes: Sequence[str]
    values: Mapping[str, float]
    name: str = ""  # for messages


@dataclass(frozen=True)
class Port:
    name: str
    ohm: float = 50.0
    node: str = ""  # by default the name
    minus: str = "0"  # another node for a balanced port

    def __post_init__(self):
        if not self.node:
            object.__setattr__(self, "node", self.name)


def _modes(e: Element, own_node: str):
    """Conductors (start, end), shapes of the voltages and of the currents as columns, impedance and electrical length
    of every mode, frequency of this length. The transposed shapes of the currents invert those of the voltages."""
    given = e.values
    if e.kind == "coupled_lines":  # equal strips: the even and the odd mode do not exchange power
        a, a_end, b, b_end = e.nodes
        shapes = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        return ([(a, a_end), (b, b_end)], shapes, shapes, [given["z0e"], given["z0o"]],
                [given["deg"], given.get("deg_o", given["deg"])], given["f"])
    if e.kind == "coupled_strips":
        count = len(e.nodes) // 2
        c, air = (np.array([[given[f"{name}{min(i, j) + 1}{max(i, j) + 1}"] for j in range(count)] for i in range(count)])
                  for name in ("c", "air"))
        root = np.linalg.cholesky(air)
        inverse = np.linalg.inv(root)
        er_eff, turned = np.linalg.eigh(inverse @ c @ inverse.T)
        slowness = np.sqrt(er_eff) / C0  # s/m
        return (list(zip(e.nodes[::2], e.nodes[1::2])), inverse.T @ turned, root @ turned, 1 / (C0 * np.sqrt(er_eff)),
                360e9 * given["length"] * slowness, 1e9)
    # the free end of an open stub is a node of its own
    end = {"line": e.nodes[-1], "open_stub": own_node, "short_stub": "0"}[e.kind]
    return [(e.nodes[0], end)], np.eye(1), np.eye(1), [given["z0"]], [given["deg"]], given["f"]


def s_parameters(elements: Sequence[Element], ports: Sequence[Port], freq_hz, source: str = "in", load: str = "out",
                 line_q: float | Callable[[np.ndarray], np.ndarray] | None = None, coil_q: float | None = None,
                 capacitor_q: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(S11, S21) from the port `source` to the port `load`; all other ports are terminated. Without `line_q`
    the lines have no loss; `line_q` is their unloaded quality factor, a number or a function of frequency.
    `coil_q` and `capacitor_q` are the same for coils and capacitors, constant over frequency.
    The electrical length grows in proportion to frequency."""
    named = {p.name: p for p in ports}
    a, b = named[source], named[load]
    ohm_a, ohm_b = a.ohm, b.ohm
    freq = np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(freq <= 0):
        raise ValueError("frequency must be positive")
    w = 2 * np.pi * freq
    lines = {i: _modes(e, f"\0{i}") for i, e in enumerate(elements) if e.kind in LINES}  # no node of the user has such a name
    ends = {n for conductors, *_ in lines.values() for pair in conductors for n in pair}
    names = sorted(({n for e in elements for n in e.nodes} | ends) - {"0"})
    index = {n: i for i, n in enumerate(names)}
    transformers = [e for e in elements if e.kind == "transformer"]
    size = len(names) + sum(2 * len(conductors) for conductors, *_ in lines.values()) + len(transformers)
    y = np.zeros((w.size, size, size), complex)

    if any(e.kind == "transformer" for e in elements):  # a part behind transformers may float: tie it to the ground
        y[:, range(len(names)), range(len(names))] += TINY / ohm_a

    def add(p: str, q: str, value) -> None:
        for m, n, sign in ((p, p, 1), (q, q, 1), (p, q, -1), (q, p, -1)):
            if m != "0" and n != "0":
                y[:, index[m], index[n]] += sign * value

    def add_line(row: int, conductors, volts, amps, z0, degrees, f0: float) -> None:
        """Unknowns from `row`: currents into the starts, then out of the ends, of all conductors."""
        count = len(conductors)
        theta = np.radians(degrees)[None] * freq[:, None] / f0
        gamma = 1j * theta
        if line_q is not None:
            q = np.broadcast_to(line_q(freq) if callable(line_q) else line_q, freq.shape)
            if np.any(q <= 0):
                raise ValueError("line_q must be positive")
            gamma = gamma + theta / (2 * q[:, None])
        z = np.array(z0)
        cosh = np.einsum("ik,fk,jk->fij", volts, np.cosh(gamma), amps)
        series = np.einsum("ik,fk,jk->fij", volts, z * np.sinh(gamma), volts)
        shunt = np.einsum("ik,fk,jk->fij", amps, np.sinh(gamma) / z, amps)
        for i, (start, end) in enumerate(conductors):
            into, out = row + i, row + count + i
            if start != "0":
                y[:, index[start], into] += 1
                y[:, into, index[start]] += 1  # V(start) = cosh V(end) + z0 sinh I(end)
            if end != "0":
                y[:, index[end], out] -= 1
            y[:, out, into] += 1  # I(start) = sinh / z0 V(end) + cosh I(end)
            for j, (_, far) in enumerate(conductors):
                y[:, into, row + count + j] -= series[:, i, j]
                y[:, out, row + count + j] -= cosh[:, j, i]
                if far != "0":
                    y[:, into, index[far]] -= cosh[:, i, j]
                    y[:, out, index[far]] -= shunt[:, i, j]

    row = len(names)
    for i, e in enumerate(elements):
        if e.kind == "L":
            add(*e.nodes, 1 / (1j * w * e.values["L"] + (w * abs(e.values["L"]) / coil_q if coil_q else 0)))
        elif e.kind == "C":
            add(*e.nodes, 1j * w * e.values["C"] + (w * abs(e.values["C"]) / capacitor_q if capacitor_q else 0))
        elif e.kind == "R":
            add(*e.nodes, 1 / e.values["R"])
        elif e.kind in LINES:
            add_line(row, *lines[i])
            row += 2 * len(lines[i][0])
        elif e.kind == "transformer":  # the unknown is the current into the primary; V1 = n V2, I2 = -n I1
            for node, turns in zip(e.nodes, (1, -1, -e.values["n"], e.values["n"])):
                if node != "0":
                    y[:, index[node], row] += turns
                    y[:, row, index[node]] += turns
            # a loop of ideal windings would leave its current undefined and the matrix singular
            y[:, row, row] -= TINY * ohm_a
            row += 1
        else:
            raise ValueError(f"{e.name or e.kind}: {e.kind} cannot be calculated yet")
    for p in ports:  # the other ports are matched too
        add(p.node, p.minus, 1 / p.ohm)
    current = np.zeros((w.size, size, 1), complex)
    current[:, index[a.node]] = 1  # 1 A into the source port, the same as an open voltage of ohm_a volts
    if a.minus != "0":
        current[:, index[a.minus]] = -1
    v = np.linalg.solve(y, current)[:, :, 0]
    v_a, v_b = (v[:, index[p.node]] - (v[:, index[p.minus]] if p.minus != "0" else 0) for p in (a, b))
    return 2 * v_a / ohm_a - 1, 2 * v_b / np.sqrt(ohm_a * ohm_b)
