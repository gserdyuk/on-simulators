# Backlog

State on 2026-12-26: HPlane 1 and HGrid 1 for the same waveguide structures, Planar 1 for straight printed lines. They are called from Python; the geometry is assembled in code, so every
new article needs its own small script (example: `article-rag/scripts/simulate_hplane.py`).

The order is a proposal.

## 1. Reuse

- [ ] **Problem file.** One format for all simulators, a file and not code: geometry, materials, ports, frequencies,
      units. Each simulator says in its card which shapes it accepts. Start with what HPlane needs, do not design
      for unknown simulators.
- [ ] **Result file.** One format: Touchstone plus the simulator, its version, settings, the problem it solved,
      convergence and warnings.
- [ ] **Input check.** Refuse a problem outside the limits of the card with a clear message. Today HPlane checks
      nothing (HGrid checks only the walls): a frequency outside the TE10 range, a section that does not fit its neighbour or overlapping ellipses
      give a wrong number silently.
- [ ] **Convergence check.** Repeat the run with finer settings and report the difference together with the result.
- [ ] **One entry point.** `run(problem) -> result`, the same for every simulator, and a command line.
- [ ] **Choice of a simulator** by its card: suitable shapes, range, cost of a run.
- [ ] **Version rules.** What raises the version, and how old results are recalculated or marked.
- [ ] **From a device card to a problem.** The symbols of an article (`l1`, `r2`) do not say where a part is. Decide
      whether the device card should hold the geometry itself; this belongs to `article-rag` and `circuit-cards`.

## Palace

- [ ] **Link to Palace** (three-dimensional finite elements, by AWS). The user has installed it on another, powerful computer (2026-12-27).
      Needed: how to reach that computer, a mesh from our geometry, the task and the results in our formats, a card.
      First check: a waveguide filter that HPlane already solves. Then: printed filters found by `on-synthesis`, and transitions between
      technologies, for example from microstrip to a waveguide in metallized ceramics.

## Planar conductors of any shape

- [ ] **Stripline and microstrip of any shape in the top view** (wish of 2026-12-26): bends, hairpins, open loops, taps,
      gaps, coupling between parts that are not neighbours. Proposal: method of moments for the currents in the metal
      layer, with the layers of the substrate in the Green's function. Check against `planar` (straight and coupled
      lines) and a published filter. Slot lines and coplanar lines later.

## Planar

- [ ] Gaps in line, T junctions, a cover.
- [ ] The capacitance of a step is 30 % above the formula of Gupta at er = 10 and agrees with it at er = 5: find out why.
- [ ] The frequency correction for the modes of a pair has its own published formula; today that of one strip is used.
- [ ] Metal loss of a narrow strip against a published value.

## 2. HPlane

- [ ] **Return loss of arXiv 1909.00723:** 10, 15 and 18 dB instead of the stated 20 dB. Centre and bandwidth agree
      with er = 2.55. Not explained; the height of the narrow section is an assumption.
- [ ] A second published filter from another article with a known response, to check HPlane without fitting er.
- [ ] A check with a three-dimensional solver of somebody else, for example openEMS: HPlane and HGrid share the
      two-dimensional model and the description of the structure.
- [ ] Loss in the walls.
- [ ] Speed: use the symmetry of the filter and a frequency sweep with fewer points.

## 3. HGrid

- [ ] **Walls and inserts of any shape in the top view:** slanted, rounded, polygons. HPlane cannot do them. Start when
      the first article needs it.
- [ ] Walls between grid nodes; today the width of the port must be a multiple of the step.
