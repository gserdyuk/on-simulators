# Backlog

State on 2026-12-26: two simulators, HPlane 1 and HGrid 1, for the same structures. They are called from Python; the geometry is assembled in code, so every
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
