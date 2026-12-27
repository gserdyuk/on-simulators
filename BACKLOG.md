# Backlog: development

Calculations of particular filters are planned in `on-synthesis`, `CALCULATIONS.md`.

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

- [x] **Link to Palace** (three-dimensional finite elements, by AWS), first version, 2026-12-27: SSH, settings, mesh of boxes, waveguide filters. Agrees
      with HPlane within 0.006.
- [ ] **Version 2: a queue of tasks** (wish of the user, 2026-12-27), so that nothing waits: `submit` gives a number at once, `status`, `result`, `cancel`.
      The runs already go on without the connection and wait for each other by a lock. Missing: order and list of the tasks, survival of a restart there,
      several small runs side by side if that is faster (12 processes are refused, there are 6 cores), and use from the optimizer.
- [x] **Printed filters in stripline**, 2026-12-27: strips with thickness, vias, wave ports, losses; upper half only. The ratio of impedances agrees with Planar
      within 0.3 %.
- [ ] Microstrip: a cover or an absorbing boundary, a layer of air.
- [ ] Speed of the stripline mesh: the fine lines at the edges cross the whole board, so many boxes are long and thin and the solver needs 50-100 steps
      instead of 10. Gmsh or a mesh with local refinement.
- [ ] Round shapes: needs Gmsh.
- [ ] Transitions between technologies, for example from microstrip to a waveguide in metallized ceramics.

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

- [ ] A check with a three-dimensional solver of somebody else, for example openEMS: HPlane and HGrid share the
      two-dimensional model and the description of the structure.
- [ ] **Number of modes by the size of the guide.** 550 per metre are too few for WR-90 with irises: S is off by 0.065, with 4000 by 0.005 (against Palace,
      2026-12-27). The user has to know it now; the default should follow the narrowest opening.
- [ ] Loss in the walls.
- [ ] Speed: use the symmetry of the filter and a frequency sweep with fewer points.

## 3. HGrid

- [ ] **Walls and inserts of any shape in the top view:** slanted, rounded, polygons. HPlane cannot do them. Start when
      the first article needs it.
- [ ] Walls between grid nodes; today the width of the port must be a multiple of the step.
