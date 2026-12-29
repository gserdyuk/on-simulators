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
- [x] **Version 2: a queue of tasks** (wish of the user), 2026-12-28: `submit` gives a name at once, `status`, `result`, `cancel`; the queue is on that computer,
      goes on without the connection and, with the next call, after a restart. The limit of time is twice the expected time (wish of the user).
- [x] Switching the computer off from the queue (wish of the user), 2026-12-29: `shutdown`, `stay_on`; tried on the real computer.
- [ ] Queue: several small runs side by side if that is faster (12 processes are refused, there are 6 cores); use from the optimizer.
- [x] **Printed filters in stripline**, 2026-12-27: strips with thickness, vias, wave ports, losses; upper half only. The ratio of impedances agrees with Planar
      within 0.3 %.
- [ ] Microstrip: a cover or an absorbing boundary, a layer of air.
- [x] Speed of the stripline mesh, 2026-12-28: tetrahedra of Gmsh (`tetrahedra`), fine only at the edges, against boxes. Ring filter of `on-synthesis`, six
      frequencies, S21 in dB; loss in the passband agrees everywhere within 0.12 dB.

      | mesh, finest | order | unknowns | steps of the solver | time | at 1.2 GHz | at 5.4 GHz |
      |---|---|---|---|---|---|---|
      | boxes, 0.1 mm, the best we have | 3 | - | - | 1046 s, more frequencies | 22.97 | 26.06 |
      | boxes, 0.1 mm, the default | 2 | 269 000 | 64-112 | 230 s | 24.15 | 24.49 |
      | boxes, 0.2 mm | 2 | 142 000 | 67-113 | 108 s | 25.03 | 23.31 |
      | boxes, 0.3 mm | 3 | 239 000 | 44-71 | 239 s | 24.14 | 23.72 |
      | **nested boxes, 0.1 mm** | 2 | 126 000 | 59-95 | **105 s** | 24.19 | 24.48 |
      | nested boxes, 0.2 mm | 2 | 70 000 | 63-98 | 56 s | 25.19 | 23.27 |
      | nested boxes, 0.1 mm | 3 | 418 000 | 43-71 | 497 s | 22.97 | 26.06 |
      | tetrahedra, 0.1 mm | 2 | 406 000 | 14-16 | 153 s | 26.29 | 20.74 |
      | tetrahedra, 0.2 mm | 2 | 133 000 | 23-32 | 81 s | 36.00 | 16.36 |
      | tetrahedra, 0.2 mm | 3 | 368 000 | 20-24 | 295 s | 26.37 | 21.44 |

      Boxes stay: they may be thin across an edge and long along it, tetrahedra may not. For a first look take boxes with 0.2 mm, half the time.
- [x] Nested boxes (`nested.py`, `nested=True`), 2026-12-28: small boxes only near the strips, corners hang on the faces of large ones; format MFEM NC v1.1.
      Ring filter: 4,958 boxes instead of 10,235, half the unknowns and less than half the time, S21 within 0.2 dB of the graded mesh (table above).
      No corner may hang on a wave port: MFEM 4.10 takes the port out as a mesh of its own and cannot read faces there which are divided along one axis
      (`ParentFaceNodes`). MFEM also warns that it cannot prune such meshes: every process keeps the whole tree.
      The ring folded into 8 upright strips: 9,406 boxes instead of 23,815, 170 s instead of 373 s, |S| the same within 0.001 at 63 frequencies. The more strips,
      the more it gains: 2.1 times fewer boxes for 2 strips, 2.6 for 10. With only the needed lines on the ports 9,193 boxes, 139 s.
- [x] The queue went on by itself after a real power cut, 2026-12-28: the interrupted run began anew as soon as a waiting `result` reached the computer again.
- [ ] Nested boxes for waveguide filters (`task`); a circuit with few strips on a large board, where they should gain more.
- [ ] Two box meshes, 0.2 and 0.1 mm, continued in a straight line to 0 give 23.3 and 25.7 dB, close to the best run in a third of its time. One case only: check
      on another circuit before it is used.
- [x] Metal of any polygon (`Stripline.shapes`, `shapes_task`), 2026-12-28, with `tetrahedra`: fans of `on-synthesis/scripts/stubs.py`, 30 s for one stub.
- [ ] Round vias with `tetrahedra`.
- [x] Mitred corners (`Stripline.mitres`), 2026-12-28: prisms as in the next line; one corner agrees within 0.0003 in S11 with a mesh twice as fine. Nested boxes are now
      the default for striplines, version 2 of the card.
- [ ] Strips at 45 degrees in a nested mesh: prisms (triangles seen from the top, pulled up through the layers) next to the slanted
      edge, boxes elsewhere; the upright sides of both are rectangles and fit. Tetrahedra next to boxes would need pyramids between them.
- [ ] Transitions between technologies, for example from microstrip to a waveguide in metallized ceramics.

## Circuits

- [x] Nodal analysis (`nodal`), moved from article-rag, 2026-12-29 (decided by the user).
- [ ] A block given by its impedance or S matrix over frequency as an element, for example the model of FEM or a result of Palace with capacitors and wires
      connected. phasos2 does this for its monoblock by hand (`monoblock/circuit.py`).
- [ ] Formulas that are still elsewhere: LC ladder and coupling matrix in `article_rag/profiles/filters.py`, ladder on scikit-rf in phasos2 (`lumped.py`). They check
      the nodal analysis, so being separate is of use.

## FEM (NGSolve)

- [x] Moved from phasos2, 2026-12-29 (decided by the user), with its reduced model.
- [x] Compare with Palace on the monoblock, 2026-12-29: resonances of Palace are lower by 0.5-0.6 % on the same mesh, order 2; Q of the dielectric agrees.
- [ ] Find the reason. Not the reduced model, the mesh or the outer boundary. Next, in Palace: orders 1 and 3; without cutting the mesh along the thin metal
      (`CrackInternalBoundaryElements`); a body with a thin inner sheet whose resonance is known by a formula, in both programs.
- [ ] Several dielectrics; an absorbing boundary.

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
