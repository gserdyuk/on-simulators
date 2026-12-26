# on-simulators

Electromagnetic (EM) simulators of microwave devices. Each simulator is a module in `src/on_simulators/`
and a card with the same name in `cards/`: method, inputs and outputs, where it fits and where it does not, range,
checks, known gaps.

| Simulator | What it calculates |
|---|---|
| [HPlane](cards/hplane.json) | S11 and S21 of waveguide filters whose shape does not change along the height |
| [HGrid](cards/hgrid.json) | The same structures on a grid of finite differences: slower, less accurate, checks HPlane |
| [Planar](cards/planar.json) | Microstrip and stripline: impedance, effective permittivity and loss of one strip or a pair, several coupled strips, open ends, steps, bends, vias |

HPlane and HGrid take the same description of a structure (`structure.py`).

Rules:

- The version (`VERSION` in the module, `version` in the card) goes up when results change. It is written into
  device cards, so it is clear what produced a number.
- A simulator knows nothing about device cards and articles: it takes only geometry and materials.
- A new simulator is compared with a formula or an independent calculation; the checks are in `tests/`.

Used by `article-rag` (`scripts/simulate_hplane.py`, `src/article_rag/planar.py`); the results go to `circuit-cards`. `article-rag` looks for this
folder next to itself; another place is set in its `.env` as `ON_SIMULATORS`.

Plans: [BACKLOG.md](BACKLOG.md).

Tests: `python -m pytest`, needs numpy and pytest.
