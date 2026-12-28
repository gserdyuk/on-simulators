# on-simulators

Electromagnetic (EM) simulators of microwave devices. Each simulator is a module in `src/on_simulators/`
and a card with the same name in `cards/`: method, inputs and outputs, where it fits and where it does not, range,
checks, known gaps.

| Simulator | What it calculates |
|---|---|
| [HPlane](cards/hplane.json) | S11 and S21 of waveguide filters whose shape does not change along the height |
| [HGrid](cards/hgrid.json) | The same structures on a grid of finite differences: slower, less accurate, checks HPlane |
| [Planar](cards/planar.json) | Microstrip and stripline: impedance, effective permittivity and loss of one strip or a pair, several coupled strips, open ends, steps, bends, vias |
| [Palace](cards/palace.json) | Link to the finite element program Palace on another computer: three-dimensional, slow, checks the others |

HPlane and HGrid take the same description of a structure (`structure.py`).

Rules:

- The version (`VERSION` in the module, `version` in the card) goes up when results change. It is written into
  device cards, so it is clear what produced a number.
- A simulator knows nothing about device cards and articles: it takes only geometry and materials.
- A new simulator is compared with a formula or an independent calculation; the checks are in `tests/`.

Used by `article-rag` (`scripts/simulate_hplane.py`, `src/article_rag/planar.py`); the results go to `circuit-cards`. `article-rag` looks for this
folder next to itself; another place is set in its `.env` as `ON_SIMULATORS`.

Built for a private chain of tools for filters: names of other repositories in the plans and cards may lead nowhere.

## In another project

    uv add "on-simulators @ git+https://github.com/gserdyuk/on-simulators"

Then `palace.local.json` is looked for in the folder `.on-simulators` of your home, or where the environment variable `PALACE_SETTINGS` says.

## Palace on another computer

SSH must log in there by key. Copy the settings you want to change from `src/on_simulators/palace.default.json` to `palace.local.json` here (not in git), at least `host`,
`user` and `command`; every setting can also be given in the command line.

    python scripts/run_palace.py --check
    python scripts/run_palace.py my_filter.json --host 192.168.0.7 --processes 4 --expected 900

The runs stand in a queue on that computer (`src/on_simulators/palace_queue.sh`, copied there with every run, nothing to install) and go one at a time,
also when this computer is off. `--expected` is your estimate in seconds, a run is stopped after twice this time.

    python scripts/run_palace.py my_filter.json --submit --expected 900    prints the name of the run
    python scripts/run_palace.py --status
    python scripts/run_palace.py --get NAME --results results/my_filter
    python scripts/run_palace.py --cancel NAME

Plans: [BACKLOG.md](BACKLOG.md).

Tests: `python -m pytest`, needs numpy and pytest; one test also gmsh (`mesh` in `pyproject.toml`).

Licence: [Apache-2.0](LICENSE). The optional package gmsh is under the GPL and not part of this repository.
