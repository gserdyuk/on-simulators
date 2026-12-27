"""Run a Palace task on another computer and bring the tables back.

    python scripts/run_palace.py --check
    python scripts/run_palace.py my_filter.json --results results/my_filter
    python scripts/run_palace.py my_filter.json --host 192.168.0.7 --processes 4 --timeout 1800

The mesh is taken from the configuration ("Model": "Mesh"), from its folder. Without options the settings are those of palace.default.json
and, over it, of your palace.local.json; see the beginning of src/on_simulators/palace.py."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from on_simulators import palace


def read_config(text: str) -> dict:
    """JSON as in the examples of Palace: with // comments and commas before a closing bracket."""
    text = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*', lambda m: m[1] or "", text)
    return json.loads(re.sub(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', lambda m: m[1] or "", text))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--check", action="store_true", help="only see whether the computer and Palace answer")
    ap.add_argument("--results", type=Path, help="folder for the tables and the log, by default next to the configuration")
    ap.add_argument("--keep", action="store_true", help="leave the folder of the run on that computer")
    ap.add_argument("--host", help="address of the computer")
    ap.add_argument("--user")
    ap.add_argument("--port", type=int)
    ap.add_argument("--command", help="full path of the program palace there")
    ap.add_argument("--folder", help="folder for the runs there")
    ap.add_argument("--processes", type=int)
    ap.add_argument("--timeout", type=float, help="seconds")
    args = ap.parse_args()
    where = {k: getattr(args, k) for k in ("host", "user", "port", "command", "folder", "processes", "timeout")}
    if args.check:
        for k, v in palace.settings(**where).items():
            print(f"{k}: {v}")
        print("answer:", *palace.version(**where).splitlines(), sep="\n  ")
        return
    if not args.config:
        ap.error("a configuration or --check is needed")
    config, began = read_config(args.config.read_text(encoding="utf-8")), time.perf_counter()
    got = palace.run(config, (args.config.parent / config["Model"]["Mesh"]).read_bytes(), args.keep, **where)
    results = args.results or args.config.with_suffix("")
    results.mkdir(parents=True, exist_ok=True)
    folder = got.pop("folder")
    for name, text in got.items():
        (results / ("log.txt" if name == "log" else name)).write_text(text, encoding="utf-8", newline="\n")
    print(f"{time.perf_counter() - began:.0f} s, {len(got) - 1} tables in {results}" + (f"; on that computer: {folder}" if args.keep else ""))


if __name__ == "__main__":
    main()
