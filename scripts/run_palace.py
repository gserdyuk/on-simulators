"""Run a Palace task on another computer and bring the tables back.

    python scripts/run_palace.py --check
    python scripts/run_palace.py my_filter.json --results results/my_filter
    python scripts/run_palace.py my_filter.json --host 192.168.0.7 --processes 4 --expected 900

Without waiting: --submit puts the run into the queue and prints its name, --status shows the queue, and later

    python scripts/run_palace.py --get 20261227-153000-123456-4242 --results results/my_filter
    python scripts/run_palace.py --cancel 20261227-153000-123456-4242

--shutdown switches that computer off when no run is left, --stay-on calls it off.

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
    ap.add_argument("--submit", action="store_true", help="put the run into the queue and do not wait")
    ap.add_argument("--status", action="store_true", help="show the queue")
    ap.add_argument("--get", metavar="NAME", help="wait for the run and bring its tables")
    ap.add_argument("--cancel", metavar="NAME", help="stop the run or take it out of the queue")
    ap.add_argument("--remove", metavar="NAME", help="delete a run that has ended")
    ap.add_argument("--shutdown", action="store_true", help="switch that computer off when no run is left")
    ap.add_argument("--stay-on", action="store_true", help="call --shutdown off")
    ap.add_argument("--results", type=Path, help="folder for the tables and the log, by default next to the configuration")
    ap.add_argument("--keep", action="store_true", help="leave the folder of the run on that computer")
    ap.add_argument("--host", help="address of the computer")
    ap.add_argument("--user")
    ap.add_argument("--port", type=int)
    ap.add_argument("--command", help="full path of the program palace there")
    ap.add_argument("--folder", help="folder for the runs there")
    ap.add_argument("--processes", type=int)
    ap.add_argument("--timeout", type=float, help="seconds")
    ap.add_argument("--expected", type=float, help="your estimate in seconds; the run is stopped after twice this time")
    args = ap.parse_args()
    where = {k: getattr(args, k) for k in ("host", "user", "port", "command", "folder", "processes", "timeout")}
    if args.check:
        for k, v in palace.settings(**where).items():
            print(f"{k}: {v}")
        print("answer:", *palace.version(**where).splitlines(), sep="\n  ")
        return
    if args.status:
        for r in palace.status(**where):
            again = f", start {r['starts']}" if r["starts"] > 1 else ""
            print(f"{r['name']}  {r['state']:9}  {r['seconds']} of {r['limit']} s{again}  {r['label']}")
        return
    if args.cancel:
        print("cancelled" if palace.cancel(args.cancel, **where) else "it had ended before")
        return
    if args.shutdown:
        palace.shutdown(**where)
        print("it switches off a minute after the last run")
        return
    if args.stay_on:
        print("it stays on" if palace.stay_on(**where) else "there was no shutdown to call off")
        return
    if args.remove:
        palace.remove(args.remove, **where)
        return
    name, began = args.get, time.perf_counter()
    if not name:
        if not args.config:
            ap.error("a configuration, --get, --status, --cancel, --remove, --shutdown, --stay-on or --check is needed")
        config = read_config(args.config.read_text(encoding="utf-8"))
        name = palace.submit(config, (args.config.parent / config["Model"]["Mesh"]).read_bytes(), args.config.stem, args.expected, **where)
        print(name, flush=True)
        if args.submit:
            return
    results = args.results or (args.config.with_suffix("") if args.config else Path(name))
    try:
        got = palace.result(name, keep=True, **where)
    except KeyboardInterrupt:
        print(f"It goes on there. Later: --get {name}, or --cancel {name}")
        return
    results.mkdir(parents=True, exist_ok=True)
    folder = got.pop("folder")
    for table, text in got.items():
        (results / ("log.txt" if table == "log" else table)).write_text(text, encoding="utf-8", newline="\n")
    if not args.keep:  # only now, when the tables are safe
        palace.remove(name, **where)
    print(f"{time.perf_counter() - began:.0f} s, {len(got) - 1} tables in {results}" + (f"; on that computer: {folder}" if args.keep else ""))


if __name__ == "__main__":
    main()
