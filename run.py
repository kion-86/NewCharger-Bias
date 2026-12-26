"""Runs the models of the paper.

  python run.py fetch                      download the raw files that have a direct link (Scotland)   -> work/data_raw/
  python run.py raw                        compare work/data_raw/ with data_manifest.csv
  python run.py scotland | jeju | us       run the models of one network                               -> work/results/

  --work=<folder>   another work folder (default: work/ next to this file)
  --jobs=<n>        how many scripts may run at the same time (default 3)

A script that has finished is not run again; to start over, use another work folder or delete this one.
The scripts are published exactly as they were used. Some of them contain folders of the authors' computer.
run.py replaces these folders in memory when it loads a script, and leaves the file as it is."""
import builtins, csv, hashlib, json, os, re, shutil, subprocess, sys, time, types, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent; SCRIPTS = Path("scripts/analysis")
# scripts of one line do not depend on each other; a line starts when the one before it has finished
STEPS = dict(
    scotland=[["parse_scotland"], ["parse_scotland_official"], ["scotland_ids"], ["scotland_confirm"], ["scotland_forecaster_split", "scotland_type_factors"]],
    jeju=[["jeju_openings"], ["jeju_openings2"], ["jeju_openings3"], ["jeju_test --run"]],
    us=[["evwatts_stage1_load"], ["evwatts_stage1_explore"], ["evwatts_stage1_openings"], ["evwatts_test --run"], ["evwatts_test_cars"], ["evwatts_secondary --part=prepare"], ["evwatts_secondary --part=tree"]])
RAW = dict(scotland=["chargeplace_scotland", "chargeplace_scotland_2024_2026"], jeju=["jeju_daily_sealed"], us=["evwatts_sealed"])      # folders in data_raw/


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ running a script in the work folder
OWN = re.compile(r'r?"(?:I:\\dataset\\SiphonCF\\(evwatts_sealed|cache)|E:\\OneDrive\\Codex_project\\SiphonCF)([^"]*)"')


def own_folders(source, work):
    """replace the authors' folders in the text of a script by those of the work folder"""
    base = {"evwatts_sealed": work / "data_raw/evwatts_sealed", "cache": work / "data_cache", None: work}
    return OWN.sub(lambda m: json.dumps(base[m[1]].as_posix() + m[2].replace("\\", "/")), source)


def load(path, name, space):
    """run the text of a script. Some scripts load another one with compile(), so compile() replaces the folders as well"""
    work, plain = path.parents[2], builtins.compile
    def compile_(source, *a, **k): return plain(own_folders(source, work) if isinstance(source, str) else source, *a, **k)
    builtins.compile = compile_; space.update(__name__=name, __file__=str(path)); exec(compile_(path.read_text(encoding="utf-8-sig"), str(path), "exec"), space)


def inside(path, *args):
    """in a process of its own: run a script as if it had been started directly. Processes that the script starts load it in the same way (last lines of this file)"""
    from multiprocessing import spawn
    main, plain = types.ModuleType("__main__"), spawn.get_preparation_data; sys.modules["__main__"] = main; sys.argv = [path, *args]; sys.path[0] = str(Path(path).parent); os.environ["EV_SCRIPT"] = path
    def data(name): d = plain(name); d.pop("init_main_from_name", None); return {**d, "init_main_from_path": str(HERE / "run.py")}
    spawn.get_preparation_data = data; load(Path(path), "__main__", main.__dict__)


def step(work, line):
    """one script with its options; the output goes to work/logs/. The log gets its final name only when the script has finished without an error"""
    name, *args = line.split(); label = "_".join([name, *(a.lstrip("-") for a in args)]); log, part = work / f"logs/{label}.txt", work / f"logs/{label}.unfinished.txt"
    if log.exists(): print(f"  {label}: done before", flush=True); return True
    t = time.time()
    with open(part, "w", encoding="utf-8") as f: code = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "run.py"), "inside", str(work / SCRIPTS / f"{name}.py"), *args], stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"}).returncode
    if code == 0: part.replace(log); print(f"  {label}: {time.time() - t:.0f} s", flush=True); return True
    print(f"  {label}: FAILED, see {part}\n    " + "\n    ".join(part.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]), flush=True); return False


def prepare(work):
    for d in ("data_raw", "data_cache", "results", "logs", "docs", SCRIPTS): (work / d).mkdir(parents=True, exist_ok=True)
    for p in [*(HERE / SCRIPTS).glob("*.py"), *(HERE / "docs").glob("*.md")]:      # unchanged, the test script looks for its own checksum in the protocol
        q = work / p.relative_to(HERE)
        if not q.exists() or q.read_bytes() != p.read_bytes(): shutil.copyfile(p, q)
    f = "results/scotland_type_factors.json"      # the Scottish factors are an input of the Jeju and US tests
    if not (work / f).exists(): shutil.copyfile(HERE / f, work / f)


def analysis(work, what, jobs):
    here = lambda r: (p := work / "data_raw" / r["path"]).exists() and p.stat().st_size == int(r["bytes"]); lost = [r["path"] for r in manifest() if r["path"].split("/")[0] in RAW[what] and not here(r)]
    if lost: sys.exit(f"{len(lost)} raw files are missing or have another size, for example {lost[0]}\nSee README.md, then run: python run.py raw")
    prepare(work); t = time.time(); print(f"{what}: {sum(map(len, STEPS[what]))} scripts, up to {jobs} at a time; results go to {work / 'results'}")
    for lines in STEPS[what]:
        with ThreadPoolExecutor(jobs) as pool:
            if not all(list(pool.map(lambda s: step(work, s), lines))): sys.exit("stopped: a script failed. Run the same command again after the cause is removed; finished scripts are skipped.")
    print(f"finished after {(time.time() - t) / 60:.1f} minutes")


# ------------------------------------------------------------------------------------------------ checks
def manifest():
    with open(HERE / "data_manifest.csv", encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def raw(work):
    rows, bad = manifest(), 0; D = work / "data_raw"
    for r in rows:
        p = D / r["path"]; state = "missing" if not p.exists() else "" if p.stat().st_size == int(r["bytes"]) and sha256(p) == r["sha256"] else "different from the file used in the paper"
        if state: bad += 1; print(f"{state}: {r['path']}")
    extra = sorted({p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()} - {r["path"] for r in rows}); print(f"{len(rows)} raw files, {bad} missing or different")
    if extra: print("not used in the paper, please remove them (the scripts read every file of a folder):", *extra, sep="\n  ")
    sys.exit(1 if bad or extra else 0)


def fetch(work):
    def one(r):
        p = work / "data_raw" / r["path"]
        if p.exists() and p.stat().st_size == int(r["bytes"]): return "here"
        try: b = urllib.request.urlopen(urllib.request.Request(r["link"], headers={"User-Agent": "Mozilla/5.0 (data-client)"}), timeout=300).read()
        except Exception as e: print("failed:", r["path"], e, flush=True); return "failed"
        if hashlib.sha256(b).hexdigest() != r["sha256"]: print("not kept, the file on the server has changed:", r["path"], flush=True); return "changed"
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); return "downloaded"
    rows = [r for r in manifest() if r["link"]]
    with ThreadPoolExecutor(3) as pool: state = list(pool.map(one, rows))
    print({s: state.count(s) for s in sorted(set(state))}); by_hand = sorted({(r["path"], r["page"]) for r in manifest() if not r["link"]}); print("to be downloaded by hand (see README.md):", *(f"{a}  from  {b}" for a, b in by_hand), sep="\n  ")


def main(argv):
    opt = dict((a[2:].split("=", 1) + [""])[:2] for a in argv if a.startswith("--")); words = [a for a in argv if not a.startswith("--")]; what = words[0] if words else ""; work = Path(opt.get("work", HERE / "work")).resolve()
    if what in STEPS: analysis(work, what, int(opt.get("jobs", 3)))
    elif what in ("raw", "fetch"): globals()[what](work)
    else: print(__doc__); sys.exit(2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["inside"]: inside(*sys.argv[2:])
    else: main(sys.argv[1:])
elif __name__ == "__mp_main__" and "EV_SCRIPT" in os.environ:      # a process started by one of the scripts
    space = {}; load(Path(os.environ["EV_SCRIPT"]), "__mp_main__", space); globals().update(space)
