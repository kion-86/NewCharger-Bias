"""EV WATTS, second version of the confirmation test: without chargers for buses and trucks.
Rules: change log of docs/EVWATTS_PROTOCOL.md, written after the quality check of OLD chargers and before any energy of new chargers was read.

A charger counts as heavy-duty if more than 5% of its sessions are above 140 kWh. Such chargers are taken out on both sides, as new chargers and as members
of comparison groups. Everything else is the frozen script evwatts_test.py, which is loaded unchanged. A hypothesis is confirmed only if both versions confirm it.
Also reported, not used for the verdict: all chargers with all energy kept (no 140 kWh limit).

usage: python -I -X utf8 evwatts_test_cars.py [--raw= --out=]      runs once, writes results/evwatts_test_cars.json"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

SHARE = .05; HERE = Path(__file__).resolve(); f = HERE.with_name("evwatts_test.py"); T = {"__name__": "evwatts_test", "__file__": str(f)}; exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), T)
g, TYPES, TYPE, OUT = T["g"], T["TYPES"], T["TYPE"], T["OUT"]; n = len(g); real = T["RAW"].resolve() == T["REAL"].resolve()
if real: assert hashlib.sha256(HERE.read_bytes()).hexdigest() in (T["R"] / "docs/EVWATTS_PROTOCOL.md").read_text(encoding="utf-8-sig").lower(), "this version of the script is not in the protocol"
out = OUT / "evwatts_test_cars.json"; assert not out.exists(), "the test has been run already"

s = T["read_energy"](); i = s.i.to_numpy(); big = s.energy_kwh.to_numpy() > T["MAXKWH"]; share = np.bincount(i, big, n) / np.maximum(1, np.bincount(i, minlength=n)); heavy = share > SHARE; E = T["clean"](s)
new, ctl, old = T["new"], T["ctl"], ~T["isnew"] & (T["Z"] - T["A"] >= T["HIST"]); who = {"new": np.isin(np.arange(n), new), "control": np.isin(np.arange(n), ctl), "old": old}
count = {t: {w: dict(chargers=int((m & (TYPE == t)).sum()), heavy=int((m & heavy & (TYPE == t)).sum())) for w, m in who.items()} for t in TYPES}

# all chargers, all energy kept
T["MAXKWH"] = np.inf; za, ma, va = T["full"](T["P"], T["clean"](s)); T["MAXKWH"] = 140.
# without heavy-duty chargers
keep = ~heavy; T["new"], T["ctl"] = new[keep[new]], ctl[keep[ctl]]; T["MEM"] = [defaultdict(lambda: np.zeros(0, int), {k: o[keep[o]] for k, o in m.items()}) for m in T["MEM"]]
z, m, v = T["full"](T["P"], E)

out.write_text(json.dumps(dict(heavy_duty=count, without_heavy_duty=json.loads(T["pack"](m, v)), all_energy_kept=json.loads(T["pack"](ma, va))), indent=1), encoding="utf-8"); D = OUT if not real else T["C"]
for k in z: z[k].to_parquet(D / f"evwatts_rows_cars_{k}.parquet")
pd.DataFrame(dict(evse_id=g.evse_id, type=TYPE, sessions=np.bincount(i, minlength=n), share_above_limit=share, heavy=heavy)).to_parquet(D / "evwatts_heavy_duty.parquet")
print("chargers and heavy-duty chargers among them", count); print("\n######## without heavy-duty chargers"); T["show"](m, v); print("\n######## all chargers, all energy kept (not used for the verdict)"); T["show"](ma, va)
