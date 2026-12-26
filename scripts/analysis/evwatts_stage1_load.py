"""Stage 1 for EV WATTS: identifiers, start times and charger attributes only.

Never parsed: energy_kwh, total_duration, charge_duration, start_soc, end_soc, end_datetime.
flag_id is a bit field (see dictionary.txt). Three bits are kept: 16 duplicate row, 1024 internal use, 16384 no daylight saving time.
The other bits say something about energy or duration (for example 128 = 0 kWh, 256 = below 0.3 kWh); they are dropped here and not even counted.

usage: python -I -X utf8 evwatts_stage1_load.py [raw folder] [output folder]"""
import sys, time
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.csv as pc

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"I:\dataset\SiphonCF\evwatts_sealed")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"I:\dataset\SiphonCF\cache")
KEEP = {"session_id": pa.int64(), "evse_id": pa.int64(), "connector_id": pa.float64(), "start_datetime": pa.string(), "flag_id": pa.float64()}
BITS = {"dup": 16, "internal": 1024, "no_dst": 16384}
OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()


def find(end):
    f = [p for p in RAW.rglob("*") if p.is_file() and p.name.endswith(end)]
    assert len(f) == 1, (end, f)
    return f[0]


f = find("public.session.csv")
with open(f, "rb") as h: head = h.readline().decode("utf-8-sig").strip()
print("columns in the file:", head); assert set(KEEP) <= {c.strip().strip('"') for c in head.split(",")}
s = pc.read_csv(f, convert_options=pc.ConvertOptions(include_columns=list(KEEP), column_types=KEEP, strings_can_be_null=True)).to_pandas()
flag = s.pop("flag_id"); no_flag = int(flag.isna().sum()); flag = flag.fillna(0).astype("int64")
for k, b in BITS.items(): s[k] = (flag & b) > 0
del flag
print(f"rows {len(s)}, read in {time.time()-t0:.0f} s"); print(s.head(3).to_string())
print("missing:", s.isna().sum().to_dict(), "| rows without a flag value", no_flag, "| kept flags:", {k: int(s[k].sum()) for k in BITS})
s["start"] = pd.to_datetime(s.pop("start_datetime"), errors="coerce", format="ISO8601")
print("start times missing or unreadable", int(s.start.isna().sum()), "| range", s.start.min(), "to", s.start.max(), "| session_id unique", bool(s.session_id.is_unique))
s["evse_id"] = s.evse_id.astype("int32"); s["connector_id"] = s.connector_id.fillna(-1).astype("int32")
s.to_parquet(OUT / "evwatts_ids_dates.parquet", index=False)
for n in ("evse", "connector"):
    x = pd.read_csv(find(f"public.{n}.csv"), dtype=str); x.columns = [c.strip() for c in x.columns]
    print(f"\n{n}: {len(x)} rows, {n}_id unique {x[n + '_id'].is_unique}"); print(x.head(3).to_string()); x.to_parquet(OUT / f"evwatts_{n}.parquet", index=False)
    for c in x.columns:
        if not c.endswith("_id"): print("  ", c, x[c].fillna("(missing)").value_counts().head(25).to_dict())
print(f"total {time.time()-t0:.0f} s")
