"""Stage 1 for EV WATTS: when do chargers first appear, and does it look like installation or like data onboarding?

Uses identifiers, start times and charger attributes only (cache written by evwatts_stage1_load.py). No energy, no duration.
It never prints how the use of newly appeared chargers changes with time: that would show the ramp before the protocol is frozen.

usage: python -I -X utf8 evwatts_stage1_explore.py [cache folder]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

C = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"I:\dataset\SiphonCF\cache")
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
s = pd.read_parquet(C / "evwatts_ids_dates.parquet"); e = pd.read_parquet(C / "evwatts_evse.parquet"); e["evse_id"] = e.evse_id.astype("int64")
print("sessions", len(s), "| dropped: duplicate", int(s.dup.sum()), "internal", int((s.internal & ~s.dup).sum()), "no start time", int(s.start.isna().sum()))
k = s[~s.dup].duplicated(["evse_id", "connector_id", "start"]); print("same charger, connector and start time but not flagged as duplicate:", int(k.sum()))
s = s[~s.dup & ~s.internal & s.start.notna()]
T0 = s.start.min().normalize(); s["d"] = (s.start.dt.normalize() - T0).dt.days.astype("int32"); NT = int(s.d.max()) + 1
date = T0 + pd.to_timedelta(np.arange(NT), "D"); day = lambda x: date[int(x)].strftime("%Y-%m-%d"); month = date.to_period("M"); dow = date.dayofweek.to_numpy()
print("range", day(0), "to", day(NT - 1), "=", NT, "days | chargers with sessions", s.evse_id.nunique(), "| in the table", len(e), "| without a table row", int((~pd.Index(s.evse_id.unique()).isin(e.evse_id)).sum()))

p = s[["evse_id", "d"]].drop_duplicates(); q = s.groupby("evse_id"); g = p.groupby("evse_id").d.agg(a="min", b="max", days="size")
i = q.start.idxmin(); f = s.loc[i, ["evse_id", "start"]].set_index("evse_id").start; g["hour"] = f.dt.hour; g["n"] = q.size(); g["s_first"] = s.loc[i].set_index("evse_id").session_id; g["s0"], g["s1"] = q.session_id.min(), q.session_id.max()
g = g.join(e.set_index("evse_id")).reset_index(); A = g.a.to_numpy()

print("\n== A. calendar: chargers active, first seen, last seen, sessions")
act = p.assign(m=month[p.d]).drop_duplicates(["evse_id", "m"]).groupby("m").size(); cnt = lambda c: pd.Series(month[g[c]]).value_counts()
print(pd.DataFrame(dict(active=act, first=cnt("a"), first_L2=pd.Series(month[g.a[g.charge_level == "L2"]]).value_counts(), first_DCFC=pd.Series(month[g.a[g.charge_level == "DCFC"]]).value_counts(), last=cnt("b"), sessions=pd.Series(month[s.d]).value_counts())).fillna(0).astype(int).sort_index().to_string())
nd = np.bincount(s.d, minlength=NT); r = pd.Series(nd / pd.Series(nd).rolling(57, center=True, min_periods=20).median().to_numpy())
print("days with sessions below half of the local median:", [(day(x), round(v, 2)) for x, v in r[r < .5].items()])

print("\n== B. first appearances by day")
F = np.bincount(A, minlength=NT); base = pd.Series(F).rolling(57, center=True, min_periods=20).median().to_numpy(); o = np.argsort(-F)[:40]
print("largest days (date, weekday, chargers, local median, share L2, chargers' metro areas):"); names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
for x in sorted(o): z = g[g.a == x]; print("  ", day(x), names[dow[x]], F[x], base[x], round((z.charge_level == "L2").mean(), 2), z.metro_area.nunique(), z.venue.fillna("?").value_counts().head(2).to_dict())
print("share of all first appearances that fall on the 10 / 25 / 50 busiest days: %.2f %.2f %.2f" % tuple(np.sort(F)[::-1][:x].sum() / F.sum() for x in (10, 25, 50)))
late = np.arange(NT) >= 60; qs = np.array([(x - x.to_period("Q").start_time).days for x in date]); ms = date.day.to_numpy()
print("first appearances per day after day 60: first 3 days of a quarter %.1f, days 4-14 %.1f, rest %.1f | first of the month %.1f, other days %.1f" % (F[late & (qs < 3)].mean(), F[late & (qs >= 3) & (qs < 14)].mean(), F[late & (qs >= 14)].mean(), F[late & (ms == 1)].mean(), F[late & (ms > 1)].mean()))

print("\n== C. does a first appearance look like an installation? first sessions vs ordinary sessions of chargers with 365+ days of history, by year")
h = s.start.dt.hour.to_numpy(); sa = g.set_index("evse_id").a.reindex(s.evse_id).to_numpy(); old = (s.d.to_numpy() - sa) >= 365; sd = s.d.to_numpy(); lv = g.set_index("evse_id").charge_level.reindex(s.evse_id).to_numpy(); yr = date.year.to_numpy()
rows = []
for y in sorted(set(yr)):
    for l in ("L2", "DCFC"):
        u = (yr[A] == y) & (g.charge_level == l).to_numpy() & (A >= 60); w = old & (yr[sd] == y) & (lv == l); hh = g.hour.to_numpy()[u]
        rows.append(dict(year=y, level=l, new=int(u.sum()), weekend_new=(dow[A[u]] >= 5).mean() if u.any() else np.nan, weekend_ordinary=(dow[sd[w]] >= 5).mean() if w.any() else np.nan, office_hours_new=((hh >= 8) & (hh < 16)).mean() if u.any() else np.nan, office_hours_ordinary=((h[w] >= 8) & (h[w] < 16)).mean() if w.any() else np.nan))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== D. identifier order (twentieths)")
z = g.sort_values("evse_id"); b = np.arange(len(z)) * 20 // len(z); qd = lambda x: (lambda v: day(v.quantile(x)))
print(z.groupby(b).agg(id_lo=("evse_id", "min"), id_hi=("evse_id", "max"), first_q10=("a", qd(.1)), first_med=("a", qd(.5)), first_q90=("a", qd(.9)), first60=("a", lambda v: round((v < 60).mean(), 2)), last_med=("b", qd(.5)), L2=("charge_level", lambda v: round((v == "L2").mean(), 2)), session_id_med=("s0", "median"), venue=("venue", lambda v: v.fillna("?").mode()[0][:22]), region=("region", lambda v: v.fillna("?").mode()[0])).to_string())
z = s.sort_values("session_id"); b = np.arange(len(z)) * 20 // len(z)
print("\nsession_id order"); print(z.groupby(b).agg(id_lo=("session_id", "min"), id_hi=("session_id", "max"), d10=("d", qd(.1)), med=("d", qd(.5)), d90=("d", qd(.9)), chargers=("evse_id", "nunique")).to_string())
c = pd.Series(np.diff(z.evse_id.to_numpy()) == 0).mean(); t = pd.Series(np.diff(z.start.to_numpy()).astype("timedelta64[s]").astype("int64") >= 0).mean(); print("consecutive session_ids: same charger %.2f, start time not decreasing %.2f" % (c, t))

print("\n== E. attributes: chargers there in the first 60 days, first seen on days 60-364, later"); b = pd.cut(g.a, [-1, 59, 364, NT], labels=["first 60 days", "60-364", "365+"])
for x in ("charge_level", "num_ports", "venue", "pricing", "region", "land_use"): print(pd.crosstab(g[x].fillna("(missing)"), b, normalize="columns").round(3).to_string(), "\n")
print("chargers", b.value_counts().to_dict(), "| metro areas", g.metro_area.nunique(), "| largest", g.metro_area.fillna("(missing)").value_counts().head(12).to_dict())
g.to_parquet(C / "evwatts_chargers.parquet", index=False); p.to_parquet(C / "evwatts_presence.parquet", index=False)
