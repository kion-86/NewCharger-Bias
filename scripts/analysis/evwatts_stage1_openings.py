"""Stage 1 for EV WATTS: choose the new chargers for the test from first and last session dates and attributes only.

Rules: docs/EVWATTS_PROTOCOL_DRAFT.md. Nothing here looks at how the use of new chargers changes with time;
the only thing looked at after a first session is the rest of that same day, and thresholds come from old chargers.
usage: python -I -X utf8 evwatts_stage1_openings.py [cache folder] [--start=2019-10-01] [--skip=14] [--mult=5] [--floor=10]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

arg = [a for a in sys.argv[1:] if not a.startswith("--")]; opt = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
C = Path(arg[0]) if arg else Path(r"I:\dataset\SiphonCF\cache"); START = pd.Timestamp(opt.get("start", "2019-10-01")); SKIP = int(opt.get("skip", 14)); MULT, FLOOR = float(opt.get("mult", 5)), float(opt.get("floor", 10))
PUBLIC = ["Retail", "Hotel", "Leisure Destination", "Multi-use Parking Garage/Lot", "Municipal Building", "Medical or Educational Campus", "Transit Facility"]
HIST, STAY, MINOLD, TYPES = 365, 182, 10, ["L2 public", "DCFC"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

g = pd.read_parquet(C / "evwatts_chargers.parquet"); p = pd.read_parquet(C / "evwatts_presence.parquet"); s = pd.read_parquet(C / "evwatts_ids_dates.parquet", columns=["evse_id", "connector_id", "start", "internal", "dup"]); s = s[~s.internal & ~s.dup]
T0 = s.start.min().normalize(); NT = int(p.d.max()) + 1; date = T0 + pd.to_timedelta(np.arange(NT), "D"); dow = date.dayofweek.to_numpy(); S0 = max(0, (START - T0).days)
g["type"] = np.where(g.charge_level == "DCFC", "DCFC", np.where(g.venue.isin(PUBLIC), "L2 public", "other")); lagq = np.array([(x - x.to_period("Q").start_time).days for x in date]); g["lagq"] = lagq[g.a]
und = g.metro_area.fillna("Undesignated").eq("Undesignated"); g["area"] = np.where(und, "no metro: " + g.region.fillna("?"), g.metro_area)

# ---- single days with many first appearances, after the start of the quarter has been set aside (within type, against the same weekday nearby)
g["bulk"] = False; print("data start", START.date(), "| days of each quarter set aside", SKIP)
for l in TYPES:
    F = np.bincount(g.a[g.type == l], minlength=NT); base = np.zeros(NT)
    for k in range(7): i = np.where(dow == k)[0]; base[i] = pd.Series(F[i]).rolling(9, center=True, min_periods=4).median().to_numpy()
    use = (np.arange(NT) >= S0 + HIST) & (lagq >= SKIP); big = use & (F > np.maximum(FLOOR, MULT * base)); g.loc[(g.type == l) & big[g.a], "bulk"] = True
    print(l, "| largest remaining days:", [(str(date[x].date()), int(F[x])) for x in np.argsort(-np.where(use, F, 0))[:12]], "| bulk days by the rule:", [(str(date[x].date()), int(F[x])) for x in np.where(big)[0]])

# ---- eligibility
g["d0"] = g.a + 1
steps = [("chargers with sessions", g.type != "other"), ("first session 365+ days after the data start", g.a >= S0 + HIST), ("mature window complete before the data end", g.d0 + STAY <= NT), ("still in use 182 days after the first session", g.b >= g.a + STAY), (f"not in the first {SKIP} days of a quarter", g.lagq >= SKIP), ("not on a bulk day", ~g.bulk)]
ok = pd.Series(True, index=g.index); t = {}
for n, m in steps: ok &= m; t[n] = g[ok].type.value_counts()
t = pd.DataFrame(t).T

# ---- comparison group: the first level with at least 10 old chargers of the same type and number of ports.
# old = first session 365+ days before day 0 and still seen 192+ days after it, however little it is used
r = g.region.fillna("?"); v = g.venue.fillna("?"); tp = g.type + "|" + np.where(g.type == "DCFC", "", g.num_ports.fillna("?") + " port|"); key = {"1 metro+venue": np.where(und, "", tp + g.area + "|" + v), "2 metro": np.where(und, "", tp + g.area), "3 region+venue": tp + r + "|" + v, "4 region": tp + r}
idx = pd.Series(np.arange(len(g)), index=g.evse_id); P = np.zeros((len(g), NT), bool); P[idx.reindex(p.evse_id).to_numpy(), p.d] = True
A, B = g.a.to_numpy(), g.b.to_numpy(); mem = {c: pd.Series(np.arange(len(g))).groupby(np.asarray(k)).apply(np.array).to_dict() for c, k in key.items()}
def place(rows):
    out = []
    for j in rows:
        d0 = A[j] + 1
        for c, k in key.items():
            k = np.asarray(k)[j]
            if k == "": continue
            i = mem[c][k]; n = int(((A[i] <= d0 - HIST) & (B[i] >= d0 + STAY + 10)).sum())
            if n >= MINOLD: out.append((g.index[j], c, k, n)); break
    x = g.loc[[o[0] for o in out]].copy(); x["group"], x["key"], x["n_old"] = [o[1] for o in out], [o[2] for o in out], [o[3] for o in out]; return x
x = place(np.where(ok)[0]); t.loc["with a comparison group of 10+ old chargers"] = x.type.value_counts()
ctl = place(np.where((g.type == "L2 public") & (g.a >= S0 + HIST) & (g.d0 + STAY <= NT) & (g.b >= g.a + STAY) & (g.lagq <= 1))[0]); print("\nreverse control, L2 public first seen on days 0-1 of a quarter:", len(ctl), "chargers,", ctl.area.nunique(), "areas,", ctl.a.map(lambda i: str(date[i].to_period("Q"))).value_counts().sort_index().to_dict())
print("\n", t[TYPES].fillna(0).astype(int).to_string()); print("\nlevel of the comparison group"); print(pd.crosstab(x.group, x.type).to_string()); print(x.groupby("type").n_old.describe(percentiles=[.1, .5, .9]).round(0).astype(int).to_string())

# ---- chargers that appear together: same area, venue, pricing, ports, within 28 days of the previous one -> counted as one opening (cautious: there is no station id)
k = ["type", "area", "venue", "pricing", "num_ports"]; x = x.sort_values(k + ["a"]); x["event"] = (~((x[k].fillna("?") == x[k].fillna("?").shift()).all(axis=1) & (x.a.diff() <= 28))).cumsum(); x["month"] = [str(date[i].to_period("M")) for i in x.a]; x["quarter"] = [str(date[i].to_period("Q")) for i in x.a]
print("\n", x.groupby("type").agg(chargers=("a", "size"), openings_cautious=("event", "nunique"), areas=("area", "nunique"), months=("month", "nunique"), first=("a", lambda i: str(date[i.min()].date())), last=("a", lambda i: str(date[i.max()].date()))).to_string())
print("\nby quarter"); print(pd.crosstab(x.quarter, x.type).T.to_string()); print("\nby venue"); print(pd.crosstab(x.venue.fillna("?"), x.type).to_string()); print("\nby area"); print(pd.crosstab(x.area, x.type).sort_values(TYPES[0], ascending=False).to_string())
print("largest share of one area", x.groupby("type").area.agg(lambda i: i.value_counts(normalize=True).iloc[0]).round(2).to_dict(), "| of one month", x.groupby("type").month.agg(lambda i: i.value_counts(normalize=True).iloc[0]).round(2).to_dict())

# ---- does the first day look like an installation? reference: first use day after the start of a quarter, chargers with 365+ days of history (what onboarding of a running charger would look like)
qs = [i for i in np.where(lagq == 0)[0] if i >= S0 + HIST and i + 90 < NT]
s["i"] = idx.reindex(s.evse_id).to_numpy(); s["d"] = (s.start.dt.normalize() - T0).dt.days.to_numpy(); s["h"] = s.start.dt.hour.to_numpy(); s = s[g.type.to_numpy()[s.i] != "other"].sort_values(["i", "start"]); day1 = s.groupby(["i", "d"]).agg(nc=("connector_id", "nunique"), h=("h", "first"), n=("h", "size"))
def look(i, d): return day1.reindex(pd.MultiIndex.from_arrays([i, d])).assign(ports=g.num_ports.astype(float).to_numpy()[i], we=dow[d] >= 5)
def show(z): two = z[z.ports == 2]; return dict(n=len(z), weekend=round(float(z.we.mean()), 3), office_hours=round(float(((z.h >= 8) & (z.h < 16)).mean()), 3), both_ports_first_day=round(float((two.nc >= 2).mean()), 3) if len(two) else None, two_port=len(two), several_sessions=round(float((z.n >= 2).mean()), 3))
rows, wait = {}, {}
for l in TYPES:
    z = x[x.type == l]; rows[l, "new chargers in the sample"] = show(look(idx[z.evse_id].to_numpy(), z.a.to_numpy())); c = g[(g.type == l) & (g.lagq <= 1) & (g.a >= S0 + HIST)]; rows[l, "first seen on days 0-1 of a quarter"] = show(look(idx[c.evse_id].to_numpy(), c.a.to_numpy()))
    I, D = [], []
    for q in qs:
        i = np.where((g.type == l) & (A <= q - HIST) & (B >= q + 90))[0]; f = P[i, q:q + 90]; has = f.any(1); I.append(i[has]); D.append(q + f[has].argmax(1)); wait.setdefault(l, []).append(np.where(has, f.argmax(1), 90))
    rows[l, "running chargers, first use day of a quarter"] = show(look(np.concatenate(I), np.concatenate(D)))
print("\nfirst day: installation or a charger already running?"); print(pd.DataFrame(rows).T.to_string())

# ---- how many running chargers slip through because their first session comes late in the quarter
for l in TYPES:
    w = np.concatenate(wait[l]); late = float((w >= SKIP).mean()); z = g[(g.type == l) & (g.a >= S0 + HIST) & (g.d0 + STAY <= NT)]; nq = z.a.map(lambda i: date[i].to_period("Q")).nunique(); early = int((z.lagq < SKIP).sum()); rate = (z.lagq >= 28).sum() / max(1, sum((lagq >= 28) & (np.arange(NT) >= S0 + HIST) & (np.arange(NT) + 1 + STAY <= NT))); expect = rate * SKIP * nq; on = max(0, early - expect) / max(1e-9, 1 - late); n = int((z.lagq >= SKIP).sum())
    print(f"{l}: running chargers wait {SKIP}+ days for their first session in a quarter {late:.3f} (28+ days {(w >= 28).mean():.3f}); joined at quarter starts about {on:.0f}; of these about {on * late:.0f} appear later, that is {on * late / n:.1%} of the {n} first seen after day {SKIP}")

# ---- threshold for a "normal week": half the median number of days with a session per week, chargers with 365+ days of history
for l in TYPES:
    w = [np.median(P[i, A[i] + HIST:A[i] + HIST + (B[i] - A[i] - HIST + 1) // 7 * 7].reshape(-1, 7).sum(1)) for i in np.where((g.type == l) & (g.b - g.a >= HIST + 56))[0]]; m = float(np.median(w)); print(l, "old chargers", len(w), "| median days with a session per week", m, "-> normal week =", int(max(2, np.ceil(m / 2))), "days or more")
# every charger with its type, area and the keys of the four comparison levels, for the test script
for n, (c, k) in enumerate(key.items(), 1): g[f"key{n}"] = np.asarray(k)
g[["evse_id", "type", "area", "a", "b", "num_ports", "venue", "pricing", "land_use", "region", "lagq", "bulk", "key1", "key2", "key3", "key4"]].to_parquet(C / "evwatts_groups.parquet")
x.to_parquet(C / "evwatts_new_chargers.parquet"); ctl.to_parquet(C / "evwatts_control_chargers.parquet"); print("saved", len(x), "new and", len(ctl), "control chargers")
