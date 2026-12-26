"""EV WATTS confirmation test. Rules: docs/EVWATTS_PROTOCOL.md.

--dry=effect | --dry=none   made-up energy, no energy column is read; days of use of new chargers are made up too. --seeds=N repeats it
  --load=sessions           made-up energy follows the real number of sessions of OLD chargers (new chargers copy a random old one), not a made-up level
--qc                        reads energy, reports on OLD chargers only
--run                       the test, once. Writes results/evwatts_test.json
The real energy can only be read once docs/EVWATTS_PROTOCOL.md exists and holds the SHA256 of this script.
--raw= and --out=           other folders, for a rehearsal on made-up files"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; C = Path(r"I:\dataset\SiphonCF\cache")
opt = dict((a[2:].split("=") + [""])[:2] for a in sys.argv[1:] if a.startswith("--")); REAL = Path(r"I:\dataset\SiphonCF\evwatts_sealed"); RAW = Path(opt.get("raw", REAL)); OUT = Path(opt.get("out", R / "results"))
HIST, STAY, NEAR, MINOLD, NMASK, B, NORMAL = 365, 182, 10, 10, 20, 5000, 2
W = dict(base=(-91, 0), w1=(0, 7), early=(7, 35), mature=(91, 182)); TYPES = ["L2 public", "DCFC"]
F = json.loads((R / "results/scotland_type_factors.json").read_text(encoding="utf-8-sig")); FAC = {t: {w: F[f"council mean|{v}|{c}|real"]["est"] for w, v in (("mature", "mature"), ("early", "first28"))} for t, c in (("L2 public", "AC"), ("DCFC", "fast"))}
MAXKWH = 140.          # a single session above this is a recording error (Borlaug et al. 2022 use the same limit)

# ---------- chargers and days of use (stage-1 tables)
g = pd.read_parquet(C / "evwatts_groups.parquet"); g = g[g.type.isin(TYPES)].reset_index(drop=True); X, K = (pd.read_parquet(C / f"evwatts_{n}_chargers.parquet") for n in ("new", "control")); p = pd.read_parquet(C / "evwatts_presence.parquet")
pos = pd.Series(np.arange(len(g)), index=g.evse_id); NT = int(p.d.max()) + 1; A, Z, PORT = g.a.to_numpy(), g.b.to_numpy(), g.num_ports.astype(float).to_numpy(); T0 = pd.Timestamp("2019-06-25"); month = (T0 + pd.to_timedelta(A, "D")).to_period("M").astype(str).to_numpy(); AREA, TYPE = g.area.to_numpy(), g.type.to_numpy()
P = np.zeros((len(g), NT), bool); q = p[p.evse_id.isin(g.evse_id)]; P[pos.reindex(q.evse_id).to_numpy(), q.d] = True; assert (P.argmax(1) == A).all()
KEY = g[["key1", "key2", "key3", "key4"]].to_numpy(); MEM = [pd.Series(np.arange(len(g))).groupby(KEY[:, k]).apply(np.array).to_dict() for k in range(4)]
new, ctl = pos.reindex(X.evse_id).to_numpy(), pos.reindex(K.evse_id).to_numpy(); isnew = np.zeros(len(g), bool); isnew[new] = isnew[ctl] = True


def setup(P):
    """for each day: the next day with a session, and the next day that starts a normal week"""
    CP = np.zeros((len(g), NT + 1), "int16"); np.cumsum(P, axis=1, out=CP[:, 1:]); use, week = (np.full((len(g), NT + 1), 9999, "int16") for _ in range(2)); u = np.zeros_like(P); u[:, :NT - 6] = P[:, :NT - 6] & (CP[:, 7:] - CP[:, :-7] >= NORMAL)
    for t in range(NT - 1, -1, -1): use[:, t] = np.where(P[:, t], t, use[:, t + 1]); week[:, t] = np.where(u[:, t], t, week[:, t + 1])
    return use, week


def members(i, k, day):
    """old chargers in comparison group k of charger i: 365+ days of history and still seen 192+ days later, however little they are used"""
    o = MEM[k][KEY[i, k]]; return o[(A[o] <= day + 1 - HIST) & (Z[o] >= day + 1 + STAY + NEAR)]


def old_set(i, day):
    for k in range(4):
        if KEY[i, k] != "" and len(o := members(i, k, day)) >= MINOLD: return o, k
    return None, -1


def rows(who, use, week, CE, rng, normal=False):
    """mean kWh per day and port in each window, for each new charger and for 20 masked old chargers, with the same for their comparison groups.
    A masked charger is observed from a random day within 10 days of the new charger's first session; its first session from then on is taken as its first ever."""
    M, D, I, Q, S, NO, LV = [], [], [], [], [], [], []
    def add(i, c, day, o, k):
        d = day + 1; q = o[o != c]; M.append(c); D.append(d); I.append(i); NO.append(len(o)); LV.append(k); S.append([(CE[q, d + b] - CE[q, d + a]).mean() / (b - a) for a, b in W.values()])
    for i in who:
        day = int(week[i, A[i]]) if normal else int(A[i])
        if day + 1 + STAY > NT or Z[i] < day + STAY: continue
        o, k = old_set(i, day)
        if o is None: continue
        add(i, i, day, o, k); n = 0
        for _ in range(400):
            if n == NMASK: break
            c = int(o[rng.integers(len(o))]); h = int(use[c, min(NT, max(0, A[i] + int(rng.integers(-NEAR, NEAR + 1))))])
            if normal and h <= NT: h = int(week[c, h])
            if h + 1 + STAY > NT or Z[c] < h + STAY: continue
            q = members(i, k, h)
            if len(q) >= MINOLD // 2: add(i, c, h, q, k); n += 1
    if not M: return pd.DataFrame()
    M, D, I, S = np.array(M), np.array(D), np.array(I), np.array(S); z = pd.DataFrame(dict(i=I, m=M, d0=D, real=I == M, level=LV, nold=NO))
    for j, (w, (a, b)) in enumerate(W.items()): z["y_" + w] = (CE[M, D + b] - CE[M, D + a]) / (b - a); z["p_" + w] = S[:, j]
    z["type"], z["area"], z["month"] = TYPE[z.i], AREA[z.i], month[z.i]; return z


def boot(z, cl, seed=3):
    """sums per cluster, resampled together for new and masked chargers; returns a function giving [estimate, draws] of a sum"""
    lab, ix = np.unique(z[cl], return_inverse=True); n = len(lab); w = np.vstack([np.ones(n), np.random.default_rng(seed).multinomial(n, np.ones(n) / n, B)]).astype(float); real = z.real.to_numpy()
    return lambda v, r: w @ np.bincount(ix[real == r], np.asarray(v, float)[real == r], n), n


ci = lambda v: dict(est=float(v[0]), lo=float(np.nanpercentile(v[1:], 2.5)), hi=float(np.nanpercentile(v[1:], 97.5)))
def pval(v, th, side):      # two-sided p for "beyond the threshold"
    v = v[1:]; bad = np.mean(v <= th) if side > 0 else np.mean(v >= th); return float(min(1, 2 * max(bad, 1 / B)))


def measure(z, t):
    """all quantities for one charger type, with both ways of resampling"""
    z = z[z.type == t]; o = {}
    for cl in ("area", "month"):
        S, n = boot(z, cl); fc = z.p_base; v = {}
        for r, s in ((True, "new"), (False, "masked")):
            ramp = lambda w: S(z["y_" + w], r) / S(z["p_" + w], r)
            v["ramp|" + s] = ramp("w1") / ramp("mature")
            for w in ("mature", "early"):
                y, Y = z["y_" + w], S(z["y_" + w], r); N = S(np.ones(len(z)), r); k = FAC[t][w]
                v[f"level_{w}|{s}"] = Y / N; v[f"forecast_{w}|{s}"] = S(fc, r) / N; v[f"to_peers_{w}|{s}"] = ramp(w); v[f"over_{w}|{s}"] = S(fc - y, r) / Y; v[f"over_kwh_{w}|{s}"] = S(fc - y, r) / N
                v[f"mae_{w}|{s}"] = S((fc - y).abs(), r) / N; v[f"wape_{w}|{s}"] = S((fc - y).abs(), r) / Y; v[f"wape_scot_{w}|{s}"] = S((k * fc - y).abs(), r) / Y; v[f"over_scot_{w}|{s}"] = S(k * fc - y, r) / Y
                v[f"scot_halves_bias_{w}|{s}"] = np.abs(S(k * z["p_" + w] - y, r) / Y) - .5 * np.abs(S(z["p_" + w] - y, r) / Y); v[f"scot_wape_change_{w}|{s}"] = S((k * fc - y).abs() - (fc - y).abs(), r) / Y; v[f"scot_vs_zero_{w}|{s}"] = S((k * fc - y).abs() - y, r) / Y
        v["to_masked_mature|ratio"] = v["to_peers_mature|new"] / v["to_peers_mature|masked"]
        for q in ("ramp", "over_mature", "over_early", "over_kwh_mature", "over_kwh_early", "to_peers_mature"): v[q + "|diff"] = v[q + "|new"] - v[q + "|masked"]
        o[cl] = v; o[cl + "_n"] = n
    o["n"] = int(z.real.sum()); o["n_masked"] = int((~z.real).sum()); return o


H = dict(H1=[("over_mature|diff", .10, 1)], H2=[("to_peers_mature|new", .90, -1)], H3=[("ramp|diff", -.10, -1)], H4=[("scot_halves_bias_mature|new", 0, -1)]); NULL = dict(H1=0, H2=1, H3=0, H4=0)
TESTS = [(t, h) for t in TYPES for h in H if (t, h) != ("DCFC", "H4")]      # H4 for fast chargers is only estimated: dry runs with a gap as in Scotland confirmed it in 2 of 24 cases
def verdicts(ma, mb, mc=None):
    """ma, mb: measures under the two definitions of day 0. H3 needs both; the others use the first. mc: reverse control (chargers that joined at quarter starts).
    If the control starts as slowly as the new chargers (ramp less than 0.05 higher), the slow start is not specific to openings and H3 cannot be confirmed for L2"""
    ps, res = {}, {}
    for t, h in TESTS:
        use = [(ma[t], *x) for x in H[h]] + ([(mb[t], *x) for x in H[h]] if h == "H3" else []); ps[t, h] = max(pval(o[c][q], th, sd) for o, q, th, sd in use for c in ("area", "month"))
        c = [(ci(o[cl][q]), th, sd) for o, q, th, sd in use for cl in ("area", "month")]; passed = all((x["lo"] > th) if sd > 0 else (x["hi"] < th) for x, th, sd in c); failed = any((x["hi"] < th) if sd > 0 else (x["lo"] > th) for x, th, sd in c); sign = all(sd * (x["est"] - NULL[h]) > 0 for x, th, sd in c)
        res[t, h] = "confirmed" if passed else "refuted" if failed and not sign else "right direction, below the threshold" if failed else "right direction, uncertain" if sign else "wrong direction"
    order = sorted(ps, key=ps.get); run = 0.; adj = {}
    for r, k in enumerate(order): run = max(run, min(1, ps[k] * (len(order) - r))); adj[k] = run
    out = {}
    for t in TYPES:
        m = ci(ma[t]["area"]["to_peers_mature|masked"])["est"]; valid = m >= .90      # above 1 only makes new chargers look higher: masked ones start on a day in use, some of their group are idle then
        out[t] = {h: dict(verdict=(res[t, h] if res[t, h] != "confirmed" or adj[t, h] < .05 else "right direction, uncertain") if valid else "test not valid", p=ps[t, h], p_holm=adj[t, h]) for h in H if (t, h) in TESTS}; out[t]["masked_to_peers"] = m
    if mc and "L2 public" in mc:
        t = "L2 public"; gap = float(mc[t]["area"]["ramp|new"][0] - ma[t]["area"]["ramp|new"][0]); out[t]["control_minus_new_ramp"] = gap
        if gap < .05 and out[t]["H3"]["verdict"] == "confirmed": out[t]["H3"]["verdict"] = "not specific to openings"
    return out


def old_counts():
    """sessions per day of old chargers (rows of new and control chargers are zero and not saved)"""
    f = C / "evwatts_old_session_counts.npy"
    if not f.exists():
        s = pd.read_parquet(C / "evwatts_ids_dates.parquet", columns=["evse_id", "start", "internal", "dup"]); s = s[~s.internal & ~s.dup & s.evse_id.isin(g.evse_id[~isnew])]
        np.save(f, np.bincount(pos.reindex(s.evse_id).to_numpy() * NT + (s.start.dt.normalize() - T0).dt.days.to_numpy(), minlength=len(g) * NT).reshape(len(g), NT).astype("int16"))
    N = np.load(f); assert N.shape == P.shape and not N[isnew].any() and ((N > 0) == P)[~isnew].all(); return N


def made_up(kind, seed):
    """No effect ("none"): every new charger is replaced by a random old charger of its comparison group that is only watched from a random "installation" day on;
    its first session after that day counts as its first ever, and the sample rules are applied again. So new and old chargers are alike by construction.
    "effect" multiplies its energy by 0.45 (L2) or 0.75 (fast), and by 0.6 in the first week, rising linearly to 1 on day 84. Real use of new chargers is not touched."""
    global A, Z, new, ctl, month
    r = np.random.default_rng(seed); A0, Z0 = A.copy(), Z.copy(); old = ~isnew; U = P.copy(); base = r.lognormal(0, .8, len(g)) * np.where(TYPE == "DCFC", 40, 9) * PORT; use = setup(P)[0]; lag = (T0 + pd.to_timedelta(np.arange(NT), "D")); lag = np.asarray((lag - lag.to_period("Q").start_time).days); keep, join, wasctl = [], [], np.isin(np.arange(len(g)), ctl); N = old_counts() if opt.get("load") == "sessions" else None
    for i in np.flatnonzero(isnew):
        U[i] = False; A[i], Z[i] = NT, 0
        for _ in range(60):      # drawn again until the sample rules hold, so that the made-up sample is as large as the real one
            u = int(r.integers(311, NT - 183)); k = next((k for k in range(4) if KEY[i, k] != "" and ((o := MEM[k][KEY[i, k]]).size and ((A0[o] <= u - 180) & (Z0[o] > u) & old[o]).sum() >= 5)), None)      # from 2020-05-01
            if k is None: continue
            o = MEM[k][KEY[i, k]]; c = int(r.choice(o[(A0[o] <= u - 180) & (Z0[o] > u) & old[o]])); h = int(use[c, u])
            if h >= 98 + HIST and h + 1 + STAY <= NT and Z0[c] >= h + STAY and (lag[h] >= 14 or wasctl[i]): break
        else: continue
        A[i], Z[i] = h, Z0[c]; U[i, h:] = P[c, h:]; base[i] = base[c]; (join if wasctl[i] else keep).append(i)
        if N is not None: N[i, h:] = N[c, h:]
    new, ctl = np.array(keep), np.array(join); month = np.asarray((T0 + pd.to_timedelta(np.minimum(A, NT - 1), "D")).to_period("M").astype(str)); E = (r.gamma(2., .5, (len(g), NT)) * (base[:, None] * U if N is None else N * np.where(TYPE == "DCFC", 25, 10)[:, None])).astype("float32")
    if kind == "effect":
        for i in new: E[i] *= (.45 if TYPE[i] == "L2 public" else .75) * np.interp(np.arange(NT) - A[i] - 1, [6, 84], [.6, 1.])
    return U, E

def read_energy(only=None):
    import pyarrow as pa, pyarrow.csv as pc
    if RAW.resolve() == REAL.resolve(): f = R / "docs/EVWATTS_PROTOCOL.md"; me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); assert f.exists() and me in f.read_text(encoding="utf-8-sig").lower(), "the protocol is not frozen with this version of the script"
    ty = {"evse_id": pa.int64(), "connector_id": pa.int64(), "start_datetime": pa.string(), "energy_kwh": pa.float64(), "flag_id": pa.int64()}
    s = pc.read_csv(RAW / "evwatts.public.session.csv", convert_options=pc.ConvertOptions(include_columns=list(ty), column_types=ty, strings_can_be_null=True)).to_pandas(); s["i"] = pos.reindex(s.evse_id).to_numpy(); s = s[s.i.notna()]; s["i"] = s.i.astype(int)
    if only is not None: s = s[only[s.i.to_numpy()]]
    s["d"] = (pd.to_datetime(s.start_datetime, format="ISO8601").dt.normalize() - T0).dt.days; assert s.d.between(0, NT - 1).all(); return s.drop(columns="evse_id")


def clean(s):
    """internal use, implausible power and sessions above 140 kWh are dropped; missing or negative energy counts as 0; repeated records keep the largest"""
    s = s[((s.flag_id & 1024) == 0) & ((s.flag_id & 1) == 0) & ~(s.energy_kwh > MAXKWH)]; s = s.assign(energy_kwh=s.energy_kwh.fillna(0).clip(lower=0)).sort_values("energy_kwh").drop_duplicates(["i", "connector_id", "start_datetime"], keep="last")
    E = np.zeros((len(g), NT), "float32"); np.add.at(E, (s.i.to_numpy(), s.d.to_numpy()), s.energy_kwh.to_numpy()); return E


def quality(s):
    """share of sessions touched by the cleaning, new and old chargers side by side; a gap in missing energy above 0.05 is stated with the result"""
    who = np.where(np.isin(np.arange(len(g)), new), "new", np.where(~isnew & (Z - A >= HIST), "old", "")); q = pd.DataFrame(dict(type=TYPE[s.i], who=who[s.i], missing=s.energy_kwh.isna(), negative=s.energy_kwh < 0, zero=s.energy_kwh == 0, above_limit=s.energy_kwh > MAXKWH, implausible_kw=(s.flag_id & 1) > 0, internal=(s.flag_id & 1024) > 0))
    q = q[q.who != ""].groupby(["type", "who"]).mean(); return {t: q.loc[t].T.to_dict() | {"missing_gap": float(q.missing[t, "new"] - q.missing[t, "old"])} for t in TYPES}


def full(U, E, seed=1):
    use, week = setup(U); CE = np.zeros((len(g), NT + 1)); np.cumsum(E / PORT[:, None], axis=1, dtype=float, out=CE[:, 1:]); r = np.random.default_rng(seed)
    z = {"A": rows(new, use, week, CE, r), "B": rows(new, use, week, CE, r, normal=True), "control": rows(ctl, use, week, CE, r)}
    z = {k: v for k, v in z.items() if len(v)}; m = {k: {t: measure(v, t) for t in TYPES if (v.type == t).any()} for k, v in z.items()}; return z, m, verdicts(m["A"], m["B"], m.get("control"))


SHOW = ["to_masked_mature|ratio", "level_mature|new", "forecast_mature|new", "over_mature|new", "over_mature|masked", "over_mature|diff", "over_kwh_mature|new", "over_kwh_mature|masked", "to_peers_mature|new", "to_peers_mature|masked", "ramp|new", "ramp|masked", "ramp|diff", "wape_mature|new", "wape_mature|masked", "wape_scot_mature|new", "over_scot_mature|new", "scot_halves_bias_mature|new", "scot_wape_change_mature|new", "scot_vs_zero_mature|new", "scot_wape_change_mature|masked", "over_early|new", "over_early|masked", "to_peers_early|new", "wape_early|new", "wape_scot_early|new"]
def show(m, v):
    fm = lambda c: f"{c['est']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    for k in m:
        for t in m[k]:
            o = m[k][t]; print(f"\n## {k} | {t}: {o['n']} new, {o['n_masked']} masked, {o['area_n']} areas, {o['month_n']} months")
            for q in (SHOW if k == "A" else ["to_masked_mature|ratio", "to_peers_mature|new", "to_peers_mature|masked", "ramp|new", "ramp|masked", "ramp|diff", "over_mature|diff"]): print(f"  {q:32s} areas {fm(ci(o['area'][q]))}   months {fm(ci(o['month'][q]))}")
    for t in v: print("\n", t, {h: (x["verdict"], round(x["p_holm"], 4)) if isinstance(x, dict) else round(x, 3) for h, x in v[t].items()})


def pack(m, v, **more):
    return json.dumps(dict(verdicts=v, **more, measures={k: {t: {cl: {q: ci(x) for q, x in m[k][t][cl].items()} for cl in ("area", "month")} | {q: m[k][t][q] for q in ("n", "n_masked", "area_n", "month_n")} for t in m[k]} for k in m}), indent=1)


def one(a):
    global A, Z, new, ctl, month
    sav = A.copy(), Z.copy(), new, ctl, month; z, m, v = full(*made_up(a[0], a[1]), seed=a[1]); A, Z, new, ctl, month = sav; return {(t, h): v[t][h]["verdict"] for t, h in TESTS} | {(t, "masked"): v[t]["masked_to_peers"] for t in v} | {(t, q): float(m["A"][t]["area"][q][0]) for t in TYPES for q in ("to_masked_mature|ratio", "to_peers_mature|new", "to_peers_mature|masked", "ramp|new", "ramp|masked", "ramp|diff", "over_mature|new", "over_mature|masked", "over_mature|diff", "scot_wape_change_mature|new", "scot_wape_change_mature|masked", "scot_vs_zero_mature|new")} | {("L2 public", "control ramp minus new ramp"): v["L2 public"]["control_minus_new_ramp"]} | {(t, "ramp|diff, normal week"): float(m["B"][t]["area"]["ramp|diff"][0]) for t in TYPES}


if __name__ == "__main__":
    print("chargers", len(g), "| new", {t: int((TYPE[new] == t).sum()) for t in TYPES}, "| control", len(ctl), "| Scottish factors", FAC)
    if "dry" in opt and "seeds" in opt:
        from multiprocessing import Pool
        if opt.get("load") == "sessions": old_counts()
        with Pool(8) as pool: r = pd.DataFrame(pool.map(one, [(opt["dry"], 100 + k) for k in range(int(opt["seeds"]))]))
        for c in r: print(c, r[c].value_counts().to_dict() if r[c].dtype == object else "mean %.3f, range %.3f to %.3f" % (r[c].mean(), r[c].min(), r[c].max()))
    elif "dry" in opt:
        n = [old_set(i, int(A[i])) for i in new]; assert [len(o) for o, _ in n] == X.n_old.tolist() and [k + 1 for _, k in n] == X.group.str[0].astype(int).tolist(); print("comparison groups agree with stage 1")
        z, m, v = full(*made_up(opt["dry"], 7)); show(m, v); print("\nresult file would hold", len(pack(m, v)), "characters")
    elif "qc" in opt:
        s = read_energy(only=~isnew & (Z - A >= HIST)); assert not isnew[s.i.to_numpy()].any(); ty = TYPE[s.i.to_numpy()]; e = s.energy_kwh; print("OLD chargers", s.i.nunique(), "sessions", len(s), "| missing", int(e.isna().sum()), "negative", int((e < 0).sum()))
        print(e.groupby(ty).describe(percentiles=[.001, .01, .5, .99, .999]).round(2).to_string()); print("share of sessions: 0 kWh", (e == 0).groupby(ty).mean().round(4).to_dict(), "above 140 kWh", (e > MAXKWH).groupby(ty).mean().round(6).to_dict())
        for b, n in ((1, "implausible kW"), (2, "overlapping"), (4, "soc falls"), (16, "duplicate"), (64, "under 2.5 min"), (128, "0 kWh"), (256, "under 0.3 kWh"), (1024, "internal"), (8192, "energy missing"), (16384, "no dst"), (32768, "no end time"), (65536, "negative duration")): print(f"  flag {b} {n}:", ((s.flag_id & b) > 0).groupby(ty).mean().round(4).to_dict())
        u = s[s.duplicated(["i", "connector_id", "start_datetime"], keep=False)]; print("repeated records", len(u), "with equal energy", int((u.groupby(["i", "connector_id", "start_datetime"]).energy_kwh.nunique() == 1).sum()))
        E = clean(s); use = ~isnew & (Z - A >= HIST); day = E / PORT[:, None]; print("kWh per day and port at old chargers, highest charger-days", {t: np.sort(day[use & (TYPE == t)].ravel())[::-1][[0, 9, 99, 999]].round(0).tolist() for t in TYPES})
        mo = (T0 + pd.to_timedelta(np.arange(NT), "D")).to_period("Q"); print("mean kWh per day and port, chargers there since 2019 and seen after 2022-10, by quarter"); fix = use & (A <= 160) & (Z >= 1200); print(pd.DataFrame({t: pd.Series(day[fix & (TYPE == t)].mean(0)).groupby(mo).mean() for t in TYPES}).round(2).T.to_string())
    elif "run" in opt:
        f = OUT / "evwatts_test.json"; assert not f.exists(), "the test has been run already"
        s = read_energy(); q = quality(s); z, m, v = full(P, clean(s)); f.write_text(pack(m, v, cleaning=q), encoding="utf-8")
        for k in z: z[k].to_parquet((OUT if "out" in opt else C) / f"evwatts_rows_{k}.parquet")
        show(m, v); print("\nshare of sessions touched by the cleaning"); [print(t, q[t]) for t in q]
