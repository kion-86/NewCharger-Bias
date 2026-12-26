"""EV WATTS: secondary results listed in docs/EVWATTS_PROTOCOL.md (not used for the verdict). Written after the test was run.
Fast chargers: the version without heavy-duty chargers. parts: prepare | late | groups | office | local | tree | seeds | curve | posthoc | power      usage: python -I -X utf8 evwatts_secondary.py --part=late [--seed=2]"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

arg = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--")); part = arg["part"]; f = Path(__file__).with_name("evwatts_test.py"); sys.argv = sys.argv[:1]; T = {"__name__": "evwatts_test", "__file__": str(f)}; exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), T)
R, C, g, TYPES, NT, T0, ci, boot = (T[k] for k in ("R", "C", "g", "TYPES", "NT", "T0", "ci", "boot")); assert (R / "results/evwatts_test.json").exists() and (R / "results/evwatts_test_cars.json").exists(), "the test comes first"
OUT = R / f"results/evwatts_secondary_{part}{arg.get('seed', '')}.json"; ENERGY = C / "evwatts_daily_energy.npy"; heavy = pd.read_parquet(C / "evwatts_heavy_duty.parquet").heavy.to_numpy(); res = {}
fm = lambda c: f"{c['est']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
worse = lambda S, q: max((ci(q(boot(S, cl)[0])) for cl in ("area", "month")), key=lambda c: c["hi"] - c["lo"])      # the wider of the two intervals


def without(drop):
    """take chargers out of the sample and out of every comparison group"""
    k = ~drop; T["new"], T["ctl"] = T["new"][k[T["new"]]], T["ctl"][k[T["ctl"]]]; T["MEM"] = [defaultdict(lambda: np.zeros(0, int), {a: o[k[o]] for a, o in m.items()}) for m in T["MEM"]]


def cumulative(): E = np.load(ENERGY); CE = np.zeros((len(g), NT + 1)); np.cumsum(E / T["PORT"][:, None], axis=1, dtype=float, out=CE[:, 1:]); return CE


def line(z, w="mature"):
    """level against the comparison group, for new and masked chargers, and the difference in over-forecast"""
    q = {"new_to_peers": lambda S: S(z["y_" + w], True) / S(z["p_" + w], True), "masked_to_peers": lambda S: S(z["y_" + w], False) / S(z["p_" + w], False), "over_new": lambda S: S(z.p_base - z["y_" + w], True) / S(z["y_" + w], True), "over_masked": lambda S: S(z.p_base - z["y_" + w], False) / S(z["y_" + w], False)}
    q["over_diff"] = lambda S: q["over_new"](S) - q["over_masked"](S); return {k: worse(z, v) for k, v in q.items()} | {"n": int(z.real.sum()), "areas": int(z.area.nunique()), "months": int(z.month.nunique())}


def tell(lab, o): print(f"{lab:62s} n {o['n']:5d} | new/peers {fm(o['new_to_peers'])} | masked/peers {fm(o['masked_to_peers'])} | over-forecast new {o['over_new']['est']:+.2f}, masked {o['over_masked']['est']:+.2f}, difference {fm(o['over_diff'])}"); return o


if part == "prepare":
    s = T["read_energy"](); np.save(ENERGY, T["clean"](s)); print("saved", ENERGY, np.load(ENERGY).shape)

elif part == "late":      # does the gap close later? the same chargers in every window
    CE = cumulative(); without(heavy); use, week = T["setup"](T["P"])
    for stay, wins in ((364, dict(mature=(91, 182), later=(182, 364))), (546, dict(mature=(91, 182), later=(182, 364), second_year=(364, 546)))):
        T["STAY"] = stay; T["W"] = dict(base=(-91, 0)) | wins; z = T["rows"](T["new"], use, week, CE, np.random.default_rng(1)); print(f"\nchargers followed for {stay} days")
        for t in TYPES:
            for w in wins: res[f"{t}|{stay}|{w}"] = tell(f"{t}, {w} (days {wins[w][0]}-{wins[w][1]-1})" + (", post hoc" if w == "second_year" else ""), line(z[z.type == t], w))

elif part == "groups":
    z = pd.read_parquet(C / "evwatts_rows_cars_A.parquet"); a = g.iloc[z.i.to_numpy()].reset_index(drop=True); z = z.reset_index(drop=True); year = (T0 + pd.to_timedelta(a.a, "D")); half = np.where(year < "2021-07-01", "opened 2020-10 to 2021-06", "opened 2021-07 to 2022-06")
    G = g.assign(k=g[["type", "area", "venue", "pricing", "num_ports"]].fillna("?").agg("|".join, axis=1)); gone = G[G.b < NT - 1].groupby("k").b.apply(np.array).to_dict(); swap = {i: bool((np.abs(gone.get(G.k[i], np.array([-9999])) - G.a[i]) <= 30).any()) for i in np.unique(z.i)}; swapped = z.i.map(swap).to_numpy()
    for t in TYPES:
        m = (z.type == t).to_numpy(); print(); cuts = [("all", m), ("first seen after day 28 of a quarter", m & (a.lagq >= 28).to_numpy()), ("not a likely replacement (same kind left within 30 days)", m & ~swapped)] + [(h, m & (half == h)) for h in np.unique(half)] + [("compared within a metro area", m & (z.level <= 1).to_numpy()), ("compared within a region", m & (z.level >= 2).to_numpy())] + [("pricing " + str(k), m & (a.pricing == k).to_numpy()) for k in ("Free", "Paid", "Undesignated")] + [("venue " + str(k), m & (a.venue == k).to_numpy()) for k in sorted(a.venue[m].unique())]
        for lab, c in cuts:
            if len(np.unique(z.i[c])) >= 40: res[f"{t}|{lab}"] = tell(f"{t}, {lab}", line(z[c]))
    CE = cumulative(); without(heavy); T["MEM"] = [defaultdict(lambda: np.zeros(0, int), {k: o[g.a.to_numpy()[o] <= (pd.Timestamp("2019-11-30") - T0).days] for k, o in q.items()}) for q in T["MEM"]]; use, week = T["setup"](T["P"]); z = T["rows"](T["new"], use, week, CE, np.random.default_rng(1)); print()
    for t in TYPES: res[f"{t}|legacy"] = tell(f"{t}, old chargers only from before December 2019", line(z[z.type == t]))

elif part == "office":      # level 2 at business offices: the same sample rules and the same test functions on another set of chargers
    G = pd.read_parquet(C / "evwatts_groups.parquet"); at = pd.read_parquet(C / "evwatts_chargers.parquet"); lev = G.merge(at[["evse_id", "charge_level"]], on="evse_id").charge_level.to_numpy(); G = G[(lev == "L2") & (G.venue == "Business Office").to_numpy()].reset_index(drop=True); n = len(G); S0 = (pd.Timestamp("2019-10-01") - T0).days
    p = pd.read_parquet(C / "evwatts_presence.parquet"); pos = pd.Series(np.arange(n), index=G.evse_id); P = np.zeros((n, NT), bool); q = p[p.evse_id.isin(G.evse_id)]; P[pos.reindex(q.evse_id).to_numpy(), q.d] = True; A, Z = G.a.to_numpy(), G.b.to_numpy(); F = np.bincount(A, minlength=NT)
    bulk = np.array([F[d] > max(10, 5 * np.median(F[np.arange(max(d % 7, d - 28), min(NT, d + 29), 7)])) for d in A]); ok = (A >= S0 + 365) & (A + 1 + 182 <= NT) & (Z >= A + 182) & (G.lagq.to_numpy() >= 14) & ~bulk; und = G.area.str.startswith("no metro"); tp = "office|" + G.num_ports + "|"
    T["RAW"] = T["REAL"]; T.update(g=G, P=P, pos=pos, A=A, Z=Z, PORT=G.num_ports.astype(float).to_numpy(), AREA=G.area.to_numpy(), TYPE=np.full(n, "L2 public"), month=np.asarray((T0 + pd.to_timedelta(A, "D")).to_period("M").astype(str)), isnew=ok, new=np.flatnonzero(ok), ctl=np.zeros(0, int)); key = np.column_stack([np.where(und, "", tp + G.area), np.where(und, "", tp + G.area), tp + G.region.fillna("?"), tp + G.region.fillna("?")]); T["KEY"] = key; T["MEM"] = [pd.Series(np.arange(n)).groupby(key[:, k]).apply(np.array).to_dict() for k in range(4)]
    E = T["clean"](T["read_energy"]()); CE = np.zeros((n, NT + 1)); np.cumsum(E / T["PORT"][:, None], axis=1, dtype=float, out=CE[:, 1:]); use, week = T["setup"](P); z = T["rows"](T["new"], use, week, CE, np.random.default_rng(1)); print("office chargers", n, "bulk-day chargers", int((bulk & (A >= S0 + 365)).sum())); res["office"] = tell("L2 at business offices", line(z))

elif part == "local":      # correction learned from earlier real openings of the same network, applied to later ones
    z = pd.read_parquet(C / "evwatts_rows_cars_A.parquet"); z = z[z.real].reset_index(drop=True); X = pd.read_parquet(C / "evwatts_new_chargers.parquet"); z["event"] = pd.Series(X.event.to_numpy(), index=X.evse_id).reindex(g.evse_id.to_numpy()[z.i]).to_numpy(); S = (pd.Timestamp("2021-10-01") - T0).days; rng = np.random.default_rng(5)
    for t in TYPES:
        a = z[(z.type == t) & (z.d0 + 182 <= S)]; b = z[(z.type == t) & (z.d0 >= S)].reset_index(drop=True); y = b.y_mature; ea = a.groupby("event")[["y_mature", "p_base", "p_mature"]].sum(); k0, k1 = ea.y_mature.sum() / ea.p_base.sum(), ea.y_mature.sum() / ea.p_mature.sum(); ks = T["FAC"][t]["mature"]
        print(f"\n{t}: learned from {len(a)} chargers in {len(ea)} openings (mature window over before October 2021), applied to {len(b)} chargers opened from October 2021 | local factor on the forecast {k0:.3f}, on same-date peers {k1:.3f}, Scottish {ks:.3f}"); o = dict(n_train=len(a), openings_train=len(ea), n_test=len(b), k_forecast=k0, k_peers=k1)
        for lab, k, p in (("old chargers' forecast, no correction", 1, b.p_base), ("x Scottish factor", ks, b.p_base), ("x local factor", k0, b.p_base), ("same-date peers, no correction", 1, b.p_mature), ("same-date peers x Scottish factor", ks, b.p_mature), ("same-date peers x local factor", k1, b.p_mature)):
            w = b.assign(real=True); o[lab] = dict(bias=worse(w, lambda B: B(k * p - y, True) / B(y, True)), wape=worse(w, lambda B: B((k * p - y).abs(), True) / B(y, True))); print(f"  {lab:40s} average bias {fm(o[lab]['bias'])}   error (share of load; 1 = forecasting zero) {fm(o[lab]['wape'])}")
        v = ea.to_numpy(); tot = b.p_mature.sum() / y.sum()
        for n in (1, 3, 5, 10, 20, 50, 100):
            if n <= len(v): j = rng.integers(len(v), size=(4000, n)); k = v[j, 0].sum(1) / v[j, 2].sum(1); r = np.abs(k * tot - 1); o[f"openings {n}"] = dict(median=float(np.median(r)), p90=float(np.quantile(r, .9)), better=float((r < abs(tot - 1)).mean())); print(f"  factor from {n:3d} openings: remaining bias, middle {np.median(r):.2f}, 90% of draws below {np.quantile(r, .9):.2f}; smaller than without correction ({abs(tot-1):.2f}) in {(r < abs(tot-1)).mean():.0%}")
        res[t] = o

elif part == "tree":      # a learned model with all attributes instead of the group mean, trained on masked old chargers only
    import os; os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    z = pd.read_parquet(C / "evwatts_rows_cars_A.parquet").reset_index(drop=True); c = pd.read_parquet(C / "evwatts_connector.parquet"); c["evse_id"] = c.evse_id.astype(int); kw = c.groupby("evse_id").agg(power=("power_kw", lambda x: "|".join(sorted(set(x)))), plug=("connector_type", lambda x: "|".join(sorted(set(x))))); a = g.join(kw, on="evse_id").iloc[z.m.to_numpy()].reset_index(drop=True)
    q = pd.DataFrame({k: a[k].fillna("?").astype("category").cat.codes for k in ("venue", "pricing", "land_use", "region", "area", "num_ports", "power", "plug")}); cat = list(q.columns); q["forecast"], q["level"], q["day"], q["season"] = z.p_base, z.level, z.d0, z.d0 % 365; fold = np.random.default_rng(0).integers(0, 5, len(g))[z.m.to_numpy()]; z["tree"] = np.nan
    learners = {"boosted trees": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, min_samples_leaf=60, l2_regularization=1., categorical_features=cat, random_state=0), "random forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=40, max_features=.5, n_jobs=8, random_state=0), "boosted trees, absolute error": lambda: HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, min_samples_leaf=60, l2_regularization=1., categorical_features=cat, random_state=0)}      # the last one: the training target used in Scotland
    for t, learner in [(t, l) for t in TYPES for l in learners]:
        m = (z.type == t).to_numpy(); add = np.zeros(len(z))
        for k in range(5):
            tr = m & ~z.real.to_numpy() & (fold != k); mod = learners[learner]().fit(q[tr], z.y_mature[tr]); h = m & ~z.real.to_numpy() & (fold == k); z.loc[h, "tree"] = mod.predict(q[h]); r = m & z.real.to_numpy(); add[r] += mod.predict(q[r]) / 5
        r = m & z.real.to_numpy(); z.loc[r, "tree"] = add[r]; w = z[m]; over = lambda S, r, c: S(w[c] - w.y_mature, r) / S(w.y_mature, r); err = lambda S, r, c: S((w[c] - w.y_mature).abs(), r) / S(w.y_mature, r)
        o = {f"{n}|{s}": worse(w, lambda S: fn(S, r, c)) for n, fn in (("over", over), ("error", err)) for c in ("tree",) for s, r in (("new", True), ("masked", False))}; o["over|diff"] = worse(w, lambda S: over(S, True, "tree") - over(S, False, "tree")); o["group mean over|diff"] = worse(w, lambda S: over(S, True, "p_base") - over(S, False, "p_base")); y, p = w.y_mature[~w.real], w.tree[~w.real]; o["r2_masked"] = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()); y, p = w.y_mature[w.real], w.tree[w.real]; o["r2_new"] = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        o |= {f"error minus group mean|{s}": worse(w, lambda S: err(S, r, "tree") - err(S, r, "p_base")) for s, r in (("new", True), ("masked", False))}      # post hoc: would the masked test pick the right method?
        print(f"\n{t}, {learner}"); [print(f"  {k:28s}", fm(v) if isinstance(v, dict) else round(v, 3)) for k, v in o.items()]; res[f"{t}|{learner}"] = o
elif part == "curve":      # descriptive, for the figure: load in each week after day 0 against the comparison group
    CE = cumulative(); without(heavy); z = pd.read_parquet(C / "evwatts_rows_cars_A.parquet").reset_index(drop=True); w = 7 * np.arange(27); Y, Q = np.zeros((len(z), 26)), np.zeros((len(z), 26))
    for r, (i, m, d, k) in enumerate(zip(z.i, z.m, z.d0, z.level)): o = T["members"](i, k, d - 1); o = o[o != m]; Y[r] = np.diff(CE[m, d + w]) / 7; Q[r] = np.diff(CE[np.ix_(o, d + w)], axis=1).mean(0) / 7
    assert np.allclose(Y[:, 13:].mean(1), z.y_mature) and np.allclose(Q[:, 13:].mean(1), z.p_mature)      # weeks 14-26 are the main window of the test
    for t in TYPES:
        c = (z.type == t).to_numpy(); a = z[c]; res[t] = {"n": int(a.real.sum())} | {s: [worse(a, lambda S: S(Y[c, j], r) / S(Q[c, j], r)) for j in range(26)] for s, r in (("new", True), ("masked", False))}; print(t, "new", [round(v["est"], 2) for v in res[t]["new"]], "masked", [round(v["est"], 2) for v in res[t]["masked"]])

elif part == "posthoc":      # chosen after seeing the results: opening quarter, and is one area or one month behind the result?
    z = pd.read_parquet(C / "evwatts_rows_cars_A.parquet").reset_index(drop=True); a = g.iloc[z.i.to_numpy()].reset_index(drop=True); qu = (T0 + pd.to_timedelta(a.a, "D")).dt.to_period("Q").astype(str).to_numpy(); ratio = lambda b: (b.y_mature[b.real].sum() / b.p_mature[b.real].sum(), b.p_base[b.real].sum() / b.y_mature[b.real].sum() - b.p_base[~b.real].sum() / b.y_mature[~b.real].sum())
    for t in TYPES:
        b = z[z.type == t]; print()
        for q in np.unique(qu[b.index]):
            if q != "2020Q3": res[f"{t}|{q}"] = tell(f"{t}, opened in {q}", line(z[(z.type == t) & (qu == q)]))
        for cl in ("area", "month"):
            r = {v: ratio(b[b[cl] != v]) for v in b[cl].unique()}; lo, hi = min(r, key=lambda v: r[v][0]), max(r, key=lambda v: r[v][0]); lod = min(r, key=lambda v: r[v][1]); res[f"{t}|leave one {cl} out"] = dict(lowest=[lo, *r[lo]], highest=[hi, *r[hi]], smallest_difference=[lod, *r[lod]]); print(f"{t}, leaving out one {cl}: new/peers from {r[lo][0]:.3f} (without {lo}) to {r[hi][0]:.3f} (without {hi}); smallest difference in over-forecast {r[lod][1]:+.3f} (without {lod})")
        w = b[b.real].groupby("area")[["y_mature", "p_mature"]].sum(); w["n"] = b[b.real].groupby("area").size(); w = w[w.n >= 15]; k = w.y_mature / w.p_mature; print(f"{t}: areas with 15+ new chargers {len(w)}, new below peers in {int((k < 1).sum())}, below 0.9 in {int((k < .9).sum())}"); res[f"{t}|areas"] = dict(areas=len(w), below_1=int((k < 1).sum()), below_09=int((k < .9).sum()), ratio={i: round(float(v), 3) for i, v in k.items()}); print("  ", dict(sorted(res[f"{t}|areas"]["ratio"].items(), key=lambda v: v[1])))

elif part == "power":      # chosen after seeing the results: old chargers of the same power class only
    c = pd.read_parquet(C / "evwatts_connector.parquet"); c["evse_id"] = c.evse_id.astype(int); rank = {"<8 kW": 1, ">8 kW": 2, "<30 kW": 3, "30 kW - 100 kW": 4, ">100 kW": 5, "Undesignated": 0}; kw = c.assign(r=c.power_kw.map(rank)).groupby("evse_id").r.max(); pw = g.evse_id.map(kw).fillna(0).astype(int).to_numpy(); name = {v: k for k, v in rank.items()}; Z = T["Z"]; A = T["A"]; o = ~T["isnew"] & (Z - A >= 365)
    for t in TYPES: m = g.type.to_numpy() == t; isn = np.isin(np.arange(len(g)), T["new"]); print(t, "power class, share of new", {name[k]: round(float((pw[m & isn & ~heavy] == k).mean()), 3) for k in np.unique(pw[m])}, "old", {name[k]: round(float((pw[m & o & ~heavy] == k).mean()), 3) for k in np.unique(pw[m])})
    CE = cumulative(); E = T["KEY"]; T["KEY"] = np.array([[f"{k}|{q}" if k != "" else "" for k in row] for row, q in zip(E, pw)]); T["MEM"] = [pd.Series(np.arange(len(g))).groupby(T["KEY"][:, k]).apply(np.array).to_dict() for k in range(4)]; without(heavy); use, week = T["setup"](T["P"]); z = T["rows"](T["new"], use, week, CE, np.random.default_rng(1)); q = pw[z.i.to_numpy()]; print()
    for t in TYPES:
        m = (z.type == t).to_numpy(); res[f"{t}|same power"] = tell(f"{t}, old chargers of the same power class", line(z[m]))
        for k in np.unique(q[m]):
            if len(np.unique(z.i[m & (q == k)])) >= 40: res[f"{t}|{name[k]}"] = tell(f"{t}, {name[k]} (same power class)", line(z[m & (q == k)]))

elif part == "seeds":      # other random draws of masked chargers: does any verdict change?
    E = np.load(ENERGY); sd = int(arg["seed"])
    for v in ("frozen", "without heavy-duty"):
        if v != "frozen": without(heavy)
        z, m, w = T["full"](T["P"], E, seed=sd); res[v] = {t: {h: w[t][h]["verdict"] for h in ("H1", "H2", "H3", "H4") if h in w[t]} | {"masked_to_peers": round(w[t]["masked_to_peers"], 3), "H1": w[t]["H1"]["verdict"], "over_diff": worse(z["A"][z["A"].type == t], lambda S, a=z["A"][z["A"].type == t]: S(a.p_base - a.y_mature, True) / S(a.y_mature, True) - S(a.p_base - a.y_mature, False) / S(a.y_mature, False))} for t in TYPES}
if res: OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
