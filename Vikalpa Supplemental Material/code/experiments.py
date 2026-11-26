"""
experiments.py
Runs every simulation experiment reported in the manuscript and writes the
results to <out_dir>. Usage:  python experiments.py <out_dir>

E1  Monte Carlo population experiment (correlated mechanisms), 100 replications
E2  Orthogonal Latin hypercube design for mechanism effects, 50 replications
E3  Virtual experiment on balanced governance levels with structural variants
E4  Governance archetypes at three adoption levels
E5  Global sensitivity analysis, 300 Latin hypercube parameter draws
E6  Adaptive governance: reactive policies under stable and rising exposure, 30 replications
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import statsmodels.api as sm
import model as M

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs(OUT, exist_ok=True)
N = 600


def zols(df, y, xs):
    """OLS on standardised variables; returns coefficient dict."""
    d = df[[y] + xs].astype(float)
    d = (d - d.mean()) / d.std(ddof=0)
    r = sm.OLS(d[y], sm.add_constant(d[xs])).fit()
    return r.params.drop("const").to_dict(), r.rsquared


def quad_test(df, y="perf_routine"):
    """Inverted-U test following Lind and Mehlum (2010), raw units."""
    X = sm.add_constant(np.column_stack([df["G"], df["G"] ** 2, df["A"]]))
    r = sm.OLS(df[y].to_numpy(), X).fit(cov_type="HC3")
    b1, b2 = r.params[1], r.params[2]
    V = r.cov_params()
    gmin, gmax = df["G"].min(), df["G"].max()
    def slope(g):
        s = b1 + 2 * b2 * g
        se = np.sqrt(V[1, 1] + 4 * g * g * V[2, 2] + 4 * g * V[1, 2])
        return s, s / se
    s_lo, t_lo = slope(gmin); s_hi, t_hi = slope(gmax)
    tp = -b1 / (2 * b2) if b2 != 0 else np.nan
    passed = bool(b2 < 0 and t_lo > 1.645 and t_hi < -1.645 and gmin < tp < gmax)
    return dict(b1=b1, b2=b2, tp=tp, slope_lo=s_lo, t_lo=t_lo, slope_hi=s_hi, t_hi=t_hi, inverted_u=passed)


def summarise(rows):
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number, bool]).astype(float)
    return pd.DataFrame({"mean": num.mean(), "p2.5": num.quantile(0.025), "p97.5": num.quantile(0.975)})


def e1(R=100):
    rows = []
    for r in range(R):
        rng = np.random.default_rng(1000 + r)
        f = M.firms_correlated(N, rng)
        if r == 0:
            out, pan = M.simulate(f, M.BASE, rng, panel=True)
            out.to_csv(f"{OUT}/E1_firm_level_rep1.csv", index=False)
            pan.to_csv(f"{OUT}/E1_panel_quarterly_rep1.csv", index=False)
        else:
            out = M.simulate(f, M.BASE, rng)
        row = {"rep": r + 1}
        c, row["r2_inc"] = zols(out, "incidents", ["G", "A"]); row["G_incidents"] = c["G"]
        c, row["r2_trust"] = zols(out, "trust_mean", ["G", "A"]); row["G_trust"] = c["G"]
        c, row["r2_shock"] = zols(out, "shock_loss", ["G", "A"]); row["G_shock"] = c["G"]
        c, row["r2_rec"] = zols(out, "recovery_q", ["G", "A"]); row["G_recovery"] = c["G"]
        c, _ = zols(out, "recovery_q90", ["G", "A"]); row["G_recovery90"] = c["G"]
        row["censored_share"] = out["recovery_censored"].mean()
        c, row["r2_perf_lin"] = zols(out, "perf_routine", ["G", "A"]); row["G_perf_linear"] = c["G"]
        q = quad_test(out); row.update({f"q_{k}": v for k, v in q.items()})
        o2 = out.assign(GxA=lambda d: ((d.G - d.G.mean()) / d.G.std()) * ((d.A - d.A.mean()) / d.A.std()))
        c, _ = zols(o2, "perf_routine", ["G", "A", "GxA"]); row["GxA_perf"] = c["GxA"]
        med = out["A"].median()
        row["tp_lowA"] = quad_test(out[out.A < med])["tp"]
        row["tp_highA"] = quad_test(out[out.A >= med])["tp"]
        # channel decomposition: raw slope of each additive component on G (controlling A)
        for comp in ["c_ai", "c_trust", "c_cost", "c_loss"]:
            X = sm.add_constant(out[["G", "A"]].to_numpy())
            row[f"slope_{comp}"] = sm.OLS(out[comp].to_numpy(), X).fit().params[1]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/E1_replications.csv", index=False)
    summarise(rows).to_csv(f"{OUT}/E1_summary.csv")


def e2(R=50):
    rows = []
    for r in range(R):
        rng = np.random.default_rng(2000 + r)
        f = M.firms_lhs(N, rng)
        out = M.simulate(f, M.BASE, rng)
        if r == 0: out.to_csv(f"{OUT}/E2_firm_level_rep1.csv", index=False)
        row = {"rep": r + 1}
        for y in ["trust_mean", "perf_routine", "incidents", "shock_loss", "recovery_q"]:
            c, r2 = zols(out, y, M.MECH + ["A"])
            for k in M.MECH: row[f"{y}__{k}"] = c[k]
            row[f"{y}__r2"] = r2
        row["max_abs_mech_corr"] = np.abs(np.corrcoef(out[M.MECH].T.to_numpy()) - np.eye(4)).max()
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/E2_replications.csv", index=False)
    summarise(rows).to_csv(f"{OUT}/E2_summary.csv")


VARIANTS = {
    "Baseline (convex cost)": {},
    "Linear governance cost": {"cost_form": "linear"},
    "No human-oversight friction": {"ho_drag": 0.0},
    "No governance cost": {"gov_cost": 0.0},
    "No trust channel": {"beta_trust": 0.0},
    "Rising exposure, 2% per quarter": {"lam_growth": 0.02},
    "Rising exposure, 4% per quarter": {"lam_growth": 0.04},
}
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
A_LEVELS = [0.3, 0.5, 0.7, 0.9]


def balanced_grid(p, A, n, rng):
    f = pd.concat([M.firms_fixed({k: g for k in M.MECH}, A, n).assign(g=g) for g in GRID], ignore_index=True)
    out = M.simulate(f, p, rng)
    return out.groupby("g")[["perf_routine", "trust_mean", "incidents", "shock_loss", "recovery_q",
                             "c_ai", "c_trust", "c_cost", "c_loss"]].mean()


def optimum(curve):
    """Performance-maximising g from a fourth-order polynomial fitted to the grid means."""
    cf = np.polyfit(curve.index.to_numpy(), curve.to_numpy(), 4)
    xs = np.linspace(0, 1, 1001)
    return float(xs[np.argmax(np.polyval(cf, xs))])


def e3(n=300):
    rows, curves = [], []
    for vi, (vname, chg) in enumerate(VARIANTS.items()):
        p = dict(M.BASE); p.update(chg)
        for ai, A in enumerate(A_LEVELS):
            rng = np.random.default_rng(3000 + 10 * vi + ai)
            g = balanced_grid(p, A, n, rng)
            g = g.assign(variant=vname, A=A).reset_index()
            curves.append(g)
            gs = optimum(g.set_index("g")["perf_routine"])
            rows.append(dict(variant=vname, A=A, g_star=gs,
                             perf_at_0=g.loc[g.g == 0, "perf_routine"].item(),
                             perf_at_star=g.set_index("g")["perf_routine"].max(),
                             perf_at_1=g.loc[g.g == 1, "perf_routine"].item()))
    pd.concat(curves).to_csv(f"{OUT}/E3_balanced_grid_curves.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/E3_optimum_by_adoption.csv", index=False)


ARCH = {
    "Minimal":          dict(BO=0.10, AT=0.10, RM=0.10, HO=0.10),
    "Compliance-led":   dict(BO=0.60, AT=0.20, RM=0.80, HO=0.30),
    "Transparency-led": dict(BO=0.40, AT=0.80, RM=0.40, HO=0.40),
    "Integrated":       dict(BO=0.75, AT=0.75, RM=0.75, HO=0.60),
    "Control-heavy":    dict(BO=0.90, AT=0.50, RM=0.95, HO=0.95),
}


def e4(n=300):
    rows = []
    for ai, A in enumerate([0.4, 0.7, 0.9]):
        for k, (name, cfg) in enumerate(ARCH.items()):
            rng = np.random.default_rng(4000 + 10 * ai + k)
            out = M.simulate(M.firms_fixed(cfg, A, n), M.BASE, rng)
            for col in ["perf_routine", "trust_mean", "incidents", "shock_loss", "recovery_q"]:
                rows.append(dict(A=A, archetype=name, G=np.mean(list(cfg.values())), metric=col,
                                 mean=out[col].mean(), sd=out[col].std(), se=out[col].std() / np.sqrt(n)))
    pd.DataFrame(rows).to_csv(f"{OUT}/E4_archetypes.csv", index=False)


def e5(D=300):
    rng0 = np.random.default_rng(5000)
    k = len(M.GSA_PARAMS)
    U = np.empty((D, k))
    for j in range(k):
        U[:, j] = (rng0.permutation(D) + rng0.random(D)) / D
    factors = 0.75 + 0.5 * U
    rows = []
    for d in range(D):
        p = dict(M.BASE)
        for j, name in enumerate(M.GSA_PARAMS):
            p[name] = M.BASE[name] * factors[d, j]
        rng = np.random.default_rng(6000 + d)
        out = M.simulate(M.firms_correlated(N, rng), p, rng)
        row = {f"f_{n}": factors[d, j] for j, n in enumerate(M.GSA_PARAMS)}
        row["G_trust"] = zols(out, "trust_mean", ["G", "A"])[0]["G"]
        row["G_incidents"] = zols(out, "incidents", ["G", "A"])[0]["G"]
        row["G_shock"] = zols(out, "shock_loss", ["G", "A"])[0]["G"]
        row["G_recovery"] = zols(out, "recovery_q", ["G", "A"])[0]["G"]
        q = quad_test(out); row["inverted_u"] = q["inverted_u"]; row["tp"] = q["tp"]
        o2 = out.assign(GxA=lambda d_: ((d_.G - d_.G.mean()) / d_.G.std()) * ((d_.A - d_.A.mean()) / d_.A.std()))
        row["GxA_perf"] = zols(o2, "perf_routine", ["G", "A", "GxA"])[0]["GxA"]
        # balanced-grid optimum at low and high adoption (100 firms per grid point)
        gl = balanced_grid(p, 0.4, 100, rng)["perf_routine"]
        gh = balanced_grid(p, 0.9, 100, rng)["perf_routine"]
        row["g_star_A04"] = optimum(gl); row["g_star_A09"] = optimum(gh)
        X = sm.add_constant(out[["G", "A"]].to_numpy())
        row["slope_c_trust"] = sm.OLS(out["c_trust"].to_numpy(), X).fit().params[1]
        row["slope_c_loss"] = sm.OLS(out["c_loss"].to_numpy(), X).fit().params[1]
        tl = M.simulate(M.firms_fixed(ARCH["Transparency-led"], 0.7, 100), p, rng)["perf_routine"].mean()
        cl = M.simulate(M.firms_fixed(ARCH["Compliance-led"], 0.7, 100), p, rng)["perf_routine"].mean()
        row["transp_minus_compl"] = tl - cl
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/E5_global_sensitivity_draws.csv", index=False)
    # standardised regression coefficients (SRC) of key outputs on parameter factors
    X = df[[f"f_{n}" for n in M.GSA_PARAMS]]
    Xz = (X - X.mean()) / X.std()
    src = {}
    for y in ["tp", "g_star_A09", "G_shock", "G_recovery"]:
        yy = df[y]
        yz = (yy - yy.mean()) / yy.std()
        r = sm.OLS(yz, sm.add_constant(Xz)).fit()
        src[y] = r.params.drop("const").round(3).to_dict(); src[y]["R2"] = round(r.rsquared, 3)
    pd.DataFrame(src).to_csv(f"{OUT}/E5_src.csv")


POLICIES = {
    "Static": dict(adapt="none"),
    "Reactive control": dict(adapt="control"),
    "Reactive control with decay": dict(adapt="control", adapt_decay=0.05),
    "Reactive transparency": dict(adapt="transparency"),
    "Reactive balanced": dict(adapt="balanced"),
}
GROWTH = [0.0, 0.02, 0.04]


def e6(R=30):
    """Adaptive governance: firms respond to public incidents by adding governance."""
    rows, traj = [], []
    for gi, gr in enumerate(GROWTH):
        for pi, (pname, pchg) in enumerate(POLICIES.items()):
            p = dict(M.BASE); p.update(pchg); p["lam_growth"] = gr
            for r in range(R):
                rng_f = np.random.default_rng(7000 + r)          # same firms for every policy
                f = M.firms_correlated(N, rng_f)
                rng = np.random.default_rng(8000 + 100 * gi + r)  # common random numbers across policies
                if r == 0:
                    out, pan = M.simulate(f, p, rng, panel=True)
                    t_ = pan.groupby("quarter")[["G", "trust", "performance"]].mean().reset_index()
                    traj.append(t_.assign(policy=pname, growth=gr))
                else:
                    out = M.simulate(f, p, rng)
                rows.append(dict(policy=pname, growth=gr, rep=r + 1,
                                 G_start=out["G"].mean(), G_final=out["G_final"].mean(),
                                 AT_final=out["AT_final"].mean(), RM_final=out["RM_final"].mean(),
                                 HO_final=out["HO_final"].mean(), BO_final=out["BO_final"].mean(),
                                 share_above_opt=(out["G_final"] > 0.45).mean(),
                                 perf_routine=out["perf_routine"].mean(), perf_late=out["perf_late"].mean(),
                                 trust_late=out["trust_late"].mean(), incidents=out["incidents"].mean(),
                                 shock_loss=out["shock_loss"].mean(), recovery_q=out["recovery_q"].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/E6_adaptive_replications.csv", index=False)
    cols = [c for c in df.columns if c not in ("policy", "growth", "rep")]
    grp = df.groupby(["growth", "policy"])[cols]
    summ = pd.concat({"mean": grp.mean(), "p2.5": grp.quantile(0.025), "p97.5": grp.quantile(0.975)}, axis=1)
    summ.to_csv(f"{OUT}/E6_adaptive_summary.csv")
    # paired differences against the static policy (common random numbers)
    base = df[df.policy == "Static"].set_index(["growth", "rep"])
    diffs = []
    for pname in POLICIES:
        if pname == "Static": continue
        x = df[df.policy == pname].set_index(["growth", "rep"])
        for c in ["perf_late", "perf_routine", "trust_late", "recovery_q", "shock_loss"]:
            dd = (x[c] - base[c]).groupby(level=0)
            for gr, v in dd:
                diffs.append(dict(policy=pname, growth=gr, metric=c, mean=v.mean(),
                                  p2_5=v.quantile(.025), p97_5=v.quantile(.975)))
    pd.DataFrame(diffs).to_csv(f"{OUT}/E6_paired_differences.csv", index=False)
    pd.concat(traj).to_csv(f"{OUT}/E6_trajectories_rep1.csv", index=False)


if __name__ == "__main__":
    t0 = time.time()
    with open(f"{OUT}/parameters_baseline.json", "w") as fh:
        json.dump(M.BASE, fh, indent=2)
    for name, fn in [(a, globals()[a.lower()]) for a in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["E1", "E2", "E3", "E4", "E5", "E6"])]:
        t = time.time(); fn(); print(name, "done in", round(time.time() - t, 1), "s", flush=True)
    print("total", round(time.time() - t0, 1), "s")
