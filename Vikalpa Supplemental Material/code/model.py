"""
model.py
Agent-based model of AI governance, stakeholder trust, performance and
resilience in business organisations (ICBM 2027 manuscript, version 2).

The model is fully described in ODD_Model_Description.md (supplementary).
All random draws use numpy Generator objects passed in by the caller, so every
experiment is reproducible from its seed.
"""
import numpy as np
import pandas as pd

MECH = ["BO", "AT", "RM", "HO"]

# Baseline parameters (Table 1 of the manuscript)
BASE = dict(
    T=40, shock_t=20,                 # 40 quarters; shock in quarter 21 (index 20)
    shock_mult=4.0, shock_trust=0.15,
    lam0=0.35, sev_shape=2.0, sev_scale=0.05,
    rm_eff=0.45, ho_eff=0.25,
    det_base=0.30, det_gain=0.60, contain=0.60, pub_detected=0.30,
    trust_dmg=1.6, at_cushion=0.50,
    rec0=0.10, rec_gain=0.20,
    trust_base=0.55, trust_at=0.25, trust_bo=0.10,
    ai_gain=0.10, ho_drag=0.25, beta_trust=0.12,
    gov_cost=0.06, cost_form="convex",
    noise=0.02,
    lam_growth=0.0,                   # per-quarter growth of baseline incident rate
    adapt="none",                     # none | control | transparency | balanced
    adapt_step=0.05, adapt_thr=0.04, adapt_decay=0.0,
)

# Parameters varied in the global sensitivity analysis (+/-25 per cent)
GSA_PARAMS = ["lam0", "rm_eff", "ho_eff", "det_gain", "contain", "trust_dmg",
              "at_cushion", "rec_gain", "trust_at", "ai_gain", "ho_drag",
              "beta_trust", "gov_cost", "shock_mult", "shock_trust"]


def firms_correlated(n, rng, latent_sd=0.15):
    """Population design: mechanisms share a latent governance orientation."""
    latent = rng.beta(2, 2, n)
    f = pd.DataFrame({k: np.clip(latent + rng.normal(0, latent_sd, n), 0, 1) for k in MECH})
    f["A"] = rng.uniform(0.2, 1.0, n)
    return finish(f)


def firms_lhs(n, rng):
    """Orthogonal design: Latin hypercube over the four mechanisms and adoption."""
    cols = MECH + ["A"]
    u = np.empty((n, len(cols)))
    for j in range(len(cols)):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    f = pd.DataFrame(u, columns=cols)
    f["A"] = 0.2 + 0.8 * f["A"]
    return finish(f)


def firms_fixed(cfg, A, n):
    f = pd.DataFrame({k: np.full(n, float(cfg[k])) for k in MECH})
    f["A"] = float(A)
    return finish(f)


def finish(f):
    f["G"] = f[MECH].mean(axis=1)
    f.insert(0, "firm_id", np.arange(1, len(f) + 1))
    return f


def simulate(firms, p, rng, shock=True, panel=False):
    n, T = len(firms), p["T"]
    BO, AT, RM, HO, A = (firms[k].to_numpy(float).copy() for k in MECH + ["A"])
    M0 = {k: firms[k].to_numpy(float).copy() for k in MECH}
    adapt = p.get("adapt", "none")

    def derived(BO, AT, RM, HO, t):
        G = (BO + AT + RM + HO) / 4
        trust_star = np.clip(p["trust_base"] + p["trust_at"] * AT + p["trust_bo"] * BO, 0, 1)
        rec = np.clip(p["rec0"] + p["rec_gain"] * (AT + BO) / 2, 0, 1)
        lam = (p["lam0"] * (1 + p.get("lam_growth", 0.0)) ** t) * A ** 1.2 \
            * np.clip(1 - p["rm_eff"] * RM, 0, 1) * np.clip(1 - p["ho_eff"] * HO, 0, 1)
        det = np.clip(p["det_base"] + p["det_gain"] * (RM + HO) / 2, 0, 1)
        ai_term = p["ai_gain"] * A * (1 - p["ho_drag"] * HO)
        gshape = G ** 2 if p["cost_form"] == "convex" else G
        cost_term = p["gov_cost"] * gshape * (1 + 0.5 * (1 - A))
        return G, trust_star, rec, lam, det, ai_term, cost_term

    G, trust_star, rec, lam, det, ai_term, cost_term = derived(BO, AT, RM, HO, 0)
    trust = trust_star.copy()
    perf = np.zeros((n, T)); tr = np.zeros((n, T)); lossm = np.zeros((n, T)); Gt = np.zeros((n, T))
    c_ai = np.zeros(n); c_cost = np.zeros(n)
    inc = np.zeros(n)
    for t in range(T):
        if adapt != "none" or p.get("lam_growth", 0.0) != 0.0:
            G, trust_star, rec, lam, det, ai_term, cost_term = derived(BO, AT, RM, HO, t)
        is_shock = shock and t == p["shock_t"]
        k = rng.poisson(lam * (p["shock_mult"] if is_shock else 1.0))
        loss = np.zeros(n); dmg = np.zeros(n); pubsum = np.zeros(n)
        idx = np.nonzero(k)[0]
        if idx.size:
            tot = k[idx].sum()
            sev = rng.gamma(p["sev_shape"], p["sev_scale"], tot)
            owner = np.repeat(idx, k[idx])
            detected = rng.random(tot) < det[owner]
            l = np.where(detected, sev * (1 - p["contain"]), sev)
            pub = np.where(detected, p["pub_detected"] * sev, sev)
            loss = np.bincount(owner, weights=l, minlength=n)
            pubsum = np.bincount(owner, weights=pub, minlength=n)
            dmg = p["trust_dmg"] * pubsum * (1 - p["at_cushion"] * AT)
        if is_shock:
            dmg = dmg + p["shock_trust"] * (1 - p["at_cushion"] * AT)
        inc += k
        trust = np.clip(trust + rec * (trust_star - trust) - dmg, 0, 1)
        perf[:, t] = 1 + ai_term + p["beta_trust"] * (trust - 0.5) - cost_term - loss + rng.normal(0, p["noise"], n)
        tr[:, t] = trust; lossm[:, t] = loss; Gt[:, t] = G
        c_ai += ai_term; c_cost += cost_term
        if adapt != "none":
            trig = (pubsum > p["adapt_thr"]) | is_shock
            st = p["adapt_step"] * trig
            if adapt == "control":
                RM = np.clip(RM + st, 0, 1); HO = np.clip(HO + st, 0, 1)
            elif adapt == "transparency":
                AT = np.clip(AT + st, 0, 1); BO = np.clip(BO + st, 0, 1)
            elif adapt == "balanced":
                BO = np.clip(BO + st / 2, 0, 1); AT = np.clip(AT + st / 2, 0, 1)
                RM = np.clip(RM + st / 2, 0, 1); HO = np.clip(HO + st / 2, 0, 1)
            d = p.get("adapt_decay", 0.0)
            if d > 0:
                BO -= d * (BO - M0["BO"]); AT -= d * (AT - M0["AT"])
                RM -= d * (RM - M0["RM"]); HO -= d * (HO - M0["HO"])
    ai_term = c_ai / T; cost_term = c_cost / T

    s = p["shock_t"]
    out = firms.copy()
    out["incidents"] = inc
    out["trust_mean"] = tr.mean(axis=1)
    # routine performance excludes the shock window (quarters 21 to 28)
    routine = np.r_[0:s, s + 8:T]
    out["perf_routine"] = perf[:, routine].mean(axis=1)
    out["perf_mean"] = perf.mean(axis=1)
    out["perf_late"] = perf[:, T - 12:].mean(axis=1)
    out["trust_late"] = tr[:, T - 12:].mean(axis=1)
    out["G_final"] = (BO + AT + RM + HO) / 4
    for k_, v_ in zip(MECH, (BO, AT, RM, HO)): out[k_ + "_final"] = v_
    # additive decomposition of mean performance (equation 6)
    out["c_ai"] = ai_term
    out["c_trust"] = p["beta_trust"] * (tr.mean(axis=1) - 0.5)
    out["c_cost"] = -cost_term
    out["c_loss"] = -lossm.mean(axis=1)
    if shock:
        pre = perf[:, s - 4:s].mean(axis=1)
        out["shock_loss"] = 100 * np.clip(pre[:, None] - perf[:, s:s + 8], 0, None).sum(axis=1) / pre
        tpre = tr[:, s - 1]
        rt = np.full(n, float(T - s)); cens = np.ones(n, bool)
        for thr, col in [(0.95, "recovery_q"), (0.90, "recovery_q90")]:
            ok = tr[:, s:] >= thr * tpre[:, None]
            first = np.where(ok.any(axis=1), ok.argmax(axis=1), T - s).astype(float)
            out[col] = first
            if thr == 0.95: out["recovery_censored"] = ~ok.any(axis=1)
    if panel:
        pan = pd.DataFrame({"firm_id": np.repeat(firms["firm_id"].to_numpy(), T),
                            "quarter": np.tile(np.arange(1, T + 1), n),
                            "performance": perf.ravel(), "trust": tr.ravel(), "G": Gt.ravel()})
        return out, pan
    return out
