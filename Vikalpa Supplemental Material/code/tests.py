"""
tests.py
Verification tests for model.py (extreme-condition and logic checks, following
Sargent, 2013). Run:  python tests.py   (prints PASS/FAIL for each test)
"""
import numpy as np
import model as M

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name)

rng = np.random.default_rng(1)
p = dict(M.BASE)

# 1. Zero AI adoption gives zero incidents and zero incident loss
f = M.firms_fixed(dict(BO=.5, AT=.5, RM=.5, HO=.5), 0.0, 500)
o = M.simulate(f, p, rng)
check("No AI use -> no incidents", o["incidents"].sum() == 0 and o["c_loss"].sum() == 0)

# 2. Without a shock and without incidents, trust stays at its long-run level
q = dict(p, lam0=0.0)
o = M.simulate(M.firms_fixed(dict(BO=.3, AT=.6, RM=.2, HO=.4), 0.8, 200), q, rng, shock=False)
target = p["trust_base"] + p["trust_at"] * .6 + p["trust_bo"] * .3
check("No incidents -> trust equals long-run level", np.allclose(o["trust_mean"], target))

# 3. Trust always lies in [0, 1]
q = dict(p, trust_dmg=50.0, lam0=3.0)
o, pan = M.simulate(M.firms_correlated(300, rng), q, rng, panel=True)
check("Trust bounded in [0, 1] under extreme damage", pan["trust"].between(0, 1).all())

# 4. Full risk management lowers the incident count (large sample)
lo = M.simulate(M.firms_fixed(dict(BO=0, AT=0, RM=0, HO=0), 0.9, 3000), p, rng)["incidents"].mean()
hi = M.simulate(M.firms_fixed(dict(BO=0, AT=0, RM=1, HO=0), 0.9, 3000), p, rng)["incidents"].mean()
check("Risk management reduces incidents", hi < lo * 0.65)

# 5. Additive decomposition reproduces mean performance (noise averages out)
o = M.simulate(M.firms_correlated(2000, rng), dict(p, noise=0.0), rng)
recon = 1 + o["c_ai"] + o["c_trust"] + o["c_cost"] + o["c_loss"]
check("Decomposition terms sum to mean performance", np.allclose(recon, o["perf_mean"], atol=1e-9))

# 6. With zero governance cost and no oversight friction, performance does not fall with governance
q = dict(p, gov_cost=0.0, ho_drag=0.0, noise=0.0)
a = M.simulate(M.firms_fixed({k: 0.0 for k in M.MECH}, 0.7, 3000), q, rng)["perf_routine"].mean()
b = M.simulate(M.firms_fixed({k: 1.0 for k in M.MECH}, 0.7, 3000), q, rng)["perf_routine"].mean()
check("Costless governance cannot reduce performance", b >= a)

# 7. Same seed gives identical output (reproducibility)
r1 = M.simulate(M.firms_correlated(100, np.random.default_rng(9)), p, np.random.default_rng(10))
r2 = M.simulate(M.firms_correlated(100, np.random.default_rng(9)), p, np.random.default_rng(10))
check("Fixed seeds reproduce results exactly", r1.equals(r2))

# 8. Latin hypercube design produces near-orthogonal mechanisms
f = M.firms_lhs(600, rng)
c = np.corrcoef(f[M.MECH].T.to_numpy()); off = np.abs(c - np.eye(4)).max()
check("LHS mechanisms nearly uncorrelated (|r| < 0.15)", off < 0.15)

# 9. Systemic shock lowers trust in the shock quarter
q = dict(p, lam0=0.0)
_, pan = M.simulate(M.firms_fixed(dict(BO=.5, AT=.5, RM=.5, HO=.5), 0.5, 50), q, rng, panel=True)
t20 = pan[pan.quarter == 20]["trust"].mean(); t21 = pan[pan.quarter == 21]["trust"].mean()
check("Shock lowers trust in quarter 21", t21 < t20)

n_fail = sum(not ok for _, ok in results)
print(f"\n{len(results) - n_fail}/{len(results)} tests passed")
raise SystemExit(n_fail)
