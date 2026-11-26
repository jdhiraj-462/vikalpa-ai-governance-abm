"""
validation_analysis.py
Analysis script for the empirical validation survey (Study A in
Empirical_Validation_Protocol.md). It tests H1 to H5 on real survey data.

Usage:
    python validation_analysis.py survey.csv            # real data
    python validation_analysis.py --demo                # random demo data, ONLY to test the script

Expected CSV columns (7-point Likert items, one row per firm):
    BO1-BO3, AT1-AT3, RM1-RM3, HO1-HO3   governance mechanisms
    AD1-AD3                               AI adoption intensity
    TR1-TR4                               stakeholder trust
    PF1-PF4                               routine performance (relative to competitors)
    RC1-RC3                               recovery after most recent AI incident (optional; blank if none)
    size_ln, age, industry                controls

WARNING: --demo data are random numbers. Never report demo output as results.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

SCALES = {"BO": 3, "AT": 3, "RM": 3, "HO": 3, "AD": 3, "TR": 4, "PF": 4, "RC": 3}


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def demo(n=300, seed=1):
    rng = np.random.default_rng(seed)
    d = {}
    for s, k in SCALES.items():
        base = rng.normal(4, 1.2, n)
        for j in range(1, k + 1):
            d[f"{s}{j}"] = np.clip(np.round(base + rng.normal(0, 0.8, n)), 1, 7)
    d["size_ln"] = rng.normal(5, 1, n); d["age"] = rng.integers(2, 60, n)
    d["industry"] = rng.choice(["finance", "manufacturing", "services", "IT"], n)
    return pd.DataFrame(d)


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    if sys.argv[1] == "--demo":
        print("DEMO MODE: random data, for testing the pipeline only.\n")
        df = demo()
    else:
        df = pd.read_csv(sys.argv[1])

    print("Reliability (Cronbach's alpha; aim for 0.70 or above)")
    for s, k in SCALES.items():
        cols = [f"{s}{j}" for j in range(1, k + 1)]
        if all(c in df for c in cols):
            df[s] = df[cols].mean(axis=1)
            print(f"  {s}: {cronbach_alpha(df[cols]):.2f}")
    # rescale to 0-1 so results compare with the simulation
    for s in SCALES:
        if s in df: df[s] = (df[s] - 1) / 6
    df["G"] = df[["BO", "AT", "RM", "HO"]].mean(axis=1)
    z = df.copy()
    for c in ["G", "AD", "TR", "PF", "RC", "BO", "AT", "RM", "HO", "size_ln", "age"]:
        if c in z: z[c] = (z[c] - z[c].mean()) / z[c].std()
    ctrl = "+ size_ln + age + C(industry)"

    print("\nH1 resilience: RC on G (higher RC = faster recovery)")
    if "RC" in z and z["RC"].notna().sum() > 30:
        m = smf.ols(f"RC ~ G + AD {ctrl}", z.dropna(subset=["RC"])).fit(cov_type="HC3")
        print(f"  beta_G = {m.params['G']:.3f}, p = {m.pvalues['G']:.4f}")

    print("\nH2 inverted U: PF on G + G^2 (raw 0-1 units), Lind-Mehlum test")
    m = smf.ols(f"PF ~ G + I(G**2) + AD {ctrl}", df).fit(cov_type="HC3")
    b1, b2 = m.params["G"], m.params["I(G ** 2)"]
    V = m.cov_params().loc[["G", "I(G ** 2)"], ["G", "I(G ** 2)"]].to_numpy()
    for label, g in [("lowest G", df.G.min()), ("highest G", df.G.max())]:
        s = b1 + 2 * b2 * g
        se = np.sqrt(V[0, 0] + 4 * g * g * V[1, 1] + 4 * g * V[0, 1])
        print(f"  slope at {label} ({g:.2f}): {s:.3f}, t = {s / se:.2f}")
    print(f"  G^2 = {b2:.3f} (p = {m.pvalues['I(G ** 2)']:.4f}); turning point = {-b1 / (2 * b2):.3f}")

    print("\nH3 moderation by adoption: PF on G x AD")
    m = smf.ols(f"PF ~ G * AD {ctrl}", z).fit(cov_type="HC3")
    print(f"  beta_GxAD = {m.params['G:AD']:.3f}, p = {m.pvalues['G:AD']:.4f}")

    print("\nH4 composition: PF and TR on the four mechanisms")
    for y in ["PF", "TR"]:
        m = smf.ols(f"{y} ~ BO + AT + RM + HO + AD {ctrl}", z).fit(cov_type="HC3")
        print(f"  {y}: " + ", ".join(f"{k} {m.params[k]:.3f} (p {m.pvalues[k]:.3f})" for k in ["BO", "AT", "RM", "HO"]))

    print("\nH5 trust channel: bootstrap indirect effect G -> TR -> PF (2,000 resamples)")
    rng = np.random.default_rng(7); ind = []
    for _ in range(2000):
        s = z.sample(len(z), replace=True, random_state=int(rng.integers(1e9)))
        a = smf.ols(f"TR ~ G + AD {ctrl}", s).fit().params["G"]
        b = smf.ols(f"PF ~ G + TR + AD {ctrl}", s).fit().params["TR"]
        ind.append(a * b)
    print(f"  indirect = {np.mean(ind):.3f}, 95% CI [{np.percentile(ind, 2.5):.3f}, {np.percentile(ind, 97.5):.3f}]")


if __name__ == "__main__":
    main()
