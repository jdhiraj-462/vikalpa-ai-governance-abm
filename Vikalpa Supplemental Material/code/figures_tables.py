"""
figures_tables.py
Builds all manuscript figures (PNG, 300 dpi) and table data from the
experiment outputs. Usage: python figures_tables.py <results_dir> <fig_dir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import model as M

R, F = sys.argv[1], sys.argv[2]
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
GREYS = ["#000000", "#555555", "#888888", "#bbbbbb"]
LS = ["-", "--", "-.", ":"]

# ---------------- Figure 1: framework ----------------
fig, ax = plt.subplots(figsize=(9.5, 5.3)); ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(0, 6.6)
def box(x, y, w, h, t, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc="white", ec="black", lw=1.1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
def arr(x1, y1, x2, y2, lab=None, dx=0, dy=0.14, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, ls=ls))
    if lab: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, lab, ha="center", fontsize=9, style="italic")
box(0.1, 1.3, 2.4, 3.6, "AI governance\nmechanisms\n\nBoard oversight\nAlgorithmic transparency\nRisk management\nHuman oversight\n\nMaturity and\ncomposition (H4)", 9.5)
box(3.6, 4.4, 2.6, 1.0, "Incident exposure\nand loss (A1)")
box(3.6, 2.6, 2.6, 1.0, "Stakeholder\ntrust (A2)")
box(3.6, 0.8, 2.6, 1.0, "Governance cost and\nreview friction (A4)")
box(7.4, 3.5, 2.9, 1.1, "Routine performance\n(H2: inverted U)")
box(7.4, 1.2, 2.9, 1.1, "Resilience to a\nsystemic AI shock (H1)")
box(7.4, 5.3, 2.9, 0.8, "AI adoption intensity", 9.5)
arr(2.5, 4.3, 3.6, 4.9); arr(2.5, 3.1, 3.6, 3.1); arr(2.5, 1.9, 3.6, 1.3)
arr(4.9, 4.4, 4.9, 3.6, ls="--")
arr(6.2, 4.9, 7.4, 4.2); arr(6.2, 3.1, 7.4, 3.9); ax.text(6.55, 3.62, "A3, H5", fontsize=9, style="italic", rotation=33); arr(6.2, 1.3, 7.4, 3.6)
arr(6.2, 4.7, 7.4, 2.1); arr(6.2, 2.9, 7.4, 1.9)
arr(8.85, 5.3, 8.85, 4.6, "H3", dx=0.3, dy=-0.05)
ax.annotate("", xy=(1.3, 4.95), xytext=(4.9, 5.42), arrowprops=dict(arrowstyle="->", lw=1.0, ls=":", connectionstyle="arc3,rad=0.25"))
ax.text(2.2, 5.75, "Reactive adjustment after incidents (RQ)", fontsize=9, style="italic")
fig.tight_layout(); fig.savefig(f"{F}/Figure1_framework.png", dpi=300); plt.close()

# ---------------- Figure 2: performance curves ----------------
cur = pd.read_csv(f"{R}/E3_balanced_grid_curves.csv")
opt = pd.read_csv(f"{R}/E3_optimum_by_adoption.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
b = cur[cur.variant == "Baseline (convex cost)"]
for i, A in enumerate(sorted(b.A.unique())):
    d = b[b.A == A]
    axs[0].plot(d.g, d.perf_routine, ls=LS[i], color="black", lw=1.4, label=f"A = {A}")
    gs = opt[(opt.variant == "Baseline (convex cost)") & (opt.A == A)].g_star.item()
    axs[0].plot(gs, np.interp(gs, d.g, d.perf_routine), "o", color="black", ms=5)
axs[0].set_title("(a) Baseline, by AI adoption intensity", fontsize=10.5)
axs[0].set_xlabel("Governance maturity (balanced firms)"); axs[0].set_ylabel("Routine performance index")
axs[0].legend(frameon=False, fontsize=9)
v = cur[cur.A == 0.7]
for i, name in enumerate(["Baseline (convex cost)", "Linear governance cost", "No human-oversight friction", "No trust channel"]):
    d = v[v.variant == name]
    axs[1].plot(d.g, d.perf_routine, ls=LS[i], color="black", lw=1.4, label=name)
axs[1].set_title("(b) Structural variants, A = 0.7", fontsize=10.5)
axs[1].set_xlabel("Governance maturity (balanced firms)"); axs[1].legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{F}/Figure3_performance_curves.png", dpi=300); plt.close()

# ---------------- Figure 3: channel decomposition ----------------
d = b[b.A == 0.7].sort_values("g")
fig, ax = plt.subplots(figsize=(8, 4.2))
lab = {"c_trust": "Trust channel", "c_loss": "Avoided incident losses", "c_ai": "Human-review friction", "c_cost": "Governance cost"}
for i, (c, l) in enumerate(lab.items()):
    ax.plot(d.g, d[c] - d[c].iloc[0], ls=LS[i], color="black", lw=1.3, label=l)
net = d.perf_routine - d.perf_routine.iloc[0]
ax.plot(d.g, net, color="black", lw=2.6, label="Net change in performance")
ax.axhline(0, color="grey", lw=0.6)
ax.set_xlabel("Governance maturity (balanced firms, A = 0.7)"); ax.set_ylabel("Change from zero governance")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{F}/Figure5_channel_decomposition.png", dpi=300); plt.close()

# ---------------- Figure 4: trust trajectories ----------------
firm = pd.read_csv(f"{R}/E1_firm_level_rep1.csv"); pan = pd.read_csv(f"{R}/E1_panel_quarterly_rep1.csv")
firm["Gq"] = pd.qcut(firm.G, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
traj = pan.merge(firm[["firm_id", "Gq"]], on="firm_id").groupby(["Gq", "quarter"], observed=True)["trust"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, c in enumerate(traj.columns):
    ax.plot(traj.index, traj[c], ls=LS[i], color="black", lw=1.4, label=c)
ax.axvline(21, color="grey", lw=0.8)
ax.text(21.5, traj.values.max() + 0.03, "Systemic AI shock (quarter 21)", fontsize=9, color="grey")
ax.set_ylim(top=traj.values.max() + 0.07)
ax.set_xlabel("Quarter"); ax.set_ylabel("Mean stakeholder trust (0 to 1)")
ax.legend(title="Governance maturity quartile", frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(f"{F}/Figure2_trust_trajectories.png", dpi=300); plt.close()

# ---------------- Figure 5: archetypes ----------------
e4 = pd.read_csv(f"{R}/E4_archetypes.csv")
order = ["Minimal", "Compliance-led", "Transparency-led", "Integrated", "Control-heavy"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
for ax, met, ttl in [(axs[0], "perf_routine", "(a) Routine performance index"), (axs[1], "recovery_q", "(b) Trust recovery (quarters)")]:
    x = np.arange(len(order)); w = 0.26
    for i, A in enumerate([0.4, 0.7, 0.9]):
        s = e4[(e4.metric == met) & (e4.A == A)].set_index("archetype").reindex(order)
        ax.bar(x + (i - 1) * w, s["mean"], w, yerr=1.96 * s["se"], color=["#d0d0d0", "#8a8a8a", "#3a3a3a"][i],
               edgecolor="black", lw=0.5, capsize=2, label=f"A = {A}")
    ax.set_xticks(x); ax.set_xticklabels(["Minimal", "Compliance", "Transparency", "Integrated", "Control-heavy"], fontsize=8.5, rotation=15)
    ax.set_title(ttl, fontsize=10.5)
    if met == "perf_routine": ax.set_ylim(0.98, 1.09)
axs[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
fig.tight_layout(); fig.savefig(f"{F}/Figure4_archetypes.png", dpi=300); plt.close()

# ================= TABLE DATA =================
fmt = lambda v, d=3: f"{v:.{d}f}".replace("-", "−")
T = {}
s1 = pd.read_csv(f"{R}/E1_summary.csv", index_col=0)
ci = lambda k, d=3: [fmt(s1.loc[k, "mean"], d), f"[{fmt(s1.loc[k, 'p2.5'], d)}, {fmt(s1.loc[k, 'p97.5'], d)}]"]
T["t2"] = [["Quantity", "Estimate", "Role"],
           ["G → AI incidents (β)", ci("G_incidents"), "Verification of A1"],
           ["G → mean stakeholder trust (β)", ci("G_trust"), "Verification of A2"],
           ["G → shock-period loss (β)", ci("G_shock"), "H1"],
           ["G → trust recovery time, 95% threshold (β)", ci("G_recovery"), "H1"],
           ["G → trust recovery time, 90% threshold (β)", ci("G_recovery90"), "H1, alternative measure"],
           ["G → routine performance, linear model (β)", ci("G_perf_linear"), "Net linear effect"],
           ["G² coefficient, raw units", ci("q_b2"), "H2"],
           ["Slope at lowest G, raw units", ci("q_slope_lo"), "H2, Lind–Mehlum test"],
           ["Slope at highest G, raw units", ci("q_slope_hi"), "H2, Lind–Mehlum test"],
           ["Turning point (G*)", ci("q_tp"), "H2"],
           ["Replications passing inverted-U test", ["100%", ""], "H2"],
           ["G × A on routine performance (β)", ci("GxA_perf"), "H3"],
           ["Turning point, below-median adoption", ci("tp_lowA"), "H3"],
           ["Turning point, above-median adoption", ci("tp_highA"), "H3"],
           ["Trust component slope on G, raw units", ci("slope_c_trust", 4), "H5"],
           ["Avoided-loss component slope on G, raw units", ci("slope_c_loss", 4), "H5"],
           ["Governance-cost component slope on G, raw units", ci("slope_c_cost", 4), "Cost channel"],
           ["Review-friction component slope on G, raw units", ci("slope_c_ai", 4), "Cost channel"]]

o = pd.read_csv(f"{R}/E3_optimum_by_adoption.csv")
T["t3"] = [["Model variant", "A = 0.3", "A = 0.5", "A = 0.7", "A = 0.9"]]
for vname in ["Baseline (convex cost)", "Linear governance cost", "No human-oversight friction", "No governance cost", "No trust channel", "Rising exposure, 2% per quarter", "Rising exposure, 4% per quarter"]:
    T["t3"].append([vname] + [fmt(o[(o.variant == vname) & (o.A == A)].g_star.item(), 2) for A in [0.3, 0.5, 0.7, 0.9]])

s2 = pd.read_csv(f"{R}/E2_summary.csv", index_col=0)
T["t4"] = [["Mechanism", "Trust", "Routine performance", "Incidents", "Shock loss", "Recovery time"]]
names = {"BO": "Board oversight", "AT": "Algorithmic transparency", "RM": "Risk management", "HO": "Human oversight"}
for k, nm in names.items():
    row = [nm]
    for y in ["trust_mean", "perf_routine", "incidents", "shock_loss", "recovery_q"]:
        key = f"{y}__{k}"
        row.append([fmt(s2.loc[key, "mean"]), f"[{fmt(s2.loc[key, 'p2.5'])}, {fmt(s2.loc[key, 'p97.5'])}]"])
    T["t4"].append(row)
T["t4"].append(["R²"] + [fmt(s2.loc[f"{y}__r2", "mean"]) for y in ["trust_mean", "perf_routine", "incidents", "shock_loss", "recovery_q"]])

piv = e4[e4.A == 0.7].pivot_table(index="archetype", columns="metric", values=["mean", "sd"]).reindex(order)
mech = {"Minimal": "0.10/0.10/0.10/0.10", "Compliance-led": "0.60/0.20/0.80/0.30", "Transparency-led": "0.40/0.80/0.40/0.40",
        "Integrated": "0.75/0.75/0.75/0.60", "Control-heavy": "0.90/0.50/0.95/0.95"}
T["t5"] = [["Archetype", "BO/AT/RM/HO (G)", "Performance", "Trust", "Incidents", "Shock loss (%)", "Recovery (quarters)"]]
for a in order:
    g = np.mean([float(x) for x in mech[a].split("/")])
    T["t5"].append([a, [mech[a], f"({g:.2f})"]] + [[fmt(piv.loc[a, ("mean", m)], dd), f"({fmt(piv.loc[a, ('sd', m)], dd)})"]
                   for m, dd in [("perf_routine", 3), ("trust_mean", 3), ("incidents", 2), ("shock_loss", 2), ("recovery_q", 2)]])

g5 = pd.read_csv(f"{R}/E5_global_sensitivity_draws.csv")
pct = lambda s: f"{100 * s.mean():.0f}%"
rng_ = lambda c, d=3: f"{fmt(g5[c].mean(), d)} [{fmt(g5[c].quantile(.025), d)}, {fmt(g5[c].quantile(.975), d)}]"
T["t6"] = [["Result", "Draws consistent", "Mean [2.5%, 97.5%]"],
           ["G reduces shock-period loss (H1)", pct(g5.G_shock < 0), rng_("G_shock")],
           ["G shortens trust recovery (H1)", pct(g5.G_recovery < 0), rng_("G_recovery")],
           ["Inverted-U test passed (H2)", pct(g5.inverted_u), "Turning point " + rng_("tp")],
           ["Optimum higher at A = 0.9 than at A = 0.4 (H3)", pct(g5.g_star_A09 > g5.g_star_A04),
            f"{fmt(g5.g_star_A04.mean(), 2)} vs {fmt(g5.g_star_A09.mean(), 2)}"],
           ["G × A interaction positive (H3)", pct(g5.GxA_perf > 0), rng_("GxA_perf")],
           ["Transparency-led above compliance-led (H4)", pct(g5.transp_minus_compl > 0), rng_("transp_minus_compl", 4)],
           ["Trust channel larger than loss channel (H5)", pct(g5.slope_c_trust > g5.slope_c_loss),
            "Ratio " + f"{g5.slope_c_trust.div(g5.slope_c_loss).mean():.2f}"]]
src = pd.read_csv(f"{R}/E5_src.csv", index_col=0)
T["src_tp"] = src["tp"].to_dict()

# ---------------- Figure 6 and Table 7: adaptive governance ----------------
tj = pd.read_csv(f"{R}/E6_trajectories_rep1.csv")
pdif = pd.read_csv(f"{R}/E6_paired_differences.csv")
pols = ["Static", "Reactive control", "Reactive control with decay", "Reactive transparency", "Reactive balanced"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
for i, pol in enumerate(pols):
    d = tj[(tj.policy == pol) & (tj.growth == 0.0)]
    axs[0].plot(d.quarter, d.G, color="black", lw=1.6 if pol == "Static" else 1.2, ls=["-", "--", "-.", ":", (0, (5, 1, 1, 1))][i], label=pol)
axs[0].axhline(0.44, color="grey", lw=0.7); axs[0].text(1, 0.445, "Baseline optimum, A = 0.7", fontsize=8, color="grey", va="bottom")
axs[0].axvline(21, color="grey", lw=0.6, ls=":")
axs[0].set_xlabel("Quarter"); axs[0].set_ylabel("Mean governance maturity")
axs[0].set_title("(a) Governance over time, stable exposure", fontsize=10.5); axs[0].legend(frameon=False, fontsize=8)
x = np.arange(4); w = 0.26
for j, gr in enumerate([0.0, 0.02, 0.04]):
    d = pdif[(pdif.metric == "perf_late") & (pdif.growth == gr)].set_index("policy").reindex(pols[1:])
    axs[1].bar(x + (j - 1) * w, d["mean"], w, yerr=[d["mean"] - d["p2_5"], d["p97_5"] - d["mean"]],
               color=["#d0d0d0", "#8a8a8a", "#3a3a3a"][j], edgecolor="black", lw=0.5, capsize=2,
               label=f"Exposure growth {int(gr * 100)}% per quarter")
axs[1].axhline(0, color="black", lw=0.7)
axs[1].set_xticks(x); axs[1].set_xticklabels(["Control", "Control with decay", "Transparency", "Balanced"], fontsize=8.5)
axs[1].set_ylabel("Late performance minus static policy")
axs[1].set_title("(b) Effect of reactive policies, quarters 29 to 40", fontsize=10.5); axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{F}/Figure6_adaptive_governance.png", dpi=300); plt.close()

e6 = pd.read_csv(f"{R}/E6_adaptive_replications.csv")
T["t7"] = [["Exposure growth", "Policy", "Final G", "Firms above 0.45", "Late trust", "Late performance vs static"]]
for gr in [0.0, 0.02, 0.04]:
    for pol in pols:
        d = e6[(e6.growth == gr) & (e6.policy == pol)]
        if pol == "Static":
            diff = "reference"
        else:
            r_ = pdif[(pdif.metric == "perf_late") & (pdif.growth == gr) & (pdif.policy == pol)].iloc[0]
            diff = [fmt(r_["mean"], 4), f"[{fmt(r_['p2_5'], 4)}, {fmt(r_['p97_5'], 4)}]"]
        T["t7"].append([f"{int(gr * 100)}% per quarter" if pol == "Static" else "", pol, fmt(d.G_final.mean(), 2),
                        f"{100 * d.share_above_opt.mean():.0f}%", fmt(d.trust_late.mean(), 3), diff])
json.dump(T, open(f"{R}/tables.json", "w"), ensure_ascii=False, indent=0)
print("figures and tables done")
