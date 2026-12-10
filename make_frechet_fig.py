"""
Fréchet-distance figure for the paper (frechet_groups.pdf), read from evaluation.csv files.

Each model is given as a run folder (containing evaluation.csv, written by evaluate_samples.py)
or as a path to the evaluation.csv itself. Defaults: the demographic models from
results/overnight_2026-12-02; the two cancer-type baselines must be given.

    python make_frechet_fig.py \
        --tissue /content/runs/baseline_cancer_v --tissue_cfg /content/runs/tissue_cfg_cancer_v

Also prints the rows of the appendix table (tab:fd) with the same numbers.
"""
import argparse, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "overnight_2026-12-02")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tissue", required=True, help="cancer-type baseline (no CFG)")
ap.add_argument("--tissue_cfg", required=True, help="cancer-type baseline with CFG")
ap.add_argument("--demo", default=os.path.join(R, "demographics_no_cfg_B"))
ap.add_argument("--demo_cfg", default=os.path.join(R, "cfg_B"))
ap.add_argument("--labels", default="Cancer type,Cancer type + CFG,Demographics,Demographics + CFG")
ap.add_argument("--out", default="frechet_groups.pdf")
args = ap.parse_args()

def load(p):
    f = p if p.endswith(".csv") else os.path.join(p, "evaluation.csv")
    d = pd.read_csv(f)
    get = lambda sec, g, m: float(d[(d.section == sec) & (d.group == g) & (d.metric == m)].value.iloc[0])
    return get
runs = [load(p) for p in (args.tissue, args.tissue_cfg, args.demo, args.demo_cfg)]
models = args.labels.split(",")

P50, P10 = "frechet_pca50", "frechet_pca10_group"
panels = [("Overall (PCA-50)", [("All", P50, "all")]),
          ("Sex (PCA-10)", [("Female", P10, "sex=female"), ("Male", P10, "sex=male")]),
          ("Race (PCA-10)", [(n, P10, f"race={k}") for n, k in
                             [("White", "white"), ("Black", "black"), ("Asian", "asian"), ("Unknown", "unknown")]]),
          ("Age (PCA-10)", [(n, P10, f"age={k}") for n, k in
                            [("<40", "<40"), ("40–59", "40-59"), ("60–74", "60-74"), ("75+", "75+")]])]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "hatch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888", "axes.linewidth": 0.6,
    "xtick.color": "#444", "ytick.color": "#666", "xtick.major.size": 0, "ytick.major.size": 2,
    "ytick.major.width": 0.5})
cols = ["#1d5fb4", "#6fa6ea", "#b8461a", "#f08a55"]   # dark = plain, light + hatch = CFG
hatch = [None, "////", None, "////"]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.15, 2, 4, 4], "wspace": 0.28})
w = 0.2
rows = []
for ax, (title, groups) in zip(axes, panels):
    vals = [[r(sec, g, "gen_vs_new") for r in runs] for _, sec, g in groups]
    floors = [runs[2](sec, g, "floor") for _, sec, g in groups]
    ymax = max(max(v) for v in vals) * 1.16
    for gi, (v, fl) in enumerate(zip(vals, floors)):
        for mi in range(4):
            x = gi + (mi - 1.5) * (w + 0.012)
            ax.bar(x, v[mi], w, color=cols[mi], hatch=hatch[mi], edgecolor="white", linewidth=0.5, zorder=2)
            ax.text(x, v[mi] + ymax * 0.012, f"{v[mi]:.0f}" if v[mi] >= 10 else f"{v[mi]:.1f}",
                    ha="center", va="bottom", fontsize=4.6, color="#333")
        ax.plot([gi - 0.46, gi + 0.46], [fl, fl], color="#111", lw=0.9, ls=(0, (2, 1.2)), zorder=3)
    for (name, _, _), v, fl in zip(groups, vals, floors):
        rows.append((title.split(" ")[0], name, fl, v))
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([n for n, _, _ in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45); ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=4)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5, zorder=0); ax.set_axisbelow(True)
axes[0].set_ylabel("Fréchet distance (lower is better)", fontsize=7)
handles = [Patch(facecolor=c, hatch=h, edgecolor="white", label=m) for c, h, m in zip(cols, hatch, models)]
handles.append(Line2D([0], [0], color="#111", lw=0.9, ls=(0, (2, 1.2)), label="Real-vs-real floor"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.8,
           bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=1.4)
fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.2)
fig.savefig(args.out)
fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250)
print("saved", args.out)

# Appendix table rows (order: Cancer type, Demo, Cancer type+CFG, Demo+CFG, as in tab:fd); best in bold
print("\n% rows for tab:fd  (Floor & Cancer & Demo & Cancer+CFG & Demo+CFG)")
for panel, name, fl, v in rows:
    order = [v[0], v[2], v[1], v[3]]
    best = min(order)
    cells = " & ".join(f"\\textbf{{{x:.1f}}}" if x == best else f"{x:.1f}" for x in order)
    print(f"{panel:8s} {name:8s} & {fl:.1f} & {cells} \\\\")
