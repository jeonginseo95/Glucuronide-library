# Supplementary Figure S6

from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator

matplotlib.rcParams["svg.fonttype"] = "none"   # keep text editable in Illustrator
matplotlib.rcParams["font.family"] = "Arial"

SAVE = True   # False = preview only (figure window / Interactive Window), nothing in ../figures is overwritten

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd().parent
IN, OUT = ROOT / "input", ROOT / "figures"
OUT.mkdir(exist_ok=True)

# row ID, role (stats table), name (figure)
SET = [(2298, "biliverdin (library)", "Biliverdin"),
       (9913, "biliverdin + GlcA*", "Biliverdin glucuronide")]

# %% Load
meta = pd.read_csv(IN / "gnps2_metadata_extended_new.tsv", sep="\t").set_index("filename").ATTRIBUTE_MetforminResponseGroup
mhr, mlr = meta[meta == "MHR"].index.tolist(), meta[meta == "MLR"].index.tolist()
X = pd.read_csv(IN / "feature_table_unfiltered_PQN_pos_v1.csv", index_col=0)[mhr + mlr].astype(float)
R = pd.read_csv(IN / "per_feature_results_unfiltered_pos_v1.csv").set_index("row_id")
LIB = (pd.read_csv(IN / "merged_feature_library_search_results.tsv", sep="\t")
       .sort_values("cosine", ascending=False).drop_duplicates("query_scan").set_index("query_scan"))

# %% Stats
rows = []
for i, role, _ in SET:
    a, b = X.loc[i, mhr], X.loc[i, mlr]
    d_mhr, d_mlr = int((a > 0).sum()), int((b > 0).sum())
    a1, a0, b1, b0 = d_mlr, len(mlr) - d_mlr, d_mhr, len(mhr) - d_mhr
    p_fisher = stats.fisher_exact([[a1, a0], [b1, b0]])[1]
    OR = ((a1 + .5) / (a0 + .5)) / ((b1 + .5) / (b0 + .5))
    se = np.sqrt(1 / (a1 + .5) + 1 / (a0 + .5) + 1 / (b1 + .5) + 1 / (b0 + .5))
    w = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    assert np.isclose(w.pvalue, R.loc[i, "p_mannwhitney"])   # same as part1b.py
    lib = LIB.loc[i] if i in LIB.index else None
    rows.append(dict(mode="pos", row_id=i, role=role, mz=R.mz[i], rt_min=R.rt_min[i], family=int(R.family_id[i]),
                     library=lib.library_filename if lib is not None else "",
                     cosine=lib.cosine if lib is not None else np.nan,
                     n_MHR=len(mhr), n_MLR=len(mlr), det_MHR=d_mhr, det_MLR=d_mlr,
                     OR_MLR_vs_MHR=OR, OR_CI_low=np.exp(np.log(OR) - 1.96 * se),
                     OR_CI_high=np.exp(np.log(OR) + 1.96 * se), fisher_p=p_fisher,
                     median_area_MHR=a.median(), median_area_MLR=b.median(), wilcoxon_U_MHR=w.statistic,
                     rank_biserial_MHR_vs_MLR=2 * w.statistic / (len(a) * len(b)) - 1, wilcoxon_p=w.pvalue))
T = pd.DataFrame(rows).set_index("row_id", drop=False)
if SAVE: T.to_csv(OUT / "biliverdin_2298_9913_fisher_wilcoxon_stats.csv", index=False)
print(T.round(4).to_string(index=False))

# %% Figure: detection (top) and abundance (bottom)
GC = {"MHR": "#1f6fb4", "MLR": "#e08a1e"}
tint = lambda c, a: tuple(1 - a * (1 - np.array(to_rgb(c))))   # solid colour, no transparency
FILL = {g: tint(c, .35) for g, c in GC.items()}
EDGE = {g: tint(c, .6) for g, c in GC.items()}
FS_NAME, FS_LABEL, FS_GROUP, FS_TICK, FS_P = 11, 10, 10, 8.5, 8.5   # font sizes (pt)
W, H, BOX_RATIO = 5.2, 5.2, 1.6                                     # inches; boxplot / bar panel height


def style(ax):
    ax.set_xlim(-.6, 1.6); ax.set_xticks([0, 1]); ax.set_xticklabels(["MHR", "MLR"], fontsize=FS_GROUP)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)


def bracket(ax, y, h, text):
    ax.plot([0, 0, 1, 1], [y - h, y, y, y - h], color="k", lw=.8)
    ax.text(.5, y + h * .6, text, ha="center", va="bottom", fontsize=FS_P)


rng = np.random.default_rng(5)   # fixed jitter
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(2, 2, height_ratios=[1, BOX_RATIO], left=.14, right=.95, top=.92, bottom=.07, hspace=.35, wspace=.45)
for c, (i, _, name) in enumerate(SET):
    r = T.loc[i]

    ax = fig.add_subplot(gs[0, c])   # % detected
    for x, g, d, n in [(0, "MHR", r.det_MHR, r.n_MHR), (1, "MLR", r.det_MLR, r.n_MLR)]:
        ax.bar(x, d / n * 100, width=.55, color=FILL[g], edgecolor=EDGE[g], lw=1.2)
        ax.text(x, d / n * 100 + 4, f"{d}/{n}", ha="center", va="bottom", fontsize=FS_TICK)
    bracket(ax, 110, 4, f"Fisher p = {r.fisher_p:.2g}")
    ax.set_ylim(0, 135); ax.set_yticks([0, 50, 100]); style(ax)
    ax.set_title(name, fontsize=FS_NAME, pad=10)
    if c == 0: ax.set_ylabel("Detected (%)", fontsize=FS_LABEL)

    ax = fig.add_subplot(gs[1, c])   # PQN area, one dot per sample
    a, b = X.loc[i, mhr].values / 1e6, X.loc[i, mlr].values / 1e6
    bp = ax.boxplot([a, b], positions=[0, 1], widths=.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="k", lw=1.4))
    for box, g in zip(bp["boxes"], GC):
        box.set_facecolor(FILL[g]); box.set_edgecolor(EDGE[g])
    for x, arr, g in [(0, a, "MHR"), (1, b, "MLR")]:
        ax.scatter(x + rng.uniform(-.17, .17, len(arr)), arr, s=14, c=GC[g], edgecolors="k", linewidths=.25, zorder=3)
    top = max(a.max(), b.max())
    bracket(ax, top * 1.08, top * .03, f"Wilcoxon p = {r.wilcoxon_p:.2g}")
    ax.set_ylim(-top * .05, top * 1.24); style(ax)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.text(0, 1.015, "×10⁶", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_TICK)
    if c == 0: ax.set_ylabel("Normalized peak area", fontsize=FS_LABEL)

if SAVE:
    stem = OUT / "figB1_biliverdin_2298_9913_detection_boxplot"
    fig.savefig(stem.with_suffix(".svg"))                       # for Illustrator
    fig.savefig(stem.with_suffix(".png"), dpi=200)              # quick preview (opens as an image in VS Code)
    print("Saved to", OUT)

# %% Preview
plt.show()
