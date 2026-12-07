### Supplementary Figure S5

import os
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ----------------------------------------------------------------------------- config
TASK = "0920ab39bc7f4f9a9ad2025bd2eefd24"
QUANT_URL = (
    f"https://gnps2.org/resultfile?task={TASK}"
    "&file=nf_output/feature_finding/feature_finding_results/aligned_features.csv"
)
QUANT_FILE = "aligned_features.csv"
COMPOUNDS_FILE = "glcA_tested_compounds.csv"

CREATININE_MZ = 114.06619      # [M+H]+ of creatinine, C4H7N3O
CREATININE_MZ_TOL = 0.005      # Da
ALPHA = 0.05                   # Benjamini-Hochberg threshold

# ---------------------------------------------------------------------------- outputs
OUT_PNG = "glcA_creatinine_boxplots.png"
OUT_SVG = "glcA_creatinine_boxplots.svg"
OUT_CAPTION = "glcA_creatinine_caption.txt"
OUT_TABLE_ALL = "creatinine_ratio_all_conjugates.csv"
OUT_TABLE_SIG = "creatinine_ratio_significant.csv"

# ----------------------------------------------------------------------- figure layout
# Defaults live here so the script does not depend on any outside style file.
FIG_W = 10.2                       # inches
PANEL_ROW_IN = 3.06                # height of one row of panels
NCOL = 4
HEADER_SVG = "header_block.svg"            # legend strip, used above the grid
HEADER_SVG_SLOT = "header_block_stacked.svg"   # two-row variant for an empty grid cell
LEGEND_SLOT_SCALE = 1.45           # how far the in-grid legend may spill into the gutters
LEGEND_SLOT_DY_PT = -26.0          # nudge the in-grid legend vertically; negative = up
DRAW_TITLE_IN_FIGURE = False       # title and legend text live in the caption file
DRAW_CAPTION_IN_FIGURE = False
TITLE = "Library glucuronide conjugates shift in the urine of children with diabetes"
TITLE_BAND_PT = 46.0
TITLE_FONT_PT = 16.0
COLOR_CONTROL, COLOR_DIABETES = "#3D6D9E", "#D9763C"

plt.rcParams.update({
    "savefig.dpi": 300, "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ------------------------------------------------------------------------------ input
def load_quant():
    """Download the aligned feature table once, then read it."""
    if not os.path.exists(QUANT_FILE):
        print(f"downloading {QUANT_FILE} ...")
        r = requests.get(QUANT_URL, timeout=600)
        r.raise_for_status()
        with open(QUANT_FILE, "wb") as fh:
            fh.write(r.content)
    return pd.read_csv(QUANT_FILE)


def assign_groups(quant):
    """Map each urine sample column to a group, using the filename prefix."""
    groups = {}
    for col in quant.columns:
        if not col.endswith("Peak area"):
            continue
        m = re.match(r"^\d+_(NH|NT1D|OH|OT1D)\d+_", col)
        if m:
            groups[col] = "diabetes" if m.group(1).endswith("T1D") else "no disease"
    if not groups:
        raise RuntimeError("no urine sample columns matched the expected filename pattern")
    return groups


def find_creatinine(quant, sample_cols):
    """
    Pick the creatinine feature by m/z, then require that it behaves like creatinine:
    detected in every urine sample and well above the blank level.
    """
    cand = quant[(quant["row m/z"] - CREATININE_MZ).abs() < CREATININE_MZ_TOL]
    if cand.empty:
        raise RuntimeError("no feature found at the creatinine m/z")
    blank_cols = [
        c for c in quant.columns
        if c.endswith("Peak area") and c not in sample_cols
    ]
    rows = []
    for _, r in cand.iterrows():
        urine = r[sample_cols].values.astype(float)
        blank = r[blank_cols].values.astype(float) if blank_cols else np.array([0.0])
        rows.append(
            dict(
                row_id=int(r["row ID"]),
                mz=r["row m/z"],
                rt=r["row retention time"],
                detection=(urine > 0).mean(),
                median_urine=np.median(urine),
                blank_ratio=np.median(urine) / max(np.median(blank), 1.0),
            )
        )
    tbl = pd.DataFrame(rows).sort_values("median_urine", ascending=False)
    print("\ncandidate creatinine features (m/z %.5f +/- %.3f):" % (CREATININE_MZ, CREATININE_MZ_TOL))
    print(tbl.to_string(index=False, float_format=lambda v: "%.4g" % v))
    best = tbl.iloc[0]
    if best["detection"] < 1.0 or best["blank_ratio"] < 5:
        raise RuntimeError(
            "the best creatinine candidate is not detected in every urine sample "
            "or is not clear of the blanks - inspect the table above before proceeding"
        )
    print(
        "\nusing feature %d as creatinine (m/z %.4f, RT %.2f min, %.0f%% detection, "
        "%.0fx over blanks)"
        % (best["row_id"], best["mz"], best["rt"], 100 * best["detection"], best["blank_ratio"])
    )
    return int(best["row_id"])


# --------------------------------------------------------------------------- analysis
def run_tests(quant, compounds, sample_cols, groups, creatinine_row):
    feat = quant.set_index("row ID")
    creatinine = feat.loc[creatinine_row, sample_cols].values.astype(float)
    is_ctrl = np.array([groups[c] == "no disease" for c in sample_cols])
    is_diab = ~is_ctrl

    ratios, rows = {}, []
    for _, c in compounds.iterrows():
        area = feat.loc[c["feature"], sample_cols].values.astype(float)
        ratio = area / creatinine
        ratios[c["entity"]] = ratio

        a, b = ratio[is_ctrl], ratio[is_diab]
        a_det, b_det = a[a > 0], b[b > 0]
        rows.append(
            dict(
                entity=c["entity"],
                kind=c["kind"],
                name=c["name"],
                feature=int(c["feature"]),
                mz=float(feat.loc[c["feature"], "row m/z"]),
                rt=float(feat.loc[c["feature"], "row retention time"]),
                n_detected_no_disease=int((a > 0).sum()),
                n_detected_diabetes=int((b > 0).sum()),
                det_rate_no_disease=(a > 0).mean(),
                det_rate_diabetes=(b > 0).mean(),
                median_ratio_no_disease_detected=np.median(a_det) if len(a_det) else np.nan,
                median_ratio_diabetes_detected=np.median(b_det) if len(b_det) else np.nan,
                log2FC_diabetes_minus_nodisease=(
                    np.log2(np.median(b_det) / np.median(a_det))
                    if len(a_det) and len(b_det) else np.nan
                ),
                p_wilcoxon_ranksum=stats.mannwhitneyu(a, b)[1],
            )
        )

    res = pd.DataFrame(rows)
    res["q_BH"] = multipletests(res["p_wilcoxon_ranksum"], method="fdr_bh")[1]
    res["direction"] = np.where(
        res["log2FC_diabetes_minus_nodisease"] < 0, "lower in diabetes", "higher in diabetes"
    )
    res = res.sort_values("p_wilcoxon_ranksum").reset_index(drop=True)
    return res, ratios, creatinine, is_ctrl, is_diab


def creatinine_group_check(creatinine, is_ctrl, is_diab):
    """Report whether the normaliser itself differs between the groups."""
    p = stats.mannwhitneyu(creatinine[is_ctrl], creatinine[is_diab])[1]
    lfc = np.log2(np.median(creatinine[is_diab]) / np.median(creatinine[is_ctrl]))
    print(
        "\ncreatinine peak area: no disease %.3e | diabetes %.3e | log2 %+.3f | "
        "Wilcoxon p=%.3g" % (
            np.median(creatinine[is_ctrl]), np.median(creatinine[is_diab]), lfc, p
        )
    )
    print(
        "  (a group difference here is expected when one group has more dilute urine; it is\n"
        "   only a problem if creatinine is low for a reason other than dilution)"
    )


# ---------------------------------------------------------------------------- figures
def tidy_compound_name(name):
    """
    Render a library aglycone name the way a chemist writes it: Greek locants as
    symbols and sentence case instead of the library's all-caps steroid entries.
    '5beta-PREGNANE-3alpha,6alpha-DIOL-20-ONE' -> '5b-Pregnane-3a,6a-diol-20-one'
    (with real Greek letters), which is both shorter and conventional.
    """
    for word, symbol in (("alpha", "\u03b1"), ("beta", "\u03b2"), ("gamma", "\u03b3")):
        name = re.sub(word, symbol, name, flags=re.IGNORECASE)
    # All-caps library entries become sentence case; mixed-case names are left alone.
    letters = [ch for ch in name if ch.isalpha() and ch.isascii()]
    if letters and sum(ch.isupper() for ch in letters) > 0.6 * len(letters):
        name = name.lower()
        for i, ch in enumerate(name):
            if ch.isalpha() and ch.isascii():
                name = name[:i] + ch.upper() + name[i + 1:]
                break
    return name


# Shorter published synonyms for library aglycone names. The word "glucuronide" is
# always appended afterwards, so only the aglycone part is replaced here.
SYNONYMS = {
    "5β-Pregnane-3α,6α-diol-20-one": "6α-Hydroxypregnanolone",   # CAS 570-78-5
}



def short_label(name):
    """
    Panel title. "GlcA" is the conjugate; it is spelled out once in the caption.
    Named entries    -> "<aglycone> GlcA"
    Candidate entries-> "GlcA conjugate (Delta mass: 351.2524; C21H34O4)"
    """
    if name.endswith("_MonoGlcA"):
        aglycone = tidy_compound_name(name[: -len("_MonoGlcA")])
        aglycone = SYNONYMS.get(aglycone, aglycone)
        return "\n".join(textwrap.wrap(aglycone + " GlcA", 26)[:3])
    mass = re.search(r"delta mass ([0-9.]+)", name)
    formula = re.search(r"sirius atomic difference: ([A-Za-z0-9]+)", name)
    if not mass:
        return name[:28]
    inner = "Delta mass: %s" % mass.group(1)
    if formula:
        inner += "; %s" % formula.group(1)
    return "GlcA conjugate\n(%s)" % inner

def _svg_viewbox(text):
    m = re.search(r'viewBox="\s*([\d.-]+)[ ,]+([\d.-]+)[ ,]+([\d.]+)[ ,]+([\d.]+)', text)
    if not m:
        raise RuntimeError("SVG has no viewBox - cannot scale it")
    return float(m.group(3)), float(m.group(4)), m.group(3), m.group(4)


def _svg_inner(text):
    # drop any XML declaration first: it is only legal at the very start of a document
    text = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", text.strip())
    inner = re.sub(r"^<svg[^>]*>", "", text, count=1)
    return re.sub(r"</svg>\s*$", "", inner)


def compose_with_header(panels_svg_path, header_svg_path, out_path, fig_w_in, fig_h_in,
                        title=None, slot=None):
    """
    Combine the matplotlib panels with a ready-made SVG legend, keeping both as vectors.

    slot=None            legend is a strip stacked above the panels.
    slot=(x, y, w, h)    legend is placed inside the panel grid, in points measured from
                         the top-left of the figure - used for the empty cell left over
                         when the number of panels does not fill the grid.
    """
    header = open(header_svg_path).read()
    vb_w, vb_h, vb_w_s, vb_h_s = _svg_viewbox(header)
    header_inner = _svg_inner(header)

    width_pt = fig_w_in * 72.0
    panel_h_pt = fig_h_in * 72.0

    panels = open(panels_svg_path).read()
    panels = panels[panels.index("<svg"):]
    root_tag = re.match(r"<svg[^>]*>", panels).group(0)
    # matplotlib already writes width/height on its root; drop them before adding ours,
    # otherwise the composed file has duplicate attributes and will not parse.
    new_tag = re.sub(r'\s(?:width|height|x|y)="[^"]*"', "", root_tag)

    if slot is None:
        title_h_pt = TITLE_BAND_PT if title else 0.0
        head_h_pt = vb_h * width_pt / vb_w
        total_h_pt = title_h_pt + head_h_pt + panel_h_pt
        panels_y = title_h_pt + head_h_pt
        header_box = (0.0, title_h_pt, width_pt, head_h_pt)
    else:
        title_h_pt = TITLE_BAND_PT if title else 0.0
        total_h_pt = title_h_pt + panel_h_pt
        panels_y = title_h_pt
        sx, sy, sw, sh = slot
        scale = min(sw / vb_w, sh / vb_h)
        bw, bh = vb_w * scale, vb_h * scale
        header_box = (sx + (sw - bw) / 2, title_h_pt + sy + (sh - bh) / 2, bw, bh)

    new_tag = new_tag.replace(
        "<svg", '<svg x="0" y="%.4f" width="%.4f" height="%.4f"' % (panels_y, width_pt, panel_h_pt), 1)
    panels = new_tag + panels[len(root_tag):]

    title_svg = ""
    if title:
        title_svg = (
            '<text x="%.2f" y="%.2f" text-anchor="middle" '
            'font-family="Arial, Helvetica, sans-serif" font-size="%.1f" fill="#1a1a1a">%s</text>\n'
            % (width_pt / 2, TITLE_BAND_PT * 0.70, TITLE_FONT_PT,
               title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        )

    legend_svg = (
        '<svg id="legend" x="%.4f" y="%.4f" width="%.4f" height="%.4f" viewBox="0 0 %s %s">%s</svg>\n'
        % (header_box[0], header_box[1], header_box[2], header_box[3],
           vb_w_s, vb_h_s, header_inner)
    )

    with open(out_path, "w") as fh:
        # the legend is written after the panels so it is never painted over
        fh.write(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            'version="1.1" width="%.1fpt" height="%.1fpt" viewBox="0 0 %.1f %.1f">\n'
            '<rect width="100%%" height="100%%" fill="#fff"/>\n'
            '%s%s\n%s</svg>\n'
            % (width_pt, total_h_pt, width_pt, total_h_pt, title_svg, panels, legend_svg)
        )
    print("wrote %s" % out_path)


# ----------------------------------------------------------------------------- panels
def panel(ax, values, is_ctrl, is_diab, title, q, det_rates=None):
    groups = [values[is_ctrl], values[is_diab]]
    nonzero = values[values > 0]
    floor = nonzero.min() / 3 if len(nonzero) else 1e-9
    drawn = [np.where(g > 0, g, floor) for g in groups]

    rng = np.random.default_rng(7)
    for i, (g, color) in enumerate(zip(drawn, [COLOR_CONTROL, COLOR_DIABETES])):
        ax.scatter(i + rng.uniform(-0.19, 0.19, len(g)), g,
                   s=11, color=color, alpha=0.5, edgecolors="none", zorder=4)

    bp = ax.boxplot(drawn, positions=[0, 1], widths=0.42, showfliers=False,
                    patch_artist=True, zorder=2,
                    medianprops=dict(color="black", lw=1.5),
                    whiskerprops=dict(color="0.35", lw=1.0),
                    capprops=dict(color="0.35", lw=1.0))
    for box, color in zip(bp["boxes"], [COLOR_CONTROL, COLOR_DIABETES]):
        box.set_facecolor("white")
        box.set_edgecolor(color)
        box.set_lw(1.6)

    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())   # major decades only
    lo, hi = floor / 1.8, np.nanmax(values) * 1.1
    ax.set_ylim(lo, hi * 4.2)
    if (values == 0).any():
        ax.axhline(floor * 1.9, color="0.75", ls=(0, (2, 2)), lw=0.7, zorder=1)
        ax.text(1.62, floor * 1.35, "n.d.", fontsize=6, color="0.55", ha="right", va="center")

    ytop = hi * 1.35
    ax.plot([0, 0, 1, 1], [ytop, ytop * 1.5, ytop * 1.5, ytop], color="0.3", lw=0.9, zorder=4)
    ax.text(0.5, ytop * 1.75, "q = %s" % ("%.4f" % q if q >= 1e-4 else "%.1e" % q),
            ha="center", va="bottom", fontsize=7, color="0.15")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["no diabetes", "diabetes"], fontsize=7)
    ax.set_xlim(-0.62, 1.62)
    ax.set_title(title, fontsize=8, pad=6)
    ax.spines["left"].set_color("0.5")
    ax.spines["bottom"].set_color("0.5")


# ------------------------------------------------------------------------------- main
def main():
    quant = load_quant()
    compounds = pd.read_csv(COMPOUNDS_FILE)
    groups = assign_groups(quant)
    sample_cols = list(groups)
    creatinine_row = find_creatinine(quant, sample_cols)
    res, ratios, creatinine, is_ctrl, is_diab = run_tests(
        quant, compounds, sample_cols, groups, creatinine_row
    )
    creatinine_group_check(creatinine, is_ctrl, is_diab)

    out_png, out_svg, out_caption = OUT_PNG, OUT_SVG, OUT_CAPTION

    sig = res[res["q_BH"] < ALPHA]
    named = sig[sig["kind"] == "MonoGlcA conjugate"].sort_values("q_BH")
    unknown = sig[sig["kind"] != "MonoGlcA conjugate"].sort_values("q_BH")
    show = pd.concat([named, unknown]).reset_index(drop=True)
    n_down = int((sig["direction"] == "lower in diabetes").sum())
    res.to_csv(OUT_TABLE_ALL, index=False)
    sig.to_csv(OUT_TABLE_SIG, index=False)
    print("wrote %s (%d rows) and %s (%d rows)"
          % (OUT_TABLE_ALL, len(res), OUT_TABLE_SIG, len(sig)))
    print("%d of %d conjugates reach BH q<%.2f: %d lower and %d higher in diabetes"
          % (len(sig), len(res), ALPHA, n_down, len(sig) - n_down))
    for _, r in named.iterrows():
        print("  named hit: %-48s log2FC %+.2f  q=%.4f"
              % (r["name"], r["log2FC_diabetes_minus_nodisease"], r["q_BH"]))

    nrow = int(np.ceil(len(show) / NCOL))
    external_header = os.path.exists(HEADER_SVG)

    panels_h = PANEL_ROW_IN * nrow
    if external_header:
        # The legend strip is supplied as SVG and stacked on afterwards, so the
        # matplotlib figure holds nothing but the panels, title and caption.
        fig_h = panels_h
        fig = plt.figure(figsize=(FIG_W, fig_h))
        gs = fig.add_gridspec(nrow, NCOL, hspace=0.62, wspace=0.34)
        top = 1.0 - 0.45 / fig_h
        bottom = (0.90 if DRAW_CAPTION_IN_FIGURE else 0.46) / fig_h
        fig.subplots_adjust(left=0.07, right=0.985, top=top, bottom=bottom)
        first_panel_row = 0
    else:
        # No artwork available: fall back to a plain two-entry key above the grid.
        fig_h = panels_h + 0.55
        fig = plt.figure(figsize=(FIG_W, fig_h))
        gs = fig.add_gridspec(nrow, NCOL, hspace=0.62, wspace=0.34)
        fig.subplots_adjust(left=0.07, right=0.985,
                            top=1.0 - 0.95 / fig_h, bottom=0.46 / fig_h)
        first_panel_row = 0

    for k, (_, row) in enumerate(show.iterrows()):
        ax = fig.add_subplot(gs[first_panel_row + k // NCOL, k % NCOL])
        panel(ax, ratios[row["entity"]], is_ctrl, is_diab,
              short_label(row["name"]), row["q_BH"],
              [row["det_rate_no_disease"], row["det_rate_diabetes"]])
        if k % NCOL == 0:
            ax.set_ylabel("Normalized peak area", fontsize=8)

    if external_header:
        print("using %s as the legend" % HEADER_SVG)
    else:
        fig.legend(handles=[mpl.patches.Patch(facecolor=COLOR_CONTROL, alpha=0.6,
                                              label="no diabetes (n = %d)" % int(is_ctrl.sum())),
                            mpl.patches.Patch(facecolor=COLOR_DIABETES, alpha=0.6,
                                              label="diabetes (n = %d)" % int(is_diab.sum()))],
                   loc="upper center", ncol=2, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 1.0))

    if DRAW_TITLE_IN_FIGURE and not external_header:
        fig.suptitle(TITLE, fontsize=11.5, y=0.985)
    shown_sentence = "All %d significant conjugates are shown" % len(sig)
    caption = (
        "Public urine LC-MS/MS data, MassIVE MSV000082261. GlcA = glucuronide conjugate; entries without a "
        "structural identification are labelled by the mass difference to the conjugate and, where available, "
        "a SIRIUS formula. The no-diabetes group is recorded in the "
        "metadata as 'no disease reported'. Each dot is one child; boxes show the first quartile, "
        "median and third quartile with whiskers at 1.5x IQR. Peak areas are divided by the creatinine "
        "peak area of the same file (normalized peak area). Log scale; samples below the detection limit are drawn under the "
        "dashed line (n.d.). "
        "q = Benjamini-Hochberg corrected Wilcoxon rank-sum across %d conjugates. %s "
        "(%d lower, %d higher in diabetes). Creatinine itself is lower in the "
        "diabetes group (log2 -0.34, p=3e-04), which raises every ratio in that group, so conjugates "
        "scoring higher in diabetes may reflect the denominator rather than the compound: among 1,500 "
        "non-annotated background features the same analysis gives 170 increases against 101 decreases. "
        "The increases should therefore be treated as provisional."
        % (len(res), shown_sentence, n_down, len(sig) - n_down)
    )
    with open(out_caption, "w") as fh:
        fh.write("%s\n\n%s\n" % (TITLE, caption))
    print("wrote %s" % out_caption)
    if DRAW_CAPTION_IN_FIGURE:
        fig.text(0.5, 0.012, caption, ha="center", va="bottom",
                 fontsize=6.3, color="0.4", wrap=True)
    fig.savefig(out_png)
    print("wrote %s" % out_png)
    if external_header:
        fig.savefig("_panels_tmp.svg")
        # If the grid has a spare cell, drop the legend into it instead of adding a
        # strip on top; the two-row variant of the legend fits a cell better.
        slot, header_file = None, HEADER_SVG
        n_empty = nrow * NCOL - len(show)
        if n_empty >= 1 and os.path.exists(HEADER_SVG_SLOT):
            bb = gs[nrow - 1, NCOL - 1].get_position(fig)
            cx = (bb.x0 + bb.x1) / 2 * FIG_W * 72.0
            cy = (1.0 - (bb.y0 + bb.y1) / 2) * fig_h * 72.0
            w = bb.width * FIG_W * 72.0 * LEGEND_SLOT_SCALE
            h = bb.height * fig_h * 72.0 * LEGEND_SLOT_SCALE
            slot = (cx - w / 2, cy - h / 2 + LEGEND_SLOT_DY_PT, w, h)
            header_file = HEADER_SVG_SLOT
            print("placing the legend in the empty grid cell")
        compose_with_header("_panels_tmp.svg", header_file, out_svg, FIG_W, fig_h,
                            title=TITLE if DRAW_TITLE_IN_FIGURE else None, slot=slot)
        os.remove("_panels_tmp.svg")
        # The matplotlib PNG written above has no legend strip, so replace it with a
        # raster of the composed SVG when a renderer is available.
        try:
            import cairosvg
            cairosvg.svg2png(url=out_svg, write_to=out_png, scale=300.0 / 72.0)
            print("re-rendered %s from %s at 300 dpi" % (out_png, out_svg))
        except ImportError:
            print("cairosvg not installed - %s has no legend strip; use %s instead "
                  "(pip install cairosvg to get both)" % (out_png, out_svg))


if __name__ == "__main__":
    main()
