"""V12 Section 5 figure panels. Run from the repository root."""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from decimal import Decimal, ROUND_HALF_UP


def fmt_dec(v, places=1):
    q = Decimal("1." + "0" * places) if places > 0 else Decimal("1")
    return str(Decimal(f"{float(v):.12f}").quantize(q, rounding=ROUND_HALF_UP))

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ROUTE_A = os.path.join(ROOT, "routeA_10seed")
STAT_DIR = os.path.join(ROOT, "final_summary_routeA_10seed")
FIG_ROOT = os.path.join(ROOT, "figures_routeA_10seed")
OUT_DIR = os.path.join(FIG_ROOT, "panels")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = ["Yale", "ORL", "GT", "Faces94", "COIL20", "COIL100_first20"]
DS_SHORT = ["Yale", "ORL", "GT", "Faces94", "COIL20", "COIL100"]
METHODS = ["K-means", "NMF", "GNMF", "NTR-MU", "GNTR-MU", "HGNTR-MU", "AGRNTR", "R-CDC", "N-DSC", "TMANTR"]
BASE_METHODS = METHODS[:-1]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 1.15,
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def style_axes(ax, tick_size=13.5, grid_axis="both"):
    ax.tick_params(axis="both", which="major", labelsize=tick_size, colors="#000000", length=4.5, width=1.0, pad=4)
    ax.tick_params(axis="both", which="minor", colors="#000000", length=2.5, width=0.7)
    for sp in ax.spines.values():
        sp.set_color("#000000")
        sp.set_linewidth(1.15)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, color="#888888", alpha=0.40)
        ax.set_axisbelow(True)


def load_comp():
    comp = {}
    with open(os.path.join(STAT_DIR, "comparison_10seed_all.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            comp[(r["Metric"], r["Method"], r["Dataset"])] = (float(r["Mean"]), float(r["SD"]))
    return comp


# ============================================================================
# Fig. 6: Zero-tuning robustness (6 datasets ONLY — NO '6-Dataset Avg', NO rounded legend)
# ============================================================================
def make_fig6(comp):
    print("[Fig 6] Zero-tuning robustness (6 datasets, no Avg)...")
    nD = len(DATASETS)
    best_m, best_s, best_name = [], [], []
    def_m, def_s = [], []
    tun_m, tun_s = [], []

    for ds in DATASETS:
        cands = [(comp[("ACC", m, ds)][0], comp[("ACC", m, ds)][1], m) for m in BASE_METHODS]
        mx, sd, nm = max(cands, key=lambda t: t[0])
        best_m.append(mx); best_s.append(sd); best_name.append(nm)

        drows = list(csv.DictReader(open(os.path.join(ROUTE_A, ds, "default_global_10seed.csv"), encoding="utf-8")))
        dvals = [float(r["ACC"]) for r in drows]
        def_m.append(float(np.mean(dvals))); def_s.append(float(np.std(dvals, ddof=1)))

        tm, ts = comp[("ACC", "TMANTR", ds)]
        tun_m.append(tm); tun_s.append(ts)

    y1, e1 = np.array(best_m), np.array(best_s)
    y2, e2 = np.array(def_m),  np.array(def_s)
    y3, e3 = np.array(tun_m),  np.array(tun_s)

    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    x = np.arange(nD)
    w = 0.26

    ax.bar(x - w, y1, width=w, color="#3A6EA5", edgecolor="#000000", linewidth=0.6, label="Best Tuned Baseline")
    ax.bar(x,     y2, width=w, color="#E68A1E", edgecolor="#000000", linewidth=0.6, label="TMANTR (Zero-Tuning Global Default)")
    ax.bar(x + w, y3, width=w, color="#C92A2A", edgecolor="#000000", linewidth=0.6, label="TMANTR (Tuned)")

    kw_err = dict(fmt="none", ecolor="#000000", elinewidth=1.15, capsize=3.2, capthick=1.0, zorder=5)
    ax.errorbar(x - w, y1, yerr=e1, **kw_err)
    ax.errorbar(x,     y2, yerr=e2, **kw_err)
    ax.errorbar(x + w, y3, yerr=e3, **kw_err)

    for i in range(nD):
        for off, yv, ev, is_bold in [(-w, y1[i], e1[i], False), (0.0, y2[i], e2[i], True), (w, y3[i], e3[i], True)]:
            ax.text(x[i] + off, yv + ev + 1.3, fmt_dec(yv, 1), ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold" if is_bold else "normal", color="#000000")
        ax.text(x[i] - w, 3.5, best_name[i], rotation=90, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#FFFFFF")

    ax.set_xticks(x)
    ax.set_xticklabels(DS_SHORT, fontsize=12.5, fontweight="bold", color="#000000")
    ax.set_ylim(0, 118)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_ylabel("10-Seed Clustering ACC (%)", fontsize=13.5, fontweight="bold", color="#000000")
    style_axes(ax, tick_size=12.0, grid_axis="y")
    ax.legend(loc="upper center", ncol=3, fontsize=10.5, frameon=True, fancybox=False,
              facecolor="white", edgecolor="#333333", framealpha=0.98,
              columnspacing=1.4, handletextpad=0.5)
    save_fig(fig, "fig6_zero_tuning")


# ============================================================================
# Fig. 7: ACC vs Log-Runtime (6 individual subfigures, legend INSIDE each subfigure!)
# ============================================================================
def make_fig7(comp):
    print("[Fig 7] Accuracy vs runtime (6 individual subfigures with in-panel legend)...")
    cols = [
        "#555555", "#7F4F24", "#1B8A3D", "#4EA3D1",
        "#1E5FA8", "#7B3FA0", "#E08214", "#008B8B",
        "#C23B75", "#CC1E1E"
    ]
    mrks = ["o", "s", "^", "v", "D", ">", "<", "H", "+", "*"]

    # Carefully tuned per-dataset (ylim_override, legend_loc, callout_dx_mult, callout_dy, ha, va)
    # so the compact 2-col legend NEVER touches a single data point!
    cfg_map = {
        "Yale":            ((34.5, 54.5), "lower left",  1.15,  1.5, "center", "bottom"),
        "ORL":             ((51.0, 88.5), "lower left",  0.76,  0.0, "right", "center"),
        "GT":              ((53.0, 80.5), "lower left",  0.74,  0.0, "right", "center"),
        "Faces94":         ((64.5, 101.5),"lower left",  0.72,  0.0, "right", "center"),
        "COIL20":          ((45.0, 89.5), "lower left",  0.74,  0.0, "right", "center"),
        "COIL100_first20": ((45.0, 101.5),"lower left",  0.72,  0.0, "right", "center"),
    }

    for ds, short in zip(DATASETS, DS_SHORT):
        secs = [comp[("Sec", m, ds)][0] for m in METHODS]
        accs = [comp[("ACC", m, ds)][0] for m in METHODS]
        ylims, lgd_loc, xm, dy, ha, va = cfg_map[ds]

        fig, ax = plt.subplots(figsize=(4.65, 3.85))
        handles = []
        for mi, m in enumerate(METHODS):
            is_tm = (m == "TMANTR")
            if mrks[mi] == "+":
                ax.scatter(secs[mi], accs[mi], marker="+", s=105, color=cols[mi], linewidths=2.2, zorder=4)
                h = Line2D([0], [0], marker="+", color="w", markeredgecolor=cols[mi], markersize=7.5, markeredgewidth=1.8, label=m)
            elif is_tm:
                ax.scatter(secs[mi], accs[mi], marker="*", s=240, facecolor=cols[mi], edgecolor="#000000", linewidths=1.0, zorder=6)
                h = Line2D([0], [0], marker="*", color="w", markerfacecolor=cols[mi], markeredgecolor="#000000", markersize=10.5, markeredgewidth=0.9, label=m)
            else:
                ax.scatter(secs[mi], accs[mi], marker=mrks[mi], s=72, facecolor=cols[mi], edgecolor="#000000", linewidths=0.8, zorder=4)
                h = Line2D([0], [0], marker=mrks[mi], color="w", markerfacecolor=cols[mi], markeredgecolor="#000000", markersize=6.5, markeredgewidth=0.75, label=m)
            handles.append(h)

        # Plain bold text callout (NO rounded box!)
        ax.text(secs[-1] * xm, accs[-1] + dy, f"TMANTR ({fmt_dec(accs[-1], 1)}%)",
                ha=ha, va=va, fontsize=11.5, fontweight="bold", color="#B81414", zorder=7)

        ax.set_xscale("log")
        ax.set_xlim(min(secs) * 0.42, max(secs) * 2.2)
        ax.set_ylim(*ylims)
        ax.set_xlabel("Mean Runtime per Run (s, log scale)", fontsize=13.5, fontweight="bold", color="#000000")
        ax.set_ylabel("10-Seed Mean ACC (%)", fontsize=13.5, fontweight="bold", color="#000000")
        style_axes(ax, tick_size=12.5, grid_axis="both")

        # Compact square-corner legend inside each panel
        leg = ax.legend(handles=handles, loc=lgd_loc, ncol=2, fontsize=8.3,
                        frameon=True, fancybox=False, facecolor="white", edgecolor="#555555",
                        framealpha=0.92, handletextpad=0.25, columnspacing=0.7, borderpad=0.3, labelspacing=0.22)
        for txt in leg.get_texts():
            if txt.get_text() == "TMANTR":
                txt.set_fontweight("bold")
        save_fig(fig, f"fig7_{short}")


# ============================================================================
# Fig. 8: 10-Seed TR Rank Sensitivity (6 subfigures, PLAIN span text inside, NO rounded boxes!)
# ============================================================================
def make_fig8():
    print("[Fig 8] TR rank sensitivity (plain span text inside, square legend)...")
    c1 = "#1A5AA8"
    c2 = "#D94E1F"

    layout_cfg = {
        "Yale":            ("lower right", "upper right", (45.2, 53.0)),
        "ORL":             ("lower right", "upper left",  (78.8, 87.6)),
        "GT":              ("lower right", "upper left",  (73.4, 80.2)),
        "Faces94":         ("lower right", "upper left",  (95.9, 99.6)),
        "COIL20":          ("lower right", "upper left",  (81.6, 88.2)),
        "COIL100_first20": ("lower left",  "upper right", (90.5, 99.6)),
    }

    for ds, short in zip(DATASETS, DS_SHORT):
        rows = list(csv.DictReader(open(os.path.join(ROUTE_A, ds, "rank_10seed_summary.csv"), encoding="utf-8")))
        bc = json.load(open(os.path.join(ROUTE_A, ds, "best_config.json"), encoding="utf-8"))
        sel_str = "[" + " ".join(str(int(v)) for v in bc["config"]["r"]) + "]"

        orients = []
        for r in rows:
            if r["Orientation"] not in orients:
                orients.append(r["Orientation"])
        o1, o2 = orients[0], orients[1]

        def get_series(ori):
            sub = [r for r in rows if r["Orientation"] == ori]
            sub.sort(key=lambda r: int(float(r["InternalRank"])))
            return (
                np.array([int(float(r["InternalRank"])) for r in sub]),
                np.array([float(r["ACC_mean"]) for r in sub]),
                np.array([float(r["ACC_std"]) for r in sub]),
                [r["R"].strip() for r in sub],
            )

        x1, m1, s1, rs1 = get_series(o1)
        x2, m2, s2, rs2 = get_series(o2)
        span = float(np.max(np.concatenate([m1, m2])) - np.min(np.concatenate([m1, m2])))

        fig, ax = plt.subplots(figsize=(4.4, 3.65))
        ax.fill_between(x1, m1 - s1, m1 + s1, color=c1, alpha=0.17, edgecolor="none")
        ax.plot(x1, m1, "-o", color=c1, linewidth=2.1, markersize=6.8, markerfacecolor=c1,
                markeredgecolor="#000000", markeredgewidth=0.6,
                label=f"End-rank {o1.replace('->', '→')}", zorder=4)

        ax.fill_between(x2, m2 - s2, m2 + s2, color=c2, alpha=0.17, edgecolor="none")
        ax.plot(x2, m2, "-s", color=c2, linewidth=2.1, markersize=6.5, markerfacecolor=c2,
                markeredgecolor="#000000", markeredgewidth=0.6,
                label=f"End-rank {o2.replace('->', '→')}", zorder=4)

        for xv, yv, rstr in list(zip(x1, m1, rs1)) + list(zip(x2, m2, rs2)):
            if rstr == sel_str:
                ax.plot(xv, yv, "*", markersize=15.5, markerfacecolor="#FFD01A",
                        markeredgecolor="#000000", markeredgewidth=1.0,
                        label=f"Selected {sel_str}", zorder=6)
                break

        lgd_loc, span_loc, y_lims = layout_cfg[ds]
        ax.set_xticks([2, 3, 4, 5, 8])
        ax.set_xlim(1.6, 8.4)
        ax.set_ylim(*y_lims)
        ax.set_xlabel("Internal TR Rank $r$", fontsize=14.0, fontweight="bold", color="#000000")
        ax.set_ylabel("Clustering ACC (%)", fontsize=14.0, fontweight="bold", color="#000000")
        style_axes(ax, tick_size=13.0, grid_axis="both")

        # Plain text inside plot (NO rounded white box!)
        if span_loc == "upper left":
            sx, sy, sha, sva = 0.04, 0.95, "left", "top"
        else:
            sx, sy, sha, sva = 0.96, 0.95, "right", "top"
        ax.text(sx, sy, f"span = {fmt_dec(span, 2)}%", transform=ax.transAxes,
                ha=sha, va=sva, fontsize=12.5, fontweight="bold", color="#000000", zorder=7)

        ax.legend(loc=lgd_loc, fontsize=10.5, frameon=True, fancybox=False, facecolor="white",
                  edgecolor="#444444", framealpha=0.94, handlelength=1.8, borderpad=0.35)
        save_fig(fig, f"fig8_{short}")


# ============================================================================
# New Fig. 9 (old Fig. 10): Ablation Variants A-G (6 subfigures, NO legend, NO boxes)
# ============================================================================
def make_fig9_ablation():
    print("[Fig 9] Ablation A-G (6 individual subfigures, no legend)...")
    variants = ["A", "B", "C", "D", "E", "F", "G"]
    cols = ["#C92A2A", "#2B6CB0", "#3898B8", "#2F855A", "#70A842", "#D98A1C", "#784FA8"]

    for ds, short in zip(DATASETS, DS_SHORT):
        srows = {r["Variant"]: r for r in csv.DictReader(open(os.path.join(ROUTE_A, ds, "ablation_AG_10seed_summary.csv"), encoding="utf-8"))}
        with open(os.path.join(STAT_DIR, "statistical_tests_summary.json"), encoding="utf-8") as f:
            tests = json.load(f)["wilcoxon"]["ablation"]["tests"][ds]
        prows = {"A-" + v: entry["p"] for v, entry in tests.items()}

        means = np.array([float(srows[v]["ACC_mean"]) for v in variants])
        sds   = np.array([float(srows[v]["ACC_std"]) for v in variants])
        pvals = [1.0] + [prows[f"A-{v}"] for v in variants[1:]]

        fig, ax = plt.subplots(figsize=(4.55, 3.6))
        x = np.arange(1, 8)
        ax.bar(x, means, width=0.62, color=cols, edgecolor="#000000", linewidth=0.75, alpha=0.92, zorder=3)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#000000", elinewidth=1.25, capsize=3.8, capthick=1.1, zorder=5)
        ax.axhline(means[0], color="#A61414", linestyle="--", linewidth=1.25, zorder=4)

        y_hi = float(np.max(means + sds))
        y_lo = float(np.min(means - sds))
        span = max(8.0, y_hi - y_lo)
        y_top = min(107.0, y_hi + 0.30 * span)
        y_bot = max(0.0, y_lo - 0.16 * span)
        ax.set_ylim(y_bot, y_top)

        yspan = y_top - y_bot
        for i, v in enumerate(variants):
            sig = ""
            if i > 0 and means[i] < means[0]:
                if pvals[i] < 0.01: sig = "**"
                elif pvals[i] < 0.05: sig = "*"
            lbl = f"{fmt_dec(means[i], 1)}{sig}"
            ytxt = means[i] + sds[i] + 0.025 * yspan
            if i > 0 and ytxt <= means[0] + 0.018 * yspan and ytxt >= means[0] - 0.095 * yspan:
                ytxt = means[0] + 0.022 * yspan
            if ds in ("ORL", "GT") and i in (3, 4, 5, 6):
                base_y = max(means[i] + sds[i], means[0])
                ytxt = base_y + (0.024 if i % 2 == 1 else 0.092) * yspan
            ax.text(x[i], ytxt, lbl, ha="center", va="bottom",
                    fontsize=9.6, fontweight="bold" if (i == 0 or sig) else "normal",
                    color="#B01010" if sig else "#000000", zorder=7)

        ax.set_xticks(x)
        ax.set_xticklabels(variants, fontsize=13.5, fontweight="bold", color="#000000")
        ax.set_xlabel("Ablation Variant", fontsize=14.0, fontweight="bold", color="#000000")
        ax.set_ylabel("10-Seed ACC (%)", fontsize=14.0, fontweight="bold", color="#000000")
        style_axes(ax, tick_size=13.0, grid_axis="y")
        save_fig(fig, f"fig9_{short}")


# ============================================================================
# New Fig. 10 (old Fig. 11): Full Joint Objective Convergence (legend INSIDE each subfigure, NO rounded box!)
# ============================================================================
def make_fig10_convergence():
    print("[Fig 10] Joint objective convergence (6 subfigures with in-panel legend, no rounded box)...")
    c_obj = "#124B8A"
    c_rec = "#D95F02"

    for ds, short in zip(DATASETS, DS_SHORT):
        art_dir = os.path.join(ROUTE_A, ds, "winner_artifacts")
        j_list, r_list = [], []
        iters = None
        for s in range(1, 11):
            rows = list(csv.DictReader(open(os.path.join(art_dir, f"history_s{s}.csv"), encoding="utf-8")))
            it = np.array([float(r["Iteration"]) for r in rows])
            J = np.array([float(r["Objective"]) for r in rows])
            Rec = np.array([float(r["Reconstruction"]) for r in rows])
            if iters is None:
                iters = it
            j_list.append(J / J[0])
            r_list.append(Rec / J[0])
            if s == 1:
                j0_s1, jt_s1, max_dj_s1 = J[0], J[-1], float(np.max(np.diff(J)))

        Jmat = np.vstack(j_list)
        Rmat = np.vstack(r_list)
        Jm, Js = Jmat.mean(axis=0), Jmat.std(axis=0, ddof=1)
        Rm, Rs = Rmat.mean(axis=0), Rmat.std(axis=0, ddof=1)

        fig, ax = plt.subplots(figsize=(4.45, 3.6))
        ax.fill_between(iters, Jm - Js, Jm + Js, color=c_obj, alpha=0.20, edgecolor="none")
        p1, = ax.plot(iters, Jm, "-", color=c_obj, linewidth=2.3, label=r"Total objective $J^{(t)}/J^{(0)}$", zorder=4)
        ax.fill_between(iters, Rm - Rs, Rm + Rs, color=c_rec, alpha=0.18, edgecolor="none")
        p2, = ax.plot(iters, Rm, "--", color=c_rec, linewidth=2.0, label=r"Recon. term $e_t/(2J^{(0)})$", zorder=5)

        # Plain crisp text in upper-right (NO rounded box!)
        txt = f"$J^{{(0)}}$ = {j0_s1:.2e}\n$J^{{(T)}}$ = {jt_s1:.2e}\n$\\max\\,\\Delta J$ = {max_dj_s1:.2e}"
        ax.text(0.96, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=10.8, fontweight="bold", color="#000000", zorder=7)

        # Square-corner legend placed neatly below text in open middle-right whitespace!
        ax.legend(handles=[p1, p2], loc="center right", bbox_to_anchor=(0.98, 0.56),
                  fontsize=9.8, frameon=True, fancybox=False, facecolor="white",
                  edgecolor="#444444", framealpha=0.92, borderpad=0.32, handlelength=1.8)

        ax.set_xlim(0, float(iters[-1]))
        ax.set_ylim(0.0, 1.06)
        ax.set_xlabel("Outer Iteration $t$", fontsize=14.0, fontweight="bold", color="#000000")
        ax.set_ylabel("Normalized Objective (Mean ± SD)", fontsize=13.0, fontweight="bold", color="#000000")
        style_axes(ax, tick_size=13.0, grid_axis="both")
        save_fig(fig, f"fig10_{short}")


# ============================================================================
# New Fig. 11 (old Fig. 12): Stopping Diagnostics (plain max constr. text inside, NO rounded box!)
# ============================================================================
def make_fig11_stopping():
    print("[Fig 11] Convergence stopping diagnostics (plain text inside, high contrast)...")
    c_rel = "#085A34"
    c_chg = "#A81414"

    for ds, short in zip(DATASETS, DS_SHORT):
        art_dir = os.path.join(ROUTE_A, ds, "winner_artifacts")
        rel_list, chg_list = [], []
        max_cons = 0.0
        for s in range(1, 11):
            rows = list(csv.DictReader(open(os.path.join(art_dir, f"history_s{s}.csv"), encoding="utf-8")))
            J = np.array([float(r["Objective"]) for r in rows])
            rel = np.abs(np.diff(J)) / np.maximum(np.abs(J[:-1]), 1.0)
            chg = np.array([float(r["LabelChanges"]) for r in rows[1:]])
            max_cons = max(max_cons, max(float(r["Constraint"]) for r in rows))
            rel_list.append(rel)
            chg_list.append(chg)

        rel_med = np.median(np.vstack(rel_list), axis=0)
        chg_mean = np.mean(np.vstack(chg_list), axis=0)
        it = np.arange(1, len(rel_med) + 1)

        fig, ax1 = plt.subplots(figsize=(4.65, 3.6))
        ax2 = ax1.twinx()

        ax2.bar(it, chg_mean, width=0.85, color=c_chg, alpha=0.58, edgecolor="#7A0B0B", linewidth=0.35, zorder=2)
        ax1.semilogy(it, np.maximum(rel_med, 1e-12), "-", color=c_rel, linewidth=2.2, zorder=5)
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)

        ax1.set_xlim(1, len(it))
        ax1.set_ylim(1e-6, 1.2)
        ax1.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
        ax1.set_xlabel("Outer Iteration $t$", fontsize=14.0, fontweight="bold", color="#000000")
        ax1.set_ylabel(r"Median Relative Change $r_J^{(t)}$", fontsize=13.0, fontweight="bold", color=c_rel)
        ax1.tick_params(axis="x", labelsize=13.0, colors="#000000", direction="in", length=4.5, width=1.0)
        ax1.tick_params(axis="y", which="major", labelsize=12.5, colors=c_rel, direction="in", length=4.5, width=1.0)
        ax1.tick_params(axis="y", which="minor", colors=c_rel, direction="in", length=2.5, width=0.7)
        ax1.spines["left"].set_color(c_rel); ax1.spines["left"].set_linewidth(1.25)
        ax1.spines["top"].set_color("#000000"); ax1.spines["top"].set_linewidth(1.15)
        ax1.spines["bottom"].set_color("#000000"); ax1.spines["bottom"].set_linewidth(1.15)
        ax1.spines["right"].set_visible(False)
        ax1.grid(True, linestyle="--", linewidth=0.6, color="#888888", alpha=0.40)

        ymax_r = max(5, int(np.ceil(float(np.max(chg_mean)) * 1.28)))
        ax2.set_ylim(0, ymax_r)
        ax2.set_ylabel(r"Mean Label Changes $|\Delta Y^{(t)}|$", fontsize=13.0, fontweight="bold", color=c_chg)
        ax2.tick_params(axis="y", labelsize=12.5, colors=c_chg, direction="in", length=4.5, width=1.0)
        ax2.spines["right"].set_color(c_chg); ax2.spines["right"].set_linewidth(1.25)
        ax2.spines["top"].set_visible(False); ax2.spines["bottom"].set_visible(False); ax2.spines["left"].set_visible(False)

        # Plain text inside plot (NO rounded box!)
        ax1.text(0.95, 0.94, f"max constr. = {max_cons:.1e}", transform=ax1.transAxes,
                 ha="right", va="top", fontsize=11.5, fontweight="bold", color="#000000", zorder=8)

        save_fig(fig, f"fig11_{short}")


# ============================================================================
# New Figs. 12 & 13 (old Figs. 13 & 14): t-SNE Raw Pixels vs Learned G_{(2)}^{(N)}
# ============================================================================
def make_fig14_friedman():
    print("[Fig 14] Friedman ranks & Nemenyi CD (3 subfigures, plain text inside, no boxes)...")
    st = json.load(open(os.path.join(STAT_DIR, "statistical_tests_summary.json"), encoding="utf-8"))
    methods = st["methods"]

    for mName in ["ACC", "NMI", "ARI"]:
        info = st["friedman"][mName]
        ranks = [float(info["avg_ranks"][m]) for m in methods]
        order = np.argsort(ranks)
        r_sorted = [ranks[i] for i in order]
        m_sorted = [methods[i] for i in order]
        y_pos = np.arange(len(methods))

        fig, ax = plt.subplots(figsize=(4.6, 4.1))
        for k, (meth, rk) in enumerate(zip(m_sorted, r_sorted)):
            is_tm = (meth == "TMANTR")
            col = "#CC221E" if is_tm else "#2A669E"
            ax.barh(y_pos[k], rk, height=0.62, color=col, edgecolor="#000000", linewidth=0.7, alpha=0.92, zorder=3)
            ax.text(rk + 0.16, y_pos[k], f"{rk:.2f}", va="center", ha="left",
                    fontsize=12.0, fontweight="bold" if is_tm else "normal", color="#000000", zorder=5)

        cd_line = r_sorted[0] + float(info["cd_05"])
        ax.axvline(cd_line, color="#000000", linestyle="--", linewidth=1.45, zorder=4)

        # Plain crisp black text inside plot (NO rounded boxes!)
        ax.text(cd_line + 0.22, 0.35, f"TMANTR + CD\n({cd_line:.2f})",
                ha="left", va="top", fontsize=11.0, fontweight="bold", color="#000000", zorder=7)

        stat_txt = f"$\\chi_F^2$ = {info['chi2_f']:.2f}\n$p_{{\\mathrm{{Holm}}}}$ = {info['p_holm']:.5f}"
        ax.text(cd_line + 0.22, 2.35, stat_txt,
                ha="left", va="top", fontsize=10.8, fontweight="bold", color="#000000", zorder=7)

        ax.invert_yaxis()
        ax.set_yticks(y_pos)
        ax.set_yticklabels(m_sorted, fontsize=12.5, fontweight="bold", color="#000000")
        ax.set_xlim(0, 11.4)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("Average Friedman Rank (lower is better)", fontsize=13.0, fontweight="bold", color="#000000")
        style_axes(ax, tick_size=12.5, grid_axis="x")
        save_fig(fig, f"fig14_{mName}")


def main():
    import argparse
    global ROUTE_A, STAT_DIR, OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--published',action='store_true',help='Redraw numeric panels without training')
    args = parser.parse_args()
    if args.published:
        root = os.path.join(os.path.dirname(ROOT),'published')
        ROUTE_A = os.path.join(root,'routeA_10seed')
        STAT_DIR = os.path.join(root,'final_summary_routeA_10seed')
        OUT_DIR = os.path.join(ROOT,'published_panels')
        os.makedirs(OUT_DIR,exist_ok=True)
    comp = load_comp()
    make_fig6(comp)
    make_fig7(comp)
    make_fig8()
    make_fig9_ablation()
    make_fig10_convergence()
    make_fig11_stopping()
    from plot_figs12_13_2x6 import make_fig12_tsne_2x6, make_fig13_graph_2x6
    if not args.published:
        make_fig12_tsne_2x6()
        make_fig13_graph_2x6()
    make_fig14_friedman()
    files = sorted(f for f in os.listdir(OUT_DIR) if f.endswith(".png"))
    print(f"Done! Generated {len(files)} PNG (+PDF) subfigures in {OUT_DIR}")


if __name__ == "__main__":
    main()
