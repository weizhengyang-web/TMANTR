"""V12 Section 5 figure panels. Run from the repository root."""
import os
import colorsys
import h5py
import scipy.io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ROUTE_A = os.path.join(ROOT, "routeA_10seed")
FIG_ROOT = os.path.join(ROOT, "figures_routeA_10seed")
OUT_DIR = os.path.join(FIG_ROOT, "panels")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = ["Yale", "ORL", "GT", "Faces94", "COIL20", "COIL100_first20"]
DS_SHORT = ["Yale", "ORL", "GT", "Faces94", "COIL20", "COIL100"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 1.25,
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_exact(fig, name):
    # Do NOT use bbox_inches='tight' so exact fixed canvas geometry is preserved 100%!
    fig.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=600)
    fig.savefig(os.path.join(OUT_DIR, name + ".pdf"))
    plt.close(fig)


def distinct_colors(K):
    if K <= 7:
        base = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
        return np.array([matplotlib.colors.to_rgb(c) for c in base[:K]])
    rgb = []
    for i in range(K):
        h = (i * 0.61803398875) % 1.0
        s = 0.72 + 0.20 * (i % 2)
        v = 0.85 - 0.16 * ((i // 2) % 2)
        rgb.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(rgb)


def make_fig12_tsne_2x6():
    print("[Fig 12] Generating 12 individual t-SNE subfigures (2 rows x 6 cols)...")
    mat = scipy.io.loadmat(os.path.join(FIG_ROOT, "tsne_coords_routeA_cache.mat"))
    coords = mat["coords"][0, 0]

    BOX = 2.80
    PAD = 0.06
    YMAR = 0.52  # left margin on col 1 for crisp row label

    row_specs = [
        ("Zraw", "raw",    "Raw Pixels"),
        ("ZH",   "tmantr", r"TMANTR $G_{(2)}^{(N)}$"),
    ]

    for field, rtag, ylbl in row_specs:
        for di, (ds, short) in enumerate(zip(DATASETS, DS_SHORT)):
            sub = coords[ds][0, 0]
            Z = np.asarray(sub[field], dtype=float)
            y = np.asarray(sub["y"]).ravel()
            _, y_idx = np.unique(y, return_inverse=True)
            K = int(y_idx.max()) + 1
            cmap = distinct_colors(K)
            n = len(y)
            ms = 26 if n <= 200 else (15 if n <= 500 else (11 if n <= 800 else 8))

            left = YMAR if di == 0 else PAD
            W = left + BOX + PAD
            H = PAD + BOX + PAD

            fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([left / W, PAD / H, BOX / W, BOX / H])
            ax.scatter(Z[:, 0], Z[:, 1], s=ms, c=cmap[y_idx], alpha=0.88, edgecolors="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#000000")
                sp.set_linewidth(1.3)
            if di == 0:
                ax.set_ylabel(ylbl, fontsize=15.0, fontweight="bold", color="#000000", labelpad=8)

            save_exact(fig, f"fig12_{rtag}_{short}")


def make_fig13_graph_2x6():
    print("[Fig 13] Generating 12 individual Graph A vs S subfigures (2 rows x 6 cols)...")
    cmap = LinearSegmentedColormap.from_list(
        "tmantr_blues",
        [(0.00, "#FFFFFF"), (0.16, "#DCEEFB"), (0.58, "#2B7BC0"), (1.00, "#08245E")]
    )

    BOX = 2.80
    PAD = 0.06
    YMAR = 0.52     # left margin on col 1 for row label
    CB_GAP = 0.12
    CB_W = 0.20
    CB_RMAR = 0.72  # ticks + vertical label on col 6

    BOT_A = 0.44    # 1 line: IntraA = 0.xxx
    BOT_S = 0.72    # 2 lines: IntraS = 0.xxx \n d_eff/(n-1) = xx.x%

    for di, (ds, short) in enumerate(zip(DATASETS, DS_SHORT)):
        with h5py.File(os.path.join(ROUTE_A, ds, "winner_artifacts", "model_s1.mat"), "r") as f:
            A = np.asarray(f["A"], dtype=float).T
            S = np.asarray(f["S"], dtype=float).T
            y = np.asarray(f["truth"], dtype=int).ravel()
        ord_idx = np.argsort(y, kind="stable")
        Aord = A[np.ix_(ord_idx, ord_idx)]
        Sord = S[np.ix_(ord_idx, ord_idx)]
        n = Sord.shape[0]
        assert np.max(np.abs(np.diag(Sord))) == 0.0

        off = ~np.eye(n, dtype=bool)
        same = (y[:, None] == y[None, :]) & off
        intraA = float(A[same].sum() / A[off].sum())
        intraS = float(S[same].sum() / S[off].sum())
        eff_ratio = float((1.0 / np.mean(np.sum(S ** 2, axis=1))) / (n - 1))

        # Normalize both A and S consistently by clipping positive entries at the 99.2nd percentile
        a_pos = Aord[Aord > 0]
        pA = float(np.percentile(a_pos, 99.2)) if len(a_pos) else float(Aord.max())
        Adisp = np.clip(Aord, 0.0, pA) / max(pA, 1e-12)

        s_pos = Sord[Sord > 1e-9]
        pS = float(np.percentile(s_pos, 99.2)) if len(s_pos) else float(Sord.max())
        Sdisp = np.clip(Sord, 0.0, pS) / max(pS, 1e-12)

        left = YMAR if di == 0 else PAD
        right = (CB_GAP + CB_W + CB_RMAR) if di == 5 else PAD
        W = left + BOX + right

        # --- Row 1: Initial Graph A ---
        HA = BOT_A + BOX + PAD
        figA = plt.figure(figsize=(W, HA))
        axA = figA.add_axes([left / W, BOT_A / HA, BOX / W, BOX / HA])
        imA = axA.imshow(Adisp, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        axA.set_xticks([]); axA.set_yticks([])
        for sp in axA.spines.values():
            sp.set_color("#000000"); sp.set_linewidth(1.3)
        axA.set_xlabel(f"IntraA = {intraA:.3f}", fontsize=13.5, fontweight="bold", color="#000000", labelpad=5)
        if di == 0:
            axA.set_ylabel("Initial Graph A", fontsize=14.5, fontweight="bold", color="#000000", labelpad=8)
        if di == 5:
            caxA = figA.add_axes([(left + BOX + CB_GAP) / W, BOT_A / HA, CB_W / W, BOX / HA])
            cbA = figA.colorbar(imA, cax=caxA)
            cbA.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            cbA.ax.tick_params(labelsize=11.5, colors="#000000", width=0.9, length=3.5)
            cbA.outline.set_edgecolor("#000000"); cbA.outline.set_linewidth(1.0)
            cbA.set_label("Normalized Edge Weight", fontsize=12.0, fontweight="bold", color="#000000", labelpad=6)
        save_exact(figA, f"fig13_A_{short}")

        # --- Row 2: Task Graph S (diag=0) ---
        HS = BOT_S + BOX + PAD
        figS = plt.figure(figsize=(W, HS))
        axS = figS.add_axes([left / W, BOT_S / HS, BOX / W, BOX / HS])
        imS = axS.imshow(Sdisp, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        axS.set_xticks([]); axS.set_yticks([])
        for sp in axS.spines.values():
            sp.set_color("#000000"); sp.set_linewidth(1.3)
        axS.set_xlabel(f"IntraS = {intraS:.3f}\n$d_{{\\mathrm{{eff}}}}/(n-1)$ = {eff_ratio*100:.1f}%",
                       fontsize=13.0, fontweight="bold", color="#000000", labelpad=5)
        if di == 0:
            axS.set_ylabel("Task Graph S (diag=0)", fontsize=14.0, fontweight="bold", color="#000000", labelpad=8)
        if di == 5:
            caxS = figS.add_axes([(left + BOX + CB_GAP) / W, BOT_S / HS, CB_W / W, BOX / HS])
            cbS = figS.colorbar(imS, cax=caxS)
            cbS.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            cbS.ax.tick_params(labelsize=11.5, colors="#000000", width=0.9, length=3.5)
            cbS.outline.set_edgecolor("#000000"); cbS.outline.set_linewidth(1.0)
            cbS.set_label("Normalized Edge Weight", fontsize=12.0, fontweight="bold", color="#000000", labelpad=6)
        save_exact(figS, f"fig13_S_{short}")


if __name__ == "__main__":
    make_fig12_tsne_2x6()
    make_fig13_graph_2x6()
    print("Done! Generated 24 individual 2x6 subfigures for Figs. 12 and 13.")
