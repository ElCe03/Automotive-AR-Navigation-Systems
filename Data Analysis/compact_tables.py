import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

EXCEL_PATH = "STRIDE_25_Runs_5_Models_normalized.xlsx"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.7,
})

MODELS = [
    ("ChatGPT", "ChatGPT-5.6\nLuna", "ChatGPT-5.6 Luna"),
    ("Claude",  "Claude\nOpus 5.5",  "Claude Opus 5.5"),
    ("DeepSeek","DeepSeek\nV4-Pro",  "DeepSeek V4-Pro"),
    ("Gemini",  "Gemini\n3.1 Pro",   "Gemini 3.1 Pro"),
    ("Z.AI",    "GLM-5.3\n(Z.AI)",   "GLM-5.3-Flash (Z.AI)")
]

COMPONENTS = [
    "V2X External Targets",
    "V2X Module",
    "Main ECU",
    "Cockpit ECU",
    "Cockpit sensors",
    "Dynamics ECU",
    "Dynamics Sensors",
    "AR Device Controller",
    "AR Output Device"
]

CONNECTORS = [
    "V2XT TO V2M",
    "V2XM TO V2XT",
    "V2X TO MECU",
    "MECU TO V2X",
    "CS TO CPECU",
    "CPECU TO CS",
    "CPECU TO MECU",
    "MECU TO CPECU",
    "DS TO DECU",
    "DECU TO DS",
    "DECU TO MECU",
    "MECU TO DECU",
    "MECU TO ARDC",
    "ARDC TO MECU",
    "ARDC TO AROD",
    "AROD TO ARDC"
]

ALL_ELEMENTS = COMPONENTS + CONNECTORS
STRIDE_CATS = [
    ("Spoofing", "S"),
    ("Tampering", "T"),
    ("Repudiation", "R"),
    ("Information Disclosure", "I"),
    ("Denial of Service", "D"),
    ("Elevation of Privilege", "E")
]

df_long = pd.read_excel(EXCEL_PATH, sheet_name="Normalized_Long")
df_unique = df_long.drop_duplicates(subset=["MODEL", "RUN", "ID"]).copy()
df_mapped = df_long[df_long["ELEMENT"].isin(ALL_ELEMENTS)].copy()

def plot_fig5_heatmap_compact():
    col_labels = [m[1] for m in MODELS] + ["Medini\nAnalyze"]
    n_rows = len(ALL_ELEMENTS)
    n_cols = len(col_labels)

    counts = np.zeros((n_rows, n_cols), dtype=int)
    text_grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for c_idx, (m_key, _, _) in enumerate(MODELS):
        sub_m = df_mapped[df_mapped["MODEL"] == m_key]
        for r_idx, elem in enumerate(ALL_ELEMENTS):
            sub_e = sub_m[sub_m["ELEMENT"] == elem]
            present_cats = set(sub_e["CATEGORY"].dropna().unique())
            letters = "".join([short for full, short in STRIDE_CATS if full in present_cats])
            counts[r_idx, c_idx] = len(letters)
            text_grid[r_idx][c_idx] = letters if letters else "–"

    for r_idx, elem in enumerate(ALL_ELEMENTS):
        if elem in COMPONENTS:
            counts[r_idx, -1] = 6
            text_grid[r_idx][-1] = "STRIDE"
        else:
            counts[r_idx, -1] = 3
            text_grid[r_idx][-1] = "TID"

    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=300)
    im = ax.imshow(counts, cmap="Blues", vmin=0, vmax=6, aspect="auto")

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(ALL_ELEMENTS, fontsize=6.3)
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx < len(COMPONENTS):
            tick.set_fontweight("bold")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=6.5, fontweight="bold")
    ax.xaxis.tick_top()

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)

    for r in range(n_rows):
        for c in range(n_cols):
            val = counts[r, c]
            txt_color = "white" if val >= 4 else "#111111"
            ax.text(c, r, text_grid[r][c], ha="center", va="center",
                    color=txt_color, fontsize=6.0, fontweight="bold")

    ax.axhline(len(COMPONENTS) - 0.5, color="#b22222", linewidth=1.3)

    ax.text(n_cols - 0.42, 4.0, "COMPONENTS\n(9 nodes)",
            va="center", ha="left", fontsize=6.1, fontweight="bold", color="#1f4e78")
    ax.text(n_cols - 0.42, 16.5, "CONNECTORS\n(16 links)",
            va="center", ha="left", fontsize=6.1, fontweight="bold", color="#8b0000")

    ax.text(-0.55, n_rows + 0.6, "Element Cov.:", ha="right", va="center",
            fontsize=6.4, fontweight="bold", color="#1f4e78")
    for c in range(n_cols):
        cov_pct = (np.sum(counts[:, c] > 0) / n_rows) * 100
        ax.text(c, n_rows + 0.6, f"{cov_pct:.0f}%", ha="center", va="center",
                fontsize=6.4, fontweight="bold", color="#1f4e78")

    cbar_ax = fig.add_axes([0.89, 0.20, 0.015, 0.55])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("STRIDE Categories Covered (0–6)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.0)

    plt.subplots_adjust(left=0.23, right=0.77, top=0.89, bottom=0.06)
    plt.savefig("fig_stride_heatmap_compact.pdf", bbox_inches="tight")
    plt.savefig("fig_stride_heatmap_compact.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_fig6_distribution_singlecol():
    labels_y = [m[2] for m in MODELS] + ["Medini Baseline"]
    stride_order = [full for full, _ in STRIDE_CATS]

    stride_pct = np.zeros((len(labels_y), 6))
    asset_pct = np.zeros((len(labels_y), 2))

    for idx, (m_key, _, _) in enumerate(MODELS):
        unique_t = df_unique[df_unique["MODEL"] == m_key]
        total_u = len(unique_t)
        for s_idx, cat in enumerate(stride_order):
            stride_pct[idx, s_idx] = (np.sum(unique_t["CATEGORY"] == cat) / total_u) * 100

        sub_map = df_mapped[df_mapped["MODEL"] == m_key]
        comp_n = np.sum(sub_map["ELEMENT TYPE"] == "Component")
        conn_n = np.sum(sub_map["ELEMENT TYPE"] == "Connector")
        tot_map = comp_n + conn_n
        asset_pct[idx, 0] = (comp_n / tot_map) * 100
        asset_pct[idx, 1] = (conn_n / tot_map) * 100

    medini_counts = np.array([9, 57, 9, 57, 57, 9], dtype=float)
    stride_pct[-1, :] = (medini_counts / medini_counts.sum()) * 100
    asset_pct[-1, :] = [54 / 198 * 100, 144 / 198 * 100]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.5, 3.65), dpi=300,
        gridspec_kw={"hspace": 0.72}
    )

    y = np.arange(len(labels_y))
    stride_colors = ["#172d49", "#28588a", "#4884c1", "#7ab0d6", "#b4d3e8", "#e8eef5"]
    stride_short_labels = ["S", "T", "R", "I", "D", "E"]

    left = np.zeros(len(labels_y))
    for s_idx in range(6):
        vals = stride_pct[:, s_idx]
        ax1.barh(y, vals, left=left, height=0.64, color=stride_colors[s_idx],
                 edgecolor="#111111", linewidth=0.4, label=stride_short_labels[s_idx])
        for r_idx, v in enumerate(vals):
            if v >= 11.5:
                txt_col = "white" if s_idx <= 2 else "#111111"
                ax1.text(left[r_idx] + v/2, y[r_idx], f"{v:.0f}%",
                         ha="center", va="center", fontsize=5.6, fontweight="bold", color=txt_col)
        left += vals

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_y, fontsize=6.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.tick_params(axis="x", labelsize=6.0)
    ax1.set_xlabel("Share of Total Threats (%)", fontsize=6.3)
    ax1.set_title("(a) STRIDE Category Distribution", fontsize=7.2, fontweight="bold", pad=16)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=6,
               fontsize=5.6, frameon=False, handlelength=1.0, columnspacing=0.8)

    asset_colors = ["#2b70b0", "#eb7d31"]
    asset_labels = ["Components (9 nodes)", "Connectors (16 links)"]
    left2 = np.zeros(len(labels_y))
    for a_idx in range(2):
        vals = asset_pct[:, a_idx]
        ax2.barh(y, vals, left=left2, height=0.64, color=asset_colors[a_idx],
                 edgecolor="#111111", linewidth=0.4, label=asset_labels[a_idx])
        for r_idx, v in enumerate(vals):
            if v >= 10.0:
                ax2.text(left2[r_idx] + v/2, y[r_idx], f"{v:.1f}%",
                         ha="center", va="center", fontsize=5.8, fontweight="bold", color="white")
        left2 += vals

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_y, fontsize=6.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.tick_params(axis="x", labelsize=6.0)
    ax2.set_xlabel("Share of Mapped Assets (%)", fontsize=6.3)
    ax2.set_title("(b) Components vs. Connectors", fontsize=7.2, fontweight="bold", pad=16)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2,
               fontsize=5.6, frameon=False, handlelength=1.1, columnspacing=1.0)

    fig.subplots_adjust(left=0.31, right=0.98, top=0.90, bottom=0.09)
    plt.savefig("fig_stride_distribution_singlecol.pdf", bbox_inches="tight")
    plt.savefig("fig_stride_distribution_singlecol.png", dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    plot_fig5_heatmap_compact()
    plot_fig6_distribution_singlecol()