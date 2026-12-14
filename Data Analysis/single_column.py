import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

EXCEL_PATH = "STRIDE_25_Runs_5_Models_normalized.xlsx"
df_long = pd.read_excel(EXCEL_PATH, sheet_name="Normalized_Long")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.6,
})

MODELS = [
    ("ChatGPT", "GPT-5.6\nLuna"),
    ("Claude",  "Claude\nOpus 5.5"),
    ("DeepSeek","DeepSeek\nV4-Pro"),
    ("Gemini",  "Gemini\n3.1 Pro"),
    ("Z.AI",    "GLM-5.3\n(Z.AI)")
]

COMPONENTS = [
    "V2X External Targets", "V2X Module", "Main ECU", "Cockpit ECU",
    "Cockpit sensors", "Dynamics ECU", "Dynamics Sensors",
    "AR Device Controller", "AR Output Device"
]
CONNECTORS = [
    "V2XT TO V2M", "V2XM TO V2XT", "V2X TO MECU", "MECU TO V2X",
    "CS TO CPECU", "CPECU TO CS", "CPECU TO MECU", "MECU TO CPECU",
    "DS TO DECU", "DECU TO DS", "DECU TO MECU", "MECU TO DECU",
    "MECU TO ARDC", "ARDC TO MECU", "ARDC TO AROD", "AROD TO ARDC"
]
ALL_ELEMENTS = COMPONENTS + CONNECTORS
STRIDE_CATS = [
    ("Spoofing", "S"), ("Tampering", "T"), ("Repudiation", "R"),
    ("Information Disclosure", "I"), ("Denial of Service", "D"),
    ("Elevation of Privilege", "E")
]

df_mapped = df_long[df_long["ELEMENT"].isin(ALL_ELEMENTS)].copy()
col_labels = [m[1] for m in MODELS] + ["Medini\nBaseline"]
n_rows, n_cols = len(ALL_ELEMENTS), len(col_labels)

counts = np.zeros((n_rows, n_cols), dtype=int)
text_grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]

for c_idx, (m_key, _) in enumerate(MODELS):
    sub_m = df_mapped[df_mapped["MODEL"] == m_key]
    for r_idx, elem in enumerate(ALL_ELEMENTS):
        present_cats = set(sub_m[sub_m["ELEMENT"] == elem]["CATEGORY"].dropna().unique())
        letters = "".join([short for full, short in STRIDE_CATS if full in present_cats])
        counts[r_idx, c_idx] = len(letters)
        text_grid[r_idx][c_idx] = letters if letters else "–"

for r_idx, elem in enumerate(ALL_ELEMENTS):
    counts[r_idx, -1] = 6 if elem in COMPONENTS else 3
    text_grid[r_idx][-1] = "STRIDE" if elem in COMPONENTS else "TID"

fig, ax = plt.subplots(figsize=(3.5, 4.25), dpi=300)
im = ax.imshow(counts, cmap="Blues", vmin=0, vmax=6, aspect="auto")

ax.set_yticks(np.arange(n_rows))
ax.set_yticklabels(ALL_ELEMENTS, fontsize=5.2)
for idx, tick in enumerate(ax.get_yticklabels()):
    if idx < len(COMPONENTS):
        tick.set_fontweight("bold")

ax.set_xticks(np.arange(n_cols))
ax.set_xticklabels(col_labels, fontsize=5.0, fontweight="bold")
ax.xaxis.tick_top()
ax.tick_params(axis="x", pad=1.5, length=2)
ax.tick_params(axis="y", pad=1.5, length=2)

ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.4)
ax.tick_params(which="minor", bottom=False, left=False, top=False)

for r in range(n_rows):
    for c in range(n_cols):
        val = counts[r, c]
        ax.text(c, r, text_grid[r][c], ha="center", va="center",
                color="white" if val >= 4 else "#111111", fontsize=4.6, fontweight="bold")

ax.axhline(len(COMPONENTS) - 0.5, color="#b22222", linewidth=1.1)

ax.text(-0.55, n_rows + 0.65, "Cov.:", ha="right", va="center",
        fontsize=5.2, fontweight="bold", color="#1f4e78")
for c in range(n_cols):
    cov_pct = (np.sum(counts[:, c] > 0) / n_rows) * 100
    ax.text(c, n_rows + 0.65, f"{cov_pct:.0f}%", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color="#1f4e78")

cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.024, pad=0.075, aspect=26)
cbar.set_label("STRIDE Categories Covered (0–6)", fontsize=5.2)
cbar.ax.tick_params(labelsize=4.8)

plt.subplots_adjust(left=0.33, right=0.99, top=0.91, bottom=0.09)
plt.savefig("fig_stride_heatmap_singlecol_v2.pdf", bbox_inches="tight")
plt.savefig("fig_stride_heatmap_singlecol_v2.png", dpi=300, bbox_inches="tight")
plt.close()