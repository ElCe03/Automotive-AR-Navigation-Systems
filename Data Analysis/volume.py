import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

EXCEL_PATH = "STRIDE_25_Runs_5_Models_normalized.xlsx"
df_long = pd.read_excel(EXCEL_PATH, sheet_name="Normalized_Long")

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

df_unique = df_long.drop_duplicates(subset=["MODEL", "RUN", "ID"]).copy()
df_mapped = df_long[df_long["ELEMENT"].isin(ALL_ELEMENTS)].copy()

u_counts = df_unique.groupby(["MODEL", "RUN"]).size().unstack()
p_counts = df_mapped.groupby(["MODEL", "RUN"]).size().unstack()

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.7,
})

MODELS = [
    ("ChatGPT", "ChatGPT-5.6\nLuna"),
    ("Claude",  "Claude\nOpus 5.5"),
    ("DeepSeek","DeepSeek\nV4-Pro"),
    ("Gemini",  "Gemini\n3.1 Pro"),
    ("Z.AI",    "GLM-5.3\n(Z.AI)")
]

def plot_fig4_volume_stability():
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)

    x = np.arange(len(MODELS))
    width = 0.38

    u_means, u_mins, u_maxs = [], [], []
    m_means, m_mins, m_maxs = [], [], []

    for key, _ in MODELS:
        u_means.append(u_counts.loc[key].mean())
        u_mins.append(u_counts.loc[key].min())
        u_maxs.append(u_counts.loc[key].max())
        m_means.append(p_counts.loc[key].mean())
        m_mins.append(p_counts.loc[key].min())
        m_maxs.append(p_counts.loc[key].max())

    u_means, u_mins, u_maxs = np.array(u_means), np.array(u_mins), np.array(u_maxs)
    m_means, m_mins, m_maxs = np.array(m_means), np.array(m_mins), np.array(m_maxs)

    ax.bar(
        x - width/2, u_means, width,
        label="Mean Unique Threats / Run",
        color="#1f4e78", edgecolor="#111111", linewidth=0.5, zorder=3
    )
    ax.bar(
        x + width/2, m_means, width,
        label="Mean Threat–Element Mappings",
        color="#5b9bd5", edgecolor="#111111", linewidth=0.5, zorder=3
    )

    for i in range(len(MODELS)):
        ax.plot([x[i] - width/2, x[i] - width/2], [u_mins[i], u_maxs[i]],
                color="#c00000", linewidth=1.1, zorder=4)
        ax.plot([x[i] + width/2, x[i] + width/2], [m_mins[i], m_maxs[i]],
                color="#d95f02", linewidth=1.1, zorder=4)

    ax.scatter(x - width/2, u_maxs, marker="^", s=16, color="#c00000",
               edgecolor="white", linewidth=0.3, zorder=5, label="Max / Run")
    ax.scatter(x - width/2, u_mins, marker="v", s=16, color="#800000",
               edgecolor="white", linewidth=0.3, zorder=5, label="Min / Run")

    ax.scatter(x + width/2, m_maxs, marker="^", s=16, color="#c00000",
               edgecolor="white", linewidth=0.3, zorder=5)
    ax.scatter(x + width/2, m_mins, marker="v", s=16, color="#800000",
               edgecolor="white", linewidth=0.3, zorder=5)

    ax.axhline(
        198, color="#444444", linestyle="--", linewidth=0.9,
        label="Medini Baseline (198)", zorder=2
    )

    for i in range(len(MODELS)):
        lbl_u = f"{int(u_means[i])}" if u_mins[i] == u_maxs[i] else f"{u_means[i]:.1f}\n[{int(u_mins[i])}–{int(u_maxs[i])}]"
        ax.text(
            x[i] - width/2 - 0.05, u_maxs[i] + 4, lbl_u,
            ha="center", va="bottom", fontsize=4.8, fontweight="bold", color="#1f4e78"
        )
        lbl_m = f"{int(m_means[i])}" if m_mins[i] == m_maxs[i] else f"{m_means[i]:.1f}\n[{int(m_mins[i])}–{int(m_maxs[i])}]"
        ax.text(
            x[i] + width/2 + 0.05, m_maxs[i] + 4, lbl_m,
            ha="center", va="bottom", fontsize=4.8, color="#2e5c8a"
        )

    ax.set_ylabel("Threats per Run", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=6.2)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, 275)
    ax.set_xlim(-0.55, len(MODELS) - 0.45)
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper right", ncol=2, fontsize=5.0, frameon=True,
              facecolor="white", framealpha=0.92, columnspacing=0.8)
    plt.tight_layout(pad=0.3)
    plt.savefig("fig_volume_stability.pdf", bbox_inches="tight")
    plt.savefig("fig_volume_stability.png", dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    plot_fig4_volume_stability()