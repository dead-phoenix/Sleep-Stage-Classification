import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import EPOCH_COL, LABEL_COL, STAGES

STAGE_Y = {"W": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}


def plot_same_stage_probability(p: pd.Series, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    ax.plot(p.index, p.values, marker="o", ms=3)
    ax.set(xlabel="gap between epochs (x 30 s)", ylabel="P(same stage)", title="Same-stage probability vs gap (ordering check)")
    return ax


def plot_correlation_heatmap(corr: pd.DataFrame, title: str, ax=None):
    ax = ax or plt.subplots(figsize=(8, 8))[1]
    im = ax.imshow(corr.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, label="|corr|")
    return ax


def plot_vif_table(vif: pd.Series, ax=None):
    ax = ax or plt.subplots(figsize=(7, max(3, 0.25 * len(vif))))[1]
    vif.sort_values().plot.barh(ax=ax)
    ax.axvline(10, color="red", ls="--", lw=1)
    ax.set(xlabel="VIF (red line = 10)", title="VIF of the retained features")
    return ax


def plot_confusion(cm: pd.DataFrame, title: str, ax=None):
    ax = ax or plt.subplots(figsize=(5, 4.5))[1]
    ax.imshow(cm.to_numpy(), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns); ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm.iat[i, j]:.2f}", ha="center", va="center", color="white" if cm.iat[i, j] > 0.5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title=title)
    return ax


def plot_hypnograms(rec: pd.DataFrame, preds: dict, title: str):
    """rec: one recording sorted by epoch with the true label; preds: {name: label array}."""
    fig, axes = plt.subplots(1 + len(preds), 1, figsize=(12, 1.8 * (1 + len(preds))), sharex=True)
    t = rec[EPOCH_COL].to_numpy() * 0.5 / 60
    series = {"true": rec[LABEL_COL].to_numpy(), **preds}
    for ax, (name, y) in zip(axes, series.items()):
        ax.step(t, [STAGE_Y[s] for s in y], where="post", lw=1)
        ax.set_yticks(list(STAGE_Y.values()), list(STAGE_Y.keys())); ax.set_ylabel(name)
    axes[-1].set_xlabel("hours")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_transition_pair(learned: pd.DataFrame, empirical: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, m, t in zip(axes, (learned, empirical), ("CRF learned transition scores A", "Empirical log P(next | current)")):
        im = ax.imshow(m.to_numpy(), cmap="coolwarm", vmin=-np.abs(m.to_numpy()).max(), vmax=np.abs(m.to_numpy()).max())
        ax.set_xticks(range(5), m.columns); ax.set_yticks(range(5), m.index); ax.set_title(t)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{m.iat[i, j]:.1f}", ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_network(model, crf_derived=("N3Share", "SleepEff", "REMLatency", "Fragmentation", "CRFConf")):
    """Fixed layout; green = derived from the CRF hypnogram, blue = from literature / referral assumptions."""
    pos = {"Age": (0, 2), "Condition": (3, 2), "N3Share": (0, 0), "SleepEff": (1.5, 0.6), "REMLatency": (4.5, 0.6),
           "Fragmentation": (3, 0), "CRFConf": (3, -1.2)}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a, b in model.edges():
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", color="gray", shrinkA=22, shrinkB=22, lw=1.5))
    for n, (x, y) in pos.items():
        ax.text(x, y, n, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="#cfe8cf" if n in crf_derived else "#cfdcf2", ec="k"))
    ax.set_xlim(-1, 5.6); ax.set_ylim(-1.8, 2.6); ax.axis("off")
    ax.set_title("Network: green = derived from decoded hypnogram, blue = literature / referral assumption")
    return fig
