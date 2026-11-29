"""
Evaluation plots for the Sephora dissatisfaction project.

    from evaluation import evaluate
    from evaluation_plots import plot_calibration, plot_pr_auc_by_skin_type

1) Calibration: do predicted probabilities match what actually happened?
    plot_calibration({
        "Logistic regression": (y_test, lr_probs),
        "LightGBM":            (y_test, lgbm_probs),
    })

2) PR-AUC by skin type: does the model work equally well for every skin type?
    res_lr   = evaluate(y_test, lr_probs,   groups=test_df["skin_type"], model_name="Logistic regression")
    res_lgbm = evaluate(y_test, lgbm_probs, groups=test_df["skin_type"], model_name="LightGBM")
    plot_pr_auc_by_skin_type([res_lr, res_lgbm])
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Fixed color order: model 1 is always blue, model 2 always orange, and so on.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def _style(ax, grid_axis="both"):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, ax, title, subtitle):
    fig.patch.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)


def plot_calibration(models, n_bins=10, save=None):
    """
    Reliability plot. Reviews are grouped into n_bins by predicted probability
    (equal-sized bins); each point compares the average prediction in a bin
    with the share of reviews in that bin that were actually dissatisfied.
    Points on the dashed diagonal = well calibrated.

    models : dict  {model name: (y_true, y_prob)}  - best kept to 3 or fewer
    """
    fig, ax = plt.subplots(figsize=(6.5, 6))
    max_val = 0
    for i, (name, (y_true, y_prob)) in enumerate(models.items()):
        df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob, dtype=float)})
        df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
        cal = df.groupby("bin").agg(predicted=("p", "mean"), actual=("y", "mean"))
        max_val = max(max_val, cal.values.max())
        ax.plot(cal["predicted"], cal["actual"], color=COLORS[i % 8], linewidth=2,
                marker=MARKERS[i % 8], markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=name, zorder=3)

    lim = min(1.0, max_val * 1.15 + 0.02)
    ax.plot([0, lim], [0, lim], color=INK_2, linestyle="--", linewidth=1, zorder=2)
    ax.text(lim * 0.06, lim * 0.10, "perfect calibration", rotation=45, rotation_mode="anchor",
            ha="left", va="bottom", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    _style(ax)
    ax.set_xlabel("Average predicted chance of dissatisfaction", color=INK_2, fontsize=9)
    ax.set_ylabel("Actual share dissatisfied", color=INK_2, fontsize=9)
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    _title(fig, ax, "Calibration: do predicted probabilities match reality?",
           f"Each point is one of {n_bins} equal-sized groups of reviews. Above the line = model underestimates.")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def plot_pr_auc_by_skin_type(results, save=None):
    """
    Grouped bar chart of PR-AUC per skin type, one bar per model.
    A short black tick on each group marks its dissatisfied rate (what random guessing scores).
    Groups flagged reliable=False by evaluate() get hatched bars.

    results : list of evaluate() outputs, each run with groups=skin_type
    """
    missing = [r["model"] for r in results if "by_group" not in r]
    if missing:
        raise ValueError(f"Run evaluate(..., groups=skin_type) for: {missing}")

    order = results[0]["by_group"].sort_values("n", ascending=False)["group"].tolist()
    k = len(results)
    width = 0.8 / k
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(order) + 2), 5))
    any_unreliable = False
    for i, r in enumerate(results):
        g = r["by_group"].set_index("group").reindex(order)
        pos = x - 0.4 + width * (i + 0.5)
        for xp, (_, row) in zip(pos, g.iterrows()):
            unreliable = not bool(row["reliable"])
            any_unreliable |= unreliable
            ax.bar(xp, row["pr_auc"], width=width * 0.92, color=COLORS[i % 8],
                   hatch="///" if unreliable else None, edgecolor=SURFACE if not unreliable else INK_2,
                   linewidth=0.8, zorder=3)

    # baseline tick: the dissatisfied rate in each skin-type group
    base = results[0]["by_group"].set_index("group").reindex(order)
    for xi, rate in zip(x, base["dissatisfied_rate"]):
        ax.plot([xi - 0.42, xi + 0.42], [rate, rate], color=INK, linewidth=1.6, zorder=4)

    labels = [f"{g}\n(n={int(n):,})" for g, n in zip(order, base["n"])]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, min(1.0, max(r["by_group"]["pr_auc"].max() for r in results) * 1.2))
    _style(ax, grid_axis="y")
    ax.set_ylabel("PR-AUC (higher is better)", color=INK_2, fontsize=9)

    handles = [Patch(color=COLORS[i % 8], label=r["model"]) for i, r in enumerate(results)]
    handles.append(Line2D([0], [0], color=INK, linewidth=1.6, label="random-guess baseline"))
    if any_unreliable:
        handles.append(Patch(facecolor="white", edgecolor=INK_2, hatch="///", label="too few reviews to trust"))
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK,
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _title(fig, ax, "PR-AUC by skin type",
           "Does the model find dissatisfied reviewers equally well for every skin type?")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
