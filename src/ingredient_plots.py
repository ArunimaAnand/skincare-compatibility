"""
Ingredient exploration plots for the Sephora dissatisfaction project.

Usage in a notebook:
    from ingredient_plots import plot_top_ingredients, plot_ingredient_counts, plot_missing_by_category
    plot_top_ingredients(skincare)        # skincare needs an `ingredient_list` column
    plot_ingredient_counts(skincare)
    plot_missing_by_category(skincare)
"""

from collections import Counter

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)
    fig.patch.set_facecolor(SURFACE)


def plot_top_ingredients(products, n=20, save=None):
    """Horizontal bar: share of skincare products containing each of the n most common ingredients."""
    has = products[products["ingredient_list"].apply(len) > 0]
    counts = Counter(t for lst in has["ingredient_list"] for t in lst).most_common(n)
    names = [c[0] for c in counts][::-1]
    pct = [100 * c[1] / len(has) for c in counts][::-1]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    bars = ax.barh(names, pct, color=BLUE, height=0.65)
    for b, v in zip(bars, pct):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.0f}%",
                va="center", fontsize=8.5, color=INK_2)
    _style(ax)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of skincare products with an ingredient list", color=INK_2, fontsize=9)
    _title(fig, ax, f"Top {n} ingredients in skincare products",
           f"Based on {len(has):,} products. Very common ingredients get low TF-IDF weight.")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def plot_ingredient_counts(products, save=None):
    """Histogram: number of ingredients per product."""
    counts = products["ingredient_list"].apply(len)
    counts = counts[counts > 0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(counts.clip(upper=120), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    med = counts.median()
    ax.axvline(med, color=INK, linewidth=1.2, linestyle="--")
    ax.text(med + 2, ax.get_ylim()[1] * 0.92, f"median {med:.0f}", fontsize=9, color=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("Ingredients per product (values above 120 grouped at 120)", color=INK_2, fontsize=9)
    ax.set_ylabel("Products", color=INK_2, fontsize=9)
    _title(fig, ax, "How many ingredients does a skincare product list?",
           f"{len(counts):,} products. Kits combine several products' lists, creating the long tail.")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def plot_missing_by_category(products, category_col="secondary_category", min_products=30, save=None):
    """Horizontal bar: % of products with no usable ingredient list, by category."""
    df = products.assign(missing=products["ingredient_list"].apply(len).eq(0))
    g = df.groupby(category_col)["missing"].agg(["mean", "size"])
    g = g[g["size"] >= min_products].sort_values("mean")
    overall = 100 * df["missing"].mean()

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(g) + 1.6))
    bars = ax.barh(g.index, 100 * g["mean"], color=BLUE, height=0.6)
    for b, m, s in zip(bars, g["mean"], g["size"]):
        ax.text(100 * m + 0.6, b.get_y() + b.get_height() / 2, f"{100*m:.1f}%  (n={int(s)})",
                va="center", fontsize=8.5, color=INK_2)
    _style(ax)
    ax.set_xlim(0, 100 * g["mean"].max() * 1.3)
    ax.set_xlabel("% of products with no usable ingredient list", color=INK_2, fontsize=9)
    _title(fig, ax, "Where ingredient lists are missing",
           f"Overall {overall:.1f}% missing. Skincare categories with at least {min_products} products.")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
