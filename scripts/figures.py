"""Figures for the README, drawn from tables that scripts/run_results.py computes.

Nothing here fits a model. Each function takes finished results and a path,
so the numbers in a figure are the numbers the script prints.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

# One colour per split in every figure, so a reader learns the pairing once.
COLOURS = {"random": "#257de0", "scaffold": "#f47230"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

MODEL_LABELS = {"mean": "mean baseline", "logP": "logP baseline"}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "axes.titlesize": 9.5,
        "axes.titlecolor": MUTED,
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.color": MUTED,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def _figure(width: float, height: float, title: str, subtitle: str, **subplots):
    """Return a figure and its axes with a two-line heading above the plot area."""
    fig, axes = plt.subplots(figsize=(width, height), layout="constrained", **subplots)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.66 / height))
    fig.text(0.012, 1 - 0.20 / height, title, fontsize=12, fontweight="bold", va="center")
    fig.text(0.012, 1 - 0.45 / height, subtitle, fontsize=9.5, color=MUTED, va="center")
    return fig, axes


def _save(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def _signed(value: float) -> str:
    """Format a signed number with a true minus sign."""
    return f"{value:+.2f}".replace("-", "\N{MINUS SIGN}")


def _barh(ax, row: float, value: float, colour: str, thickness: float = 11.0, radius: float = 3.0) -> None:
    """Draw a horizontal bar from zero, rounded at the data end and square at the baseline.

    Thickness and radius are in points. The layout must be final before this is
    called, because the geometry is converted from pixels to data units.
    """
    to_data = ax.transData.inverted().transform
    per_px_x, per_px_y = np.abs(to_data((1, 1)) - to_data((0, 0)))
    px = ax.figure.dpi / 72
    height, r = thickness * px * per_px_y, radius * px * per_px_x
    # The bar overshoots the baseline by two radii and is clipped back to it,
    # which leaves that end square.
    left = -2 * r if value >= 0 else value
    bar = FancyBboxPatch(
        (left, row - height / 2),
        abs(value) + 2 * r,
        height,
        boxstyle=f"round,pad=0,rounding_size={r}",
        mutation_aspect=per_px_y / per_px_x,
        facecolor=colour,
        edgecolor="none",
    )
    ax.add_patch(bar)
    bar.set_clip_path(Rectangle((min(0, value), row - height), abs(value), 2 * height, transform=ax.transData))


def _split_legend(ax, **kwargs) -> None:
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, color=colour, label=f"{split_name} split")
        for split_name, colour in COLOURS.items()
    ]
    ax.legend(handles=handles, **kwargs)


def model_comparison(fold_scores: dict[tuple[str, str], pd.DataFrame], path: Path) -> None:
    """Per-fold and mean RMSE of every estimator, random split against scaffold split.

    `fold_scores` maps (split, model) to the per-fold table from `evaluate.score_folds`.
    """
    names = list(dict.fromkeys(name for _, name in fold_scores))
    fig, ax = _figure(
        7.6,
        3.9,
        "The random forest keeps its lead on ring systems it has not seen",
        "RMSE on each cross-validation fold (small dots) and the mean of the five folds (large dots).",
    )
    for row, name in enumerate(names):
        for split_name, offset in (("random", -0.17), ("scaffold", 0.17)):
            folds = fold_scores[(split_name, name)]["rmse"]
            colour, at = COLOURS[split_name], row + offset
            ax.hlines(at, folds.min(), folds.max(), color=colour, linewidth=1, alpha=0.45)
            ax.scatter(folds, np.full(len(folds), at), s=20, color=colour, alpha=0.45, linewidths=0)
            ax.scatter(folds.mean(), at, s=75, color=colour, edgecolors="white", linewidths=1.5, zorder=3)
            ax.annotate(
                f"{folds.mean():.2f}", (folds.max(), at), xytext=(7, 0), textcoords="offset points", va="center"
            )
    ax.set_yticks(range(len(names)), [MODEL_LABELS.get(name, name) for name in names])
    ax.tick_params(axis="y", colors=INK)
    ax.set(xlim=(0, 3.3), ylim=(len(names) - 0.5, -0.5), xlabel="RMSE, log units (lower is better)")
    ax.grid(axis="x")
    _split_legend(ax, loc="lower right")
    _save(fig, path)


def learning_curve(curves: dict[str, pd.DataFrame], path: Path) -> None:
    """Mean RMSE over folds against training-set size, one curve per split."""
    fig, ax = _figure(
        7.6,
        4.0,
        "Both learning curves flatten, and the scaffold gap stays open",
        "Random forest, mean RMSE over five folds. Bars show the standard deviation over folds.",
    )
    for split_name, curve in curves.items():
        summary = curve.groupby("fraction").agg(n_train=("n_train", "mean"), rmse=("rmse", "mean"), sd=("rmse", "std"))
        colour = COLOURS[split_name]
        ax.errorbar(
            summary["n_train"],
            summary["rmse"],
            yerr=summary["sd"],
            color=colour,
            linewidth=2,
            elinewidth=1,
            capsize=3,
            marker="o",
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        last = summary.iloc[-1]
        ax.annotate(
            f"{last['rmse']:.2f}", (last["n_train"], last["rmse"]), xytext=(10, 0), textcoords="offset points", va="center"
        )
    ax.set(xlim=(0, 1000), ylim=(0.55, 1.15), xlabel="Training compounds", ylabel="RMSE, log units")
    ax.grid(axis="y")
    _split_legend(ax, loc="upper right")
    _save(fig, path)


def predicted_vs_measured(y: np.ndarray, predictions: dict[str, np.ndarray], path: Path) -> None:
    """Parity plot of out-of-fold predictions, one panel per split."""
    fig, axes = _figure(
        9.0,
        5.8,
        "Out-of-fold predictions against measured solubility",
        "Random forest. Every compound is predicted by a model that did not see it; the diagonal is perfect agreement.",
        ncols=2,
        sharex=True,
        sharey=True,
    )
    limits = (-12.5, 2.5)
    for ax, (split_name, pred) in zip(axes, predictions.items()):
        ax.scatter(y, pred, s=9, alpha=0.4, color=COLOURS[split_name], linewidths=0)
        ax.plot(limits, limits, color=MUTED, linewidth=1)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        ax.set_title(f"{split_name} split, RMSE {rmse:.2f}")
        ax.set_xlabel("Measured log S")
        # Equal axes and aspect: on a parity plot an unequal aspect ratio
        # makes the scatter look tighter about the diagonal than it is.
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.grid(True)
    axes[0].set_ylabel("Predicted log S")
    _save(fig, path)


def error_by_class(by_class: pd.DataFrame, path: Path) -> None:
    """RMSE and bias by chemical class, worst-predicted class first."""
    table = by_class.sort_values("rmse", ascending=False)
    fig, (left, right) = _figure(
        8.8,
        3.8,
        "Heteroaromatics are predicted worst; acyclic hydrocarbons come out too soluble",
        "Random forest, scaffold split, out-of-fold predictions. Compounds per class in brackets.",
        ncols=2,
        sharey=True,
        width_ratios=(1.2, 1),
    )
    left.set_yticks(range(len(table)), [f"{name} ({n})" for name, n in zip(table.index, table["n"])])
    left.tick_params(axis="y", colors=INK)
    left.set(xlim=(0, 1.25), ylim=(len(table) - 0.5, -0.5), title="RMSE, log units")
    right.set(xlim=(-0.45, 0.45), title="Bias, log units (positive: predicted too soluble)")
    for ax in (left, right):
        ax.grid(axis="x")
        ax.axvline(0, color=AXIS, linewidth=1)
    fig.canvas.draw()  # fixes the layout, which _barh needs
    for row, (rmse, bias) in enumerate(zip(table["rmse"], table["bias"])):
        _barh(left, row, rmse, COLOURS["scaffold"])
        left.annotate(f"{rmse:.2f}", (rmse, row), xytext=(5, 0), textcoords="offset points", va="center")
        _barh(right, row, bias, COLOURS["scaffold"])
        side = 1 if bias >= 0 else -1
        right.annotate(
            _signed(bias),
            (bias, row),
            xytext=(5 * side, 0),
            textcoords="offset points",
            va="center",
            ha="left" if side > 0 else "right",
        )
    _save(fig, path)


def bias_by_solubility(bias: pd.DataFrame, path: Path) -> None:
    """Mean signed error across the measured solubility range, one line per split.

    `bias` is indexed by log S interval, with a column `n` and one column per split.
    """
    bounds = [(f"{i.left:g}", f"{i.right:g}") for i in bias.index]
    labels = [f"{left} to {right}" for left, right in bounds]
    labels[0], labels[-1] = f"below {bounds[0][1]}", f"above {bounds[-1][0]}"
    labels = [label.replace("-", "\N{MINUS SIGN}") for label in labels]
    fig, ax = _figure(
        8.2,
        4.0,
        "The forest compresses the range: both extremes are pulled towards the middle",
        "Random forest, mean signed error (predicted \N{MINUS SIGN} measured) of out-of-fold predictions.",
    )
    x = np.arange(len(bias))
    for split_name, colour in COLOURS.items():
        error = bias[split_name].to_numpy()
        ax.plot(
            x,
            error,
            color=colour,
            linewidth=2,
            solid_capstyle="round",
            marker="o",
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        # Only the two ends are labelled; the axis carries the rest.
        ax.annotate(_signed(error[0]), (x[0], error[0]), xytext=(-9, 0), textcoords="offset points", va="center", ha="right")
        ax.annotate(_signed(error[-1]), (x[-1], error[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.text(len(bias) / 2 - 0.5, 1.2, "predicted too soluble", color=MUTED, ha="center", va="center")
    ax.text(len(bias) / 2 - 0.5, -1.2, "predicted too insoluble", color=MUTED, ha="center", va="center")
    ax.set_xticks(x, [f"{label}\n{n}" for label, n in zip(labels, bias["n"])])
    ax.set(
        xlim=(-0.9, len(bias) - 0.1),
        ylim=(-1.6, 1.6),
        xlabel="Measured log S (mol/L), with the number of compounds in each bin underneath",
        ylabel="Mean error, log units",
    )
    ax.grid(axis="y")
    _split_legend(ax, loc="upper right")
    _save(fig, path)


def descriptor_importance(importance: pd.DataFrame, path: Path, top: int = 6) -> None:
    """The descriptors whose shuffling raises held-out RMSE most.

    `importance` has one row per descriptor and a column `mean`.
    """
    shown = importance.sort_values("mean", ascending=False).head(top)
    fig, ax = _figure(
        7.6,
        3.2,
        "Calculated logP does most of the work",
        "Rise in held-out RMSE (log units) when one descriptor is shuffled. Random forest, scaffold split.",
    )
    ax.set_yticks(range(top), list(shown.index))
    ax.tick_params(axis="y", colors=INK)
    ax.set(
        xlim=(0, 1.7),
        ylim=(top - 0.5, -0.5),
        xlabel=f"Increase in RMSE, mean of five folds (top {top} of {len(importance)})",
    )
    ax.grid(axis="x")
    ax.axvline(0, color=AXIS, linewidth=1)
    fig.canvas.draw()  # fixes the layout, which _barh needs
    for row, value in enumerate(shown["mean"]):
        _barh(ax, row, value, COLOURS["scaffold"])
        ax.annotate(f"{value:.2f}", (value, row), xytext=(5, 0), textcoords="offset points", va="center")
    _save(fig, path)
