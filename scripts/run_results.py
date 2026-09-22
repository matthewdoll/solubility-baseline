"""Full results: random and scaffold splits, learning curve, error analysis.

Run with: uv run python scripts/run_results.py
Writes figures to results/ and prints every table that appears in the README.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from solubility_baseline import analysis, data, evaluate, features, models, splits

RESULTS = Path(__file__).resolve().parents[1] / "results"


def estimators() -> dict:
    return {
        "mean": models.mean_baseline(),
        "logP": models.logp_baseline(),
        "ridge": models.ridge(),
        "random forest": models.random_forest(),
    }


def main() -> None:
    df = data.load()
    X = features.featurise(df["smiles"])
    y = df["log_solubility"].to_numpy()
    RESULTS.mkdir(exist_ok=True)

    split_sets = {
        "random": evaluate.random_splits(len(y)),
        "scaffold": splits.scaffold_splits(df["smiles"]),
    }

    tables = {}
    predictions = {}
    for split_name, split in split_sets.items():
        scores = {}
        for name, model in estimators().items():
            pred = evaluate.cross_val_predict(model, X, y, split)
            predictions[(split_name, name)] = pred
            scores[name] = evaluate.score_folds(y, pred, split)
        scores["ESOL (Delaney, in-sample)"] = evaluate.score_folds(
            y, df["esol_prediction"].to_numpy(), split
        )
        tables[split_name] = evaluate.summarise(scores)

    # Compounds sharing a SMILES cannot be told apart by any graph descriptor,
    # so their disagreement is a floor on achievable error.
    spread = df.groupby("smiles")["log_solubility"].agg(["count", "min", "max"])
    spread = spread[spread["count"] > 1]
    gaps = spread["max"] - spread["min"]
    print(f"n = {len(y)} compounds, 5-fold CV, seed = {models.SEED}")
    print(
        f"{len(gaps)} SMILES strings occur more than once; their measured values differ "
        f"by {gaps.mean():.2f} log units on average and by {gaps.max():.2f} at most."
    )
    print(f"measured log S ranges from {y.min():.2f} to {y.max():.2f}")
    for split_name, table in tables.items():
        print(f"\n--- {split_name} split ---")
        print(table.round(3).to_string())

    print("\n--- RMSE penalty from the scaffold split ---")
    penalty = tables["scaffold"][["rmse"]].join(
        tables["random"][["rmse"]], lsuffix="_scaffold", rsuffix="_random"
    )
    penalty["delta"] = penalty["rmse_scaffold"] - penalty["rmse_random"]
    print(penalty.round(3).to_string())

    line = models.logp_baseline().fit(X, y)["line"]
    print(f"\nlogP baseline fitted on all data: log S = {line.coef_[0]:.3f} logP + {line.intercept_:.3f}")

    print("\n--- Random forest error by chemical class, scaffold split ---")
    by_class = analysis.errors_by_class(df["smiles"], y, predictions[("scaffold", "random forest")])
    print(by_class.round(3).to_string())

    groups = analysis.scaffold_group_ids(df["smiles"])
    curves = {
        "random": analysis.learning_curve(models.random_forest(), X, y, split_sets["random"]),
        "scaffold": analysis.learning_curve(
            models.random_forest(), X, y, split_sets["scaffold"], groups=groups
        ),
    }
    print("\n--- Learning curve, random forest (mean RMSE over folds) ---")
    for split_name, curve in curves.items():
        summary = curve.groupby("fraction").agg(n_train=("n_train", "mean"), rmse=("rmse", "mean"))
        print(f"\n{split_name} split")
        print(summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for split_name, curve in curves.items():
        summary = curve.groupby("fraction").agg(
            n_train=("n_train", "mean"), rmse=("rmse", "mean"), sd=("rmse", "std")
        )
        ax.errorbar(summary["n_train"], summary["rmse"], yerr=summary["sd"], marker="o", capsize=3, label=f"{split_name} split")
    ax.set_xlabel("training compounds")
    ax.set_ylabel("RMSE / log units")
    ax.set_title("Random forest learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curve.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharex=True, sharey=True)
    limits = (-12.5, 2.5)
    for ax, split_name in zip(axes, ["random", "scaffold"]):
        pred = predictions[(split_name, "random forest")]
        ax.scatter(y, pred, s=8, alpha=0.4)
        ax.plot(limits, limits, color="black", linewidth=0.8)
        ax.set_title(f"{split_name} split, RMSE {evaluate.rmse(y, pred):.2f}")
        ax.set_xlabel("measured log S")
        # Equal axes and aspect: on a parity plot an unequal aspect ratio
        # makes the scatter look tighter about the diagonal than it is.
        ax.set(xlim=limits, ylim=limits, aspect="equal")
    axes[0].set_ylabel("predicted log S")
    fig.tight_layout()
    fig.savefig(RESULTS / "predicted_vs_measured.png", dpi=150)
    print(f"\nFigures written to {RESULTS}")


if __name__ == "__main__":
    main()
