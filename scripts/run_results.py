"""Full results: random and scaffold splits, learning curve, error analysis.

Run with: uv run python scripts/run_results.py
Prints every table that appears in the README and writes its figures to results/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import figures
from solubility_baseline import analysis, data, evaluate, features, models, splits

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Edges of the measured log S bins in the bias table. The tails are merged
# because few compounds sit there.
BIN_EDGES = [-12, -8, -7, -6, -5, -4, -3, -2, -1, 0, 2]


def estimators() -> dict:
    return {
        "mean": models.mean_baseline(),
        "logP": models.logp_baseline(),
        "ridge": models.ridge(),
        "random forest": models.random_forest(),
    }


def descriptor_importance(X: pd.DataFrame, y: np.ndarray, split: list[evaluate.Split]) -> pd.DataFrame:
    """Permutation importance of each descriptor for the random forest.

    The forest is fitted on each training fold and the importance measured on
    the matching test fold, as the rise in RMSE when one column is shuffled.
    """
    per_fold = []
    for train, test in split:
        fitted = models.random_forest().fit(X.iloc[train], y[train])
        result = permutation_importance(
            fitted,
            X.iloc[test],
            y[test],
            scoring="neg_root_mean_squared_error",
            n_repeats=5,
            random_state=models.SEED,
        )
        per_fold.append(result.importances_mean)
    table = pd.DataFrame(per_fold, columns=X.columns)
    summary = pd.DataFrame({"mean": table.mean(), "sd": table.std(ddof=1)})
    return summary.sort_values("mean", ascending=False)


def main() -> None:
    df = data.load()
    scaffolds = [splits.murcko_scaffold(s) for s in df["smiles"]]
    X = features.featurise(df["smiles"])
    y = df["log_solubility"].to_numpy()
    RESULTS.mkdir(exist_ok=True)

    split_sets = {
        "random": evaluate.random_splits(len(y)),
        "scaffold": splits.scaffold_splits(df["smiles"]),
    }

    tables = {}
    predictions = {}
    fold_scores = {}
    for split_name, split in split_sets.items():
        scores = {}
        for name, model in estimators().items():
            pred = evaluate.cross_val_predict(model, X, y, split)
            predictions[(split_name, name)] = pred
            scores[name] = fold_scores[(split_name, name)] = evaluate.score_folds(y, pred, split)
        scores["ESOL (Delaney, in-sample)"] = evaluate.score_folds(
            y, df["esol_prediction"].to_numpy(), split
        )
        tables[split_name] = evaluate.summarise(scores)
    rf = {split_name: predictions[(split_name, "random forest")] for split_name in split_sets}

    # Compounds sharing a structure cannot be told apart by any graph
    # descriptor, so their disagreement is a floor on achievable error. They
    # are matched on canonical SMILES, because the file writes some of them
    # two different ways.
    canonical = df["smiles"].map(features.canonical_smiles)
    by_structure = df.groupby(canonical)
    spread = by_structure["log_solubility"].agg(["count", "min", "max"])
    spread = spread[spread["count"] > 1]
    gaps = spread["max"] - spread["min"]
    same_string = by_structure["smiles"].nunique()[spread.index] == 1
    print(f"n = {len(y)} compounds, 5-fold CV, seed = {models.SEED}")
    print(
        f"{len(gaps)} structures occur more than once, {same_string.sum()} of them as identical "
        f"SMILES strings; their measured values differ by {gaps.mean():.2f} log units on average "
        f"and by {gaps.max():.2f} at most."
    )
    # The scaffold split keeps such a pair in one fold. The random split need not.
    fold = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(split_sets["random"]):
        fold[test] = i
    separated = (pd.Series(fold).groupby(canonical).transform("nunique") > 1).to_numpy()
    print(
        f"the random split puts {separated.sum() // 2} of these pairs in different folds; random "
        f"forest RMSE is {evaluate.rmse(y[separated], rf['random'][separated]):.3f} on those "
        f"{separated.sum()} compounds and {evaluate.rmse(y[~separated], rf['random'][~separated]):.3f} on the rest."
    )
    print(f"measured log S ranges from {y.min():.2f} to {y.max():.2f}")

    # Strongly correlated descriptors are kept rather than pruned, so the
    # README names them.
    corr = X.corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    print("\n--- Descriptor pairs with |r| above 0.85 ---")
    print(upper[upper.abs() > 0.85].round(2).to_string())

    for split_name, table in tables.items():
        print(f"\n--- {split_name} split ---")
        print(table.round(3).to_string())

    print("\n--- Scaffold fold composition ---")
    composition = pd.DataFrame(
        [
            {
                "fold": i,
                "n": len(test),
                "scaffolds": len({scaffolds[j] for j in test}),
                "mean_logS": y[test].mean(),
            }
            for i, (_, test) in enumerate(split_sets["scaffold"])
        ]
    ).set_index("fold")
    print(composition.round(2).to_string())

    print("\n--- RMSE penalty from the scaffold split ---")
    penalty = tables["scaffold"][["rmse"]].join(
        tables["random"][["rmse"]], lsuffix="_scaffold", rsuffix="_random"
    )
    penalty["delta"] = penalty["rmse_scaffold"] - penalty["rmse_random"]
    print(penalty.round(3).to_string())

    line = models.logp_baseline().fit(X, y)["line"]
    print(f"\nlogP baseline fitted on all data: log S = {line.coef_[0]:.3f} logP + {line.intercept_:.3f}")

    print(
        f"\nrandom forest predictions span {rf['scaffold'].min():.2f} to {rf['scaffold'].max():.2f} "
        f"on the scaffold split, against measured {y.min():.2f} to {y.max():.2f}"
    )

    print("\n--- Random forest mean signed error by measured log S ---")
    bins = pd.cut(y, BIN_EDGES)
    bias = pd.DataFrame({"n": pd.Series(y).groupby(bins, observed=True).size()})
    for split_name, pred in rf.items():
        bias[split_name] = pd.Series(pred - y).groupby(bins, observed=True).mean()
    bias.index.name = "measured_logS"
    print(bias.round(2).to_string())

    print("\n--- Random forest error by chemical class, scaffold split ---")
    by_class = analysis.errors_by_class(df["smiles"], y, rf["scaffold"])
    print(by_class.round(3).to_string())

    print("\n--- Permutation importance, random forest, scaffold split (rise in RMSE) ---")
    importance = descriptor_importance(X, y, split_sets["scaffold"])
    print(importance.head(8).round(3).to_string())
    groups_only = importance[importance.index.str.startswith("fr_")]
    print(f"largest functional group count: {groups_only.index[0]}, {groups_only['mean'].iloc[0]:.3f}")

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

    figures.model_comparison(fold_scores, RESULTS / "model_comparison.png")
    figures.predicted_vs_measured(y, rf, RESULTS / "predicted_vs_measured.png")
    figures.bias_by_solubility(bias, RESULTS / "bias_by_solubility.png")
    figures.error_by_class(by_class, RESULTS / "error_by_class.png")
    figures.descriptor_importance(importance, RESULTS / "descriptor_importance.png")
    figures.learning_curve(curves, RESULTS / "learning_curve.png")
    print(f"\nFigures written to {RESULTS}")


if __name__ == "__main__":
    main()
