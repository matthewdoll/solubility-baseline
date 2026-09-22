"""Five-fold cross-validation on a random split: baselines, ridge and random forest.

Run with: uv run python scripts/run_random_split.py
"""

import numpy as np

from solubility_baseline import data, evaluate, features, models


def main() -> None:
    df = data.load()
    X = features.featurise(df["smiles"])
    y = df["log_solubility"].to_numpy()
    splits = evaluate.random_splits(len(y))

    estimators = {
        "mean": models.mean_baseline(),
        "logP": models.logp_baseline(),
        "ridge": models.ridge(),
        "random forest": models.random_forest(),
    }
    scores = {name: evaluate.cross_validate(m, X, y, splits) for name, m in estimators.items()}
    # Delaney's published predictions, scored on the same test folds. His
    # model was fitted on these compounds, so this is a training-set figure.
    scores["ESOL (Delaney 2004, in-sample)"] = evaluate.score_folds(
        y, df["esol_prediction"].to_numpy(), splits
    )

    print(f"n = {len(y)} compounds, {len(splits)}-fold CV, seed = {models.SEED}")
    print("RMSE and R2 are means over folds; sd is the standard deviation over folds.\n")
    print(evaluate.summarise(scores).round(3).to_string())

    line = models.logp_baseline().fit(X, y)["line"]
    print(f"\nlogP baseline fitted on all data: log S = {line.coef_[0]:.3f} logP + {line.intercept_:.3f}")


if __name__ == "__main__":
    main()
