"""Train and evaluate crop yield prediction models.

Usage:
    python train.py --data data/crop_yield.csv
    python train.py --data data/crop_yield.csv --crops Rice Wheat Maize
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

CATEGORICAL = ["crop", "state", "season"]
NUMERIC = ["crop_year", "area", "annual_rainfall",
           "fertilizer_per_area", "pesticide_per_area"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "yield"


def load_data(path, crops=None):
    """Read the CSV, clean it and build the features."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    required = {"crop", "crop_year", "season", "state", "area",
                "annual_rainfall", "fertilizer", "pesticide", "yield"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in CSV: {sorted(missing)}")

    for col in CATEGORICAL:
        df[col] = df[col].str.strip()

    df = df.drop_duplicates().dropna(subset=list(required))
    df = df[(df["area"] > 0) & (df["yield"] >= 0)].copy()

    if crops:
        wanted = {c.lower() for c in crops}
        df = df[df["crop"].str.lower().isin(wanted)].copy()
        if df.empty:
            raise SystemExit("None of the requested crops are in the data.")

    # Totals grow with farm area, so convert them to rates.
    df["fertilizer_per_area"] = df["fertilizer"] / df["area"]
    df["pesticide_per_area"] = df["pesticide"] / df["area"]

    # 'production' is deliberately not a feature: yield is derived from it.
    return df[FEATURES + [TARGET]]


def split_by_year(df):
    """Oldest years for training, then validation, then the newest for testing."""
    counts = df["crop_year"].value_counts()
    # Skip years with very few records (usually incomplete).
    years = sorted(counts[counts >= 0.25 * counts.median()].index)
    if len(years) < 5:
        raise SystemExit("Need at least 5 years of data.")

    n = max(1, round(len(years) * 0.15))
    train_years, val_years, test_years = years[:-2 * n], years[-2 * n:-n], years[-n:]
    return tuple(df[df["crop_year"].isin(y)]
                 for y in (train_years, val_years, test_years))


def build_pipeline(model):
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    # Yield is highly skewed across crops, so train on log(1 + yield).
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p,
                                      inverse_func=np.expm1)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    nonzero = y_true > 0
    error = np.abs(y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        # Relative measures: fair when crops have very different scales.
        "RMSLE": np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))),
        "Median % error": np.median(error) * 100,
    }


def baseline_predict(history, rows):
    """Past average yield of the same crop in the same state."""
    by_pair = history.groupby(["crop", "state"])[TARGET].mean()
    by_crop = history.groupby("crop")[TARGET].mean()
    overall = history[TARGET].mean()
    return np.array([by_pair.get((c, s), by_crop.get(c, overall))
                     for c, s in zip(rows["crop"], rows["state"])])


def select_model(train, val, test):
    """Compare models on validation years, then refit the best one."""
    models = {
        "Linear (Ridge)": Ridge(),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    }

    # Pick the model on the validation years, never on the test years.
    results = {}
    for name, model in models.items():
        fitted = build_pipeline(model).fit(train[FEATURES], train[TARGET])
        results[name] = metrics(val[TARGET], fitted.predict(val[FEATURES]))

    comparison = pd.DataFrame(results).T.sort_values("RMSLE")
    best_name = comparison.index[0]
    best = build_pipeline(models[best_name])
    history = pd.concat([train, val])
    best.fit(history[FEATURES], history[TARGET])
    pred = best.predict(test[FEATURES])
    return comparison, best_name, best, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/crop_yield.csv")
    parser.add_argument("--crops", nargs="+", help="Limit to these crops")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = load_data(args.data, args.crops)
    train, val, test = split_by_year(df)
    print(f"Rows - train: {len(train)}, validation: {len(val)}, test: {len(test)}")

    comparison, best_name, best, pred = select_model(train, val, test)
    comparison.to_csv(out / "model_comparison.csv")
    print("\nValidation results\n", comparison.round(3))

    final = metrics(test[TARGET], pred)
    print(f"\nBest model: {best_name}")
    print("Test results:", {k: round(float(v), 3) for k, v in final.items()})
    base = metrics(test[TARGET],
                   baseline_predict(pd.concat([train, val]), test))
    print("Baseline:    ", {k: round(float(v), 3) for k, v in base.items()})
    pd.DataFrame([{"model": best_name, **final},
                  {"model": "Baseline (past average)", **base}]).to_csv(
        out / "test_metrics.csv", index=False)

    scored = test.assign(prediction=pred,
                         abs_error=np.abs(test[TARGET] - pred))
    per_crop = scored.groupby("crop").agg(
        rows=("abs_error", "size"),
        mean_yield=(TARGET, "mean"),
        MAE=("abs_error", "mean"),
    )
    per_crop.to_csv(out / "error_by_crop.csv")

    plt.figure(figsize=(6, 6))
    plt.scatter(test[TARGET], pred, s=8, alpha=0.4)
    top = max(test[TARGET].max(), pred.max())
    plt.plot([0, top], [0, top], color="red", linewidth=1)
    plt.xscale("symlog")
    plt.yscale("symlog")
    plt.xlabel("Actual yield")
    plt.ylabel("Predicted yield")
    plt.title(f"Actual vs predicted ({best_name})")
    plt.tight_layout()
    plt.savefig(out / "actual_vs_predicted.png", dpi=150)
    plt.close()

    importance = permutation_importance(
        best, test[FEATURES], test[TARGET], n_repeats=5,
        random_state=42, scoring="neg_mean_absolute_error")
    order = importance.importances_mean.argsort()
    plt.figure(figsize=(7, 5))
    plt.barh(np.array(FEATURES)[order], importance.importances_mean[order])
    plt.xlabel("Increase in MAE when shuffled")
    plt.title("Feature importance")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(best, out / "model.joblib")
    print(f"\nSaved model and reports to {out}/")


if __name__ == "__main__":
    main()
