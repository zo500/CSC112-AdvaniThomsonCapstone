"""Train the pre-match Poisson model on Premier League match data.

This reproduces our training pipeline in docs/reference/partner_train_model.py
step by step (same input file and columns, same cleaning, same features, same
preprocessing, same model, same grid search, same saved artifact). The cleaning
and feature building live in app/features.py so the web app uses the same code.
Differences from the reference:

1. Team names are cleaned: some rows have a stray "\n2" or spaces after the
   name (e.g. "Chelsea\n2"), which would otherwise count as a separate team.
2. Dates are parsed with pd.to_datetime before sorting. The reference sorts
   Time_Date as TEXT. In api/data/PremierLeague.csv the dates are already
   yyyy-mm-dd, so text order happens to equal time order, but parsing makes
   the chronological order (rolling form, 80/20 split) safe for any date format.
3. If api/data/PremierLeague.csv is missing, the older
   premier_league_2013-2025.csv is used instead, with its columns renamed to
   the reference's names.

Run from api/:
    .venv/bin/python scripts/train_pl_model.py [path/to/file.csv]

Writes models/prem_poisson_live.joblib (the artifact dict
{"model", "team_stats", "fallback_stats"}) and models/model_info.json (metrics).
"""
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_poisson_deviance,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The feature code lives in app/features.py (shared with the web app), so let
# this script import from the api/ folder it sits next to.
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.features import (  # noqa: E402  (import after the path line above)
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_TEAM_COLS,
    add_features,
    build_team_log,
    dataset_path,
    load_matches,
    stats_coverage,
)

# Main input: the same file the reference script reads (copied into api/data/, which is gitignored).
DEFAULT_CSV = dataset_path()
# Used only if DEFAULT_CSV is missing.
FALLBACK_CSV = Path(
    "/Users/siddharthadvani/Documents/CSC112-Soccer-Prediction/data/premier_league_2013-2025.csv"
)
MODELS_DIR = Path(__file__).parent.parent / "models"
ARTIFACT_PATH = MODELS_DIR / "prem_poisson_live.joblib"
INFO_PATH = MODELS_DIR / "model_info.json"

ALPHAS = [0.01, 0.1, 1.0, 5.0, 10.0]


def make_pipeline() -> Pipeline:
    """Preprocessing plus a Poisson regression for home goals and one for away goals."""
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", MultiOutputRegressor(PoissonRegressor(alpha=1.0, max_iter=500))),
        ]
    )


def _both_goals_deviance(y_true, y_pred) -> float:
    """Poisson deviance over home and away goals together (flattened), as in the reference."""
    return mean_poisson_deviance(np.ravel(y_true), np.ravel(y_pred))


def evaluate_split(X: pd.DataFrame, Y: pd.DataFrame) -> Tuple[Dict[str, float], int]:
    """Fit on the first 80% of matches (by date), test on the last 20%, and compare to a baseline.

    The baseline always predicts the average home and away goals of the training part.
    """
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    Y_train, Y_test = Y.iloc[:split_idx], Y.iloc[split_idx:]

    pipeline = make_pipeline()
    pipeline.fit(X_train, Y_train)
    Y_pred = pipeline.predict(X_test)
    baseline_pred = np.tile(Y_train.mean().values, (len(Y_test), 1))

    metrics = {
        "model_poisson_deviance": _both_goals_deviance(Y_test, Y_pred),
        "baseline_poisson_deviance": _both_goals_deviance(Y_test, baseline_pred),
        "model_mae": mean_absolute_error(Y_test, Y_pred),
        "baseline_mae": mean_absolute_error(Y_test, baseline_pred),
        "model_rmse": root_mean_squared_error(Y_test, Y_pred),
        "baseline_rmse": root_mean_squared_error(Y_test, baseline_pred),
    }
    return metrics, split_idx


def choose_alpha(X_train: pd.DataFrame, Y_train: pd.DataFrame) -> GridSearchCV:
    """Pick the regularisation strength with 5 time-ordered folds, scored by Poisson deviance."""
    scorer = make_scorer(_both_goals_deviance, greater_is_better=False)
    grid_search = GridSearchCV(
        estimator=make_pipeline(),
        param_grid={"model__estimator__alpha": ALPHAS},
        cv=TimeSeriesSplit(n_splits=5),
        scoring=scorer,
        n_jobs=1,
    )
    grid_search.fit(X_train, Y_train)
    return grid_search


def latest_team_stats(team_log: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Each team's raw averages over its last 5 matches (kept in the artifact, as in the reference)."""
    stats = {}
    for team, group in team_log.groupby("team"):
        last_5 = group.sort_values("Time_Date").tail(5)[RAW_TEAM_COLS].mean()
        stats[team] = last_5.to_dict()
    return stats


def pick_csv(csv_path: Optional[Path]) -> Path:
    """The file to train on: the one given, else PremierLeague.csv, else the old 2013-2025 CSV."""
    if csv_path is not None:
        return csv_path
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    print(f"{DEFAULT_CSV} not found, using the fallback {FALLBACK_CSV}")
    return FALLBACK_CSV


def main(csv_path: Path) -> None:
    """Run the whole pipeline and save the artifact and the metrics."""
    print(f"Reading {csv_path}")
    df = load_matches(csv_path)
    print("Team names cleaned (stray \"\\n2\" and spaces removed).")
    print("Dates parsed with pd.to_datetime and sorted chronologically. The reference sorted them "
          "as text; in PremierLeague.csv they are already yyyy-mm-dd, so the order is the same.")
    coverage = stats_coverage(df)
    print(f"Matches: {len(df)} ({df['Time_Date'].min():%Y-%m-%d} to {df['Time_Date'].max():%Y-%m-%d})")
    print(f"Matches with shot and corner stats: {coverage['matches_with_stats']} "
          f"({coverage['stats_date_from']} to {coverage['stats_date_to']})")
    team_log = build_team_log(df)
    df = add_features(df, team_log)

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    Y = df[["home_score", "away_score"]]

    metrics, split_idx = evaluate_split(X, Y)
    print(f"Model Poisson Deviance:    {metrics['model_poisson_deviance']:.4f}")
    print(f"Baseline Poisson Deviance: {metrics['baseline_poisson_deviance']:.4f}")
    print(f"Model MAE:                 {metrics['model_mae']:.4f}")
    print(f"Model RMSE:                {metrics['model_rmse']:.4f}")

    # As in the reference, the grid search uses the first 80% only.
    grid_search = choose_alpha(X.iloc[:split_idx], Y.iloc[:split_idx])
    best_alpha = grid_search.best_params_["model__estimator__alpha"]
    print("Best alpha:", grid_search.best_params_)

    # Final refit on ALL matches, as in the reference.
    best_model = grid_search.best_estimator_
    best_model.fit(X, Y)

    team_stats = latest_team_stats(team_log)
    fallback_stats = team_log[RAW_TEAM_COLS].mean().to_dict()
    artifact = {"model": best_model, "team_stats": team_stats, "fallback_stats": fallback_stats}

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    print(f"Saved model and latest stats for {len(team_stats)} teams to {ARTIFACT_PATH}")

    info = {
        "description": "Poisson regression (one for home goals, one for away goals) on "
        "5-match rolling team form, trained on Premier League match data.",
        "source_file": csv_path.name,
        "predicts": ["home_goals", "away_goals"],
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "training_matches": int(len(df)),
        **coverage,
        "test_split": {"train_matches": split_idx, "test_matches": int(len(df) - split_idx)},
        "date_from": df["Time_Date"].min().strftime("%Y-%m-%d"),
        "date_to": df["Time_Date"].max().strftime("%Y-%m-%d"),
        "test_date_from": df["Time_Date"].iloc[split_idx].strftime("%Y-%m-%d"),
        "best_alpha": best_alpha,
        "alphas_tried": ALPHAS,
        "metrics": {name: round(float(value), 4) for name, value in metrics.items()},
        "teams": sorted(team_stats),
        "final_fit": "refit on all matches after choosing alpha",
        "cleaning_notes": [
            "Rows missing the date, a team or the score are dropped (as in the reference).",
            "Team names cleaned: stray \"\\n2\" and spaces removed (extra step).",
            "Dates parsed with pd.to_datetime and sorted chronologically. The reference sorted "
            "them as text; in PremierLeague.csv they are already yyyy-mm-dd.",
        ],
        "versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    INFO_PATH.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved metrics to {INFO_PATH}")


if __name__ == "__main__":
    main(pick_csv(Path(sys.argv[1]) if len(sys.argv) > 1 else None))
