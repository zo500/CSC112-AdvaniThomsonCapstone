import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from sklearn.linear_model import PoissonRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, root_mean_squared_error, make_scorer

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


import joblib

Prem_DS = pd.read_csv("../Datasets/PremierLeague.csv")

required_cols = ["Time_Date", "home_team", "away_team", "home_score", "away_score"]
Prem_DS = Prem_DS.dropna(subset=required_cols).copy()


# Adding the Total shots column to the dataset
Prem_DS["home_total_shots"] = Prem_DS["Shots_on_Goal_Home"] + Prem_DS["Shots_off_Goal_Home"]
Prem_DS["away_total_shots"] = Prem_DS["Shots_on_Goal_away"] + Prem_DS["Shots_off_Goal_away"]

# Changing the Time date column to make sure it more clean for upcoming procidures
Prem_DS = Prem_DS.sort_values("Time_Date").reset_index(drop=True)
Prem_DS["match_id"] = Prem_DS.index

# Purpose of the team_log dataframe is to see how teams perform without distractions from conditions that are uncontrollable
home_log = Prem_DS[
    ["match_id", "Time_Date", "home_team", "home_score", "away_score", "Shots_on_Goal_Home", "home_total_shots", "Corner_Kicks_Home", "Shots_on_Goal_away", "away_total_shots", "Corner_Kicks_away"]].rename(columns=
    {
        "home_team": "team",
        "home_score": "goals_for",
        "away_score": "goals_against",
        "Shots_on_Goal_Home": "shots_on_goal_for",
        "home_total_shots": "total_shots_for",
        "Corner_Kicks_Home": "corner_kicks_for",
        "Shots_on_Goal_away": "shots_on_goal_against",
        "away_total_shots": "total_shots_against",
        "Corner_Kicks_away": "corner_kicks_against"
    }
)

away_log = Prem_DS[
    ["match_id", "Time_Date", "away_team", "away_score", "home_score", "Shots_on_Goal_away", "away_total_shots", "Corner_Kicks_away", "Shots_on_Goal_Home", "home_total_shots", "Corner_Kicks_Home"]].rename(columns=
    {
        "away_team": "team",
        "away_score": "goals_for",
        "home_score": "goals_against",
        "Shots_on_Goal_away": "shots_on_goal_for",
        "away_total_shots": "total_shots_for",
        "Corner_Kicks_away": "corner_kicks_for",
        "Shots_on_Goal_Home": "shots_on_goal_against",
        "home_total_shots": "total_shots_against",
        "Corner_Kicks_Home": "corner_kicks_against"
    }
)

# This uses the rolling average of goals so that way high scoring games don't skew
team_log = pd.concat([home_log, away_log]).sort_values(["team", "Time_Date"])

team_log["rolling_gf_5"] = team_log.groupby("team")["goals_for"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean() # The 5 day rolling window could be changed to 3 or 7 depending on how much weight you want to give to the last few games.
)

team_log["rolling_ga_5"] = team_log.groupby("team")["goals_against"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_sot_for_5"] = team_log.groupby("team")["shots_on_goal_for"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_sot_against_5"] = team_log.groupby("team")["shots_on_goal_against"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_shots_for_5"] = team_log.groupby("team")["total_shots_for"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_shots_against_5"] = team_log.groupby("team")["total_shots_against"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_corners_for_5"] = team_log.groupby("team")["corner_kicks_for"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

team_log["rolling_corners_against_5"] = team_log.groupby("team")[
    "corner_kicks_against"].transform(
    lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
)

rolling_cols = ["rolling_gf_5", "rolling_ga_5", "rolling_sot_for_5", "rolling_sot_against_5", "rolling_shots_for_5", "rolling_shots_against_5", "rolling_corners_for_5", "rolling_corners_against_5"]


Prem_DS = Prem_DS.merge(
    team_log[["match_id", "team"] + rolling_cols],
    left_on=["match_id", "home_team"],
    right_on=["match_id", "team"],
    validate="one_to_one",
).drop(columns=["team"]).rename(columns={"rolling_gf_5": "home_att_5",
            "rolling_ga_5": "home_def_5",
            "rolling_sot_for_5": "home_sot_for_5",
            "rolling_sot_against_5": "home_sot_against_5",
            "rolling_shots_for_5": "home_shots_for_5",
            "rolling_shots_against_5": "home_shots_against_5",
            "rolling_corners_for_5": "home_corners_for_5",
            "rolling_corners_against_5": "home_corners_against_5"})

Prem_DS = Prem_DS.merge(
    team_log[["match_id", "team"] + rolling_cols],
    left_on=["match_id", "away_team"],
    right_on=["match_id", "team"],
    validate="one_to_one",
).drop(columns=["team"]).rename(columns={"rolling_gf_5": "away_att_5",
            "rolling_ga_5": "away_def_5",
            "rolling_sot_for_5": "away_sot_for_5",
            "rolling_sot_against_5": "away_sot_against_5",
            "rolling_shots_for_5": "away_shots_for_5",
            "rolling_shots_against_5": "away_shots_against_5",
            "rolling_corners_for_5": "away_corners_for_5",
            "rolling_corners_against_5": "away_corners_against_5"})

categorical_features = ["League", "home_team", "away_team"]
numeric_features = [
    "home_att_5",
    "home_def_5",
    "home_sot_for_5",
    "home_sot_against_5",
    "home_shots_for_5",
    "home_shots_against_5",
    "home_corners_for_5",
    "home_corners_against_5",
    "away_att_5",
    "away_def_5",
    "away_sot_for_5",
    "away_sot_against_5",
    "away_shots_for_5",
    "away_shots_against_5",
    "away_corners_for_5",
    "away_corners_against_5"
]

# Think about adding a PCA feature here, if the process above is not so good

X = Prem_DS[categorical_features + numeric_features]
Y = Prem_DS[["home_score", "away_score"]]

split_idx = int(len(Prem_DS) * 0.8) # This might need to change when you get to the finished model
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
Y_train, Y_test = Y.iloc[:split_idx], Y.iloc[split_idx:]

numeric_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
)
categorical_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]
)
preprocessor = ColumnTransformer(
    transformers=[("num", numeric_transformer, numeric_features), ("cat", categorical_transformer, categorical_features)]
)
poisson_pipeline = Pipeline(
    steps=[("preprocessor", preprocessor), ("model", MultiOutputRegressor(PoissonRegressor(alpha=1.0, max_iter=500)))]
)

poisson_pipeline.fit(X_train, Y_train)
Y_pred = poisson_pipeline.predict(X_test)
baseline_pred = np.tile(Y_train.mean().values, (len(Y_test), 1))

# This is where we should add some other risk features that could be helpful such as d2_tweedie_score, etc.
print(f"Model Poisson Deviance:    {mean_poisson_deviance(np.ravel(Y_test), np.ravel(Y_pred)):.4f}")
print(f"Baseline Poisson Deviance: {mean_poisson_deviance(np.ravel(Y_test), np.ravel(baseline_pred)):.4f}")
print(f"Model MAE:                 {mean_absolute_error(Y_test, Y_pred):.4f}")
print(f"Model RMSE:                {root_mean_squared_error(Y_test, Y_pred):.4f}")

tscv = TimeSeriesSplit(n_splits=5)
param_grid = {"model__estimator__alpha": [0.01, 0.1, 1.0, 5.0, 10.0]}

multioutput_poisson_scorer = make_scorer(
    lambda y_true, y_pred: mean_poisson_deviance(
        np.ravel(y_true), np.ravel(y_pred)
    ),
    greater_is_better=False,
)

grid_search = GridSearchCV(
    estimator=poisson_pipeline,
    param_grid=param_grid,
    cv=tscv,
    scoring=multioutput_poisson_scorer,
    n_jobs=1,
)

grid_search.fit(X_train, Y_train)
best_model = grid_search.best_estimator_
print("Best alpha:", grid_search.best_params_)
best_model.fit(X, Y)

# This part is used for the live predictions
raw_team_cols = ["goals_for", "goals_against", "shots_on_goal_for", "shots_on_goal_against", "total_shots_for", "total_shots_against", "corner_kicks_for", "corner_kicks_against"]
latest_team_stats = {}
for team, group in team_log.groupby("team"):
    last_5 = group.sort_values("Time_Date").tail(5)[raw_team_cols].mean()
    latest_team_stats[team] = last_5.to_dict()

league_fallback_stats = team_log[raw_team_cols].mean().to_dict()

artifact = {"model": best_model, "team_stats": latest_team_stats, "fallback_stats": league_fallback_stats}
joblib.dump(artifact, "prem_poisson_live.joblib")
print(f"Saved model and latest stats for {len(latest_team_stats)} teams.")
print()
