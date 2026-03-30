from __future__ import annotations

import json
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from xgboost import XGBRegressor

from snowflake.snowpark import Session
from snowflake.ml.registry import Registry
from snowflake.ml.registry.model_version import TargetPlatform
from snowflake.ml.experiment import ExperimentTracking

DATABASE = "RETAIL_REGRESSION_DEMO"
FS_SCHEMA = "V2_FEATURE_STORE"
EXP_SCHEMA = "V2_EXPERIMENTS"
MODEL_SCHEMA = "V2_MODELS"
MODEL_NAME = "CUSTOMER_VALUE_XGBOOST_V2"
TARGET_COL = "MONTHLY_CUSTOMER_VALUE"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_TRIALS = 10

CATEGORICAL_FEATURES = ["GENDER", "STATE", "LOYALTY_TIER"]
NUMERIC_FEATURES = [
    "AGE", "TENURE_MONTHS", "ANNUAL_INCOME",
    "AVG_ORDER_VALUE", "PURCHASE_FREQUENCY", "RETURN_RATE", "TOTAL_ORDERS",
    "AVERAGE_ORDER_PER_MONTH", "DAYS_SINCE_LAST_PURCHASE", "DAYS_SINCE_SIGNUP",
    "EXPECTED_DAYS_BETWEEN_PURCHASES", "DAYS_SINCE_EXPECTED_LAST_PURCHASE_DATE",
    "INCOME_PER_ORDER", "VALUE_PER_FREQUENCY", "RETURN_ADJUSTED_VALUE",
]

PARAM_SPACE = {
    "n_estimators": [100, 200, 300, 500, 800],
    "max_depth": [3, 4, 5, 6, 8, 10],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "reg_alpha": [0, 0.01, 0.1, 1.0],
    "reg_lambda": [0.5, 1.0, 1.5, 2.0],
}


def load_data(session: Session) -> pd.DataFrame:
    fv_table = f"{DATABASE}.{FS_SCHEMA}.FV_CUSTOMER_FEATURES_V2$V_1"
    df = session.table(fv_table).to_pandas()
    return df


def build_preprocessor():
    numeric_transformer = SkPipeline(steps=[
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = SkPipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def sample_params() -> dict:
    return {k: random.choice(v) for k, v in PARAM_SPACE.items()}


def main():
    session = Session.builder.getOrCreate()
    session.use_database(DATABASE)
    session.use_schema(EXP_SCHEMA)

    print("Loading data from feature view ...")
    df = load_data(session)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET_COL])
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].fillna(0)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    y = df[TARGET_COL]
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    print(f"  Train: {len(X_train)} rows, Test: {len(X_test)} rows")

    preprocessor = build_preprocessor()

    exp = ExperimentTracking(
        session=session,
        database_name=DATABASE,
        schema_name=EXP_SCHEMA,
    )
    exp.set_experiment("customer_value_xgboost_v2")

    best_rmse = float("inf")
    best_model = None
    best_pipe = None
    best_params = None
    best_metrics = None

    random.seed(RANDOM_STATE)

    print(f"\nStarting HPO ({N_TRIALS} trials) ...")
    for trial_idx in range(N_TRIALS):
        params = sample_params()
        run_name = f"trial_{trial_idx:02d}"

        with exp.start_run(run_name):
            exp.log_params(params)

            xgb = XGBRegressor(
                **params,
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                n_jobs=-1,
            )
            pipe = SkPipeline(steps=[
                ("preprocessor", preprocessor),
                ("model", xgb),
            ])
            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            metrics = evaluate(y_test, y_pred)
            exp.log_metrics(metrics)

            print(f"  Trial {trial_idx:02d}: RMSE={metrics['rmse']:.4f}, "
                  f"MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}, "
                  f"MAPE={metrics['mape']:.4f}")

            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_model = xgb
                best_pipe = pipe
                best_params = params
                best_metrics = metrics

    print(f"\nBest trial: RMSE={best_rmse:.4f}")
    print(f"Best params: {json.dumps(best_params, indent=2)}")

    print(f"\nRegistering model {MODEL_NAME} in {DATABASE}.{MODEL_SCHEMA} ...")
    session.use_schema(MODEL_SCHEMA)
    reg = Registry(session=session, database_name=DATABASE, schema_name=MODEL_SCHEMA)

    sample_input = X_test.head(10)

    mv = reg.log_model(
        best_pipe,
        model_name=MODEL_NAME,
        version_name=None,
        sample_input_data=sample_input,
        conda_dependencies=["scikit-learn", "xgboost"],
        target_platforms=[
            TargetPlatform.WAREHOUSE,
            TargetPlatform.SNOWPARK_CONTAINER_SERVICES,
        ],
        metrics=best_metrics,
        comment=f"XGBoost HPO best trial | RMSE={best_rmse:.4f} | params={json.dumps(best_params)}",
    )
    print(f"  Registered: {mv.model_name} version {mv.version_name}")
    print(f"  Metrics: {best_metrics}")

    session.close()
    print("\nTraining job complete.")


if __name__ == "__main__":
    main()
