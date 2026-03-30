from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import snowflake.snowpark.functions as F
from snowflake.ml.registry import Registry

from utils.config_loader import load_config, fq
from utils.connection import get_session, configure_session


def run(session=None, cfg=None):
    if cfg is None:
        cfg = load_config()
    if session is None:
        session = get_session()
    session = configure_session(session, cfg)

    db = cfg["snowflake"]["database"]
    model_schema = cfg["schemas"]["models"]
    inf_schema = cfg["schemas"]["inference"]
    fs_schema = cfg["schemas"]["feature_store"]
    model_name = cfg["model"]["name"]
    pred_table = cfg["inference"]["prediction_table"]
    hist_table = cfg["inference"]["history_table"]
    fs_cfg = cfg["feature_store"]

    session.sql(f"USE SCHEMA {db}.{model_schema}").collect()
    reg = Registry(session=session, database_name=db, schema_name=model_schema)

    model_ref = reg.get_model(model_name)
    prod_version = model_ref.version("PROD")
    version_name = prod_version.version_name
    print(f"Using PROD model: {model_name} version {version_name}")

    fv_table = f"{db}.{fs_schema}.{fs_cfg['feature_view_name']}$V_{fs_cfg['feature_view_version']}"
    feature_df = session.table(fv_table)
    print(f"  Loaded {feature_df.count()} rows from {fv_table}")

    drop_cols = ["MONTHLY_CUSTOMER_VALUE", "CUSTOMER_UPDATED_AT", "BEHAVIOR_UPDATED_AT",
                 "SIGNUP_DATE", "LAST_PURCHASE_DATE"]
    input_df = feature_df.drop(*[c for c in drop_cols if c in feature_df.columns])

    print("Running batch inference ...")
    predictions_df = prod_version.run(input_df, function_name="predict")
    print(f"  Generated predictions for {predictions_df.count()} customers")

    now = datetime.utcnow().isoformat()
    output_df = predictions_df.select(
        F.col("CUSTOMER_ID"),
        F.col("output_feature_0").alias("PREDICTED_VALUE"),
        F.lit(now).cast("TIMESTAMP_NTZ").alias("PREDICTION_TIMESTAMP"),
        F.lit(version_name).alias("MODEL_VERSION"),
        F.lit(model_name).alias("MODEL_NAME"),
    )

    full_pred_table = fq(db, inf_schema, pred_table)
    full_hist_table = fq(db, inf_schema, hist_table)

    print(f"Writing predictions to {full_pred_table} ...")
    output_df.write.mode("overwrite").save_as_table(full_pred_table)

    print(f"Appending to history table {full_hist_table} ...")
    output_df.write.mode("append").save_as_table(full_hist_table)

    print("Batch inference complete.")
    return True


if __name__ == "__main__":
    run()
