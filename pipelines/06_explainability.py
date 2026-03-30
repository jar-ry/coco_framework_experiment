from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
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
    shap_table = cfg["inference"]["shap_table"]
    importance_table = cfg["inference"]["importance_table"]
    fs_cfg = cfg["feature_store"]

    session.sql(f"USE SCHEMA {db}.{model_schema}").collect()
    reg = Registry(session=session, database_name=db, schema_name=model_schema)

    model_ref = reg.get_model(model_name)
    prod_version = model_ref.version("PROD")
    version_name = prod_version.version_name
    print(f"Using PROD model: {model_name} version {version_name}")

    fv_table = f"{db}.{fs_schema}.{fs_cfg['feature_view_name']}$V_{fs_cfg['feature_view_version']}"
    feature_df = session.table(fv_table).limit(100)
    drop_cols = ["MONTHLY_CUSTOMER_VALUE", "CUSTOMER_UPDATED_AT", "BEHAVIOR_UPDATED_AT",
                 "SIGNUP_DATE", "LAST_PURCHASE_DATE"]
    input_df = feature_df.drop(*[c for c in drop_cols if c in feature_df.columns])

    print("Running SHAP explain() on 100 customers ...")
    explanation_df = prod_version.explain(input_df, function_name="predict")
    explain_pd = explanation_df.to_pandas()

    now = datetime.utcnow().isoformat()
    feature_cols = [c for c in explain_pd.columns if c.startswith("output_feature_0_")]
    customer_ids = explain_pd["CUSTOMER_ID"].values

    shap_rows = []
    for _, row in explain_pd.iterrows():
        cid = row["CUSTOMER_ID"]
        for col in feature_cols:
            feat_name = col.replace("output_feature_0_", "")
            shap_rows.append({
                "CUSTOMER_ID": int(cid),
                "FEATURE_NAME": feat_name,
                "SHAP_VALUE": float(row[col]),
                "EXPLANATION_TIMESTAMP": now,
            })

    shap_pd = pd.DataFrame(shap_rows)
    full_shap_table = fq(db, inf_schema, shap_table)
    print(f"Writing {len(shap_pd)} SHAP rows to {full_shap_table} ...")
    session.create_dataframe(shap_pd).write.mode("overwrite").save_as_table(full_shap_table)

    importance_pd = (
        shap_pd.groupby("FEATURE_NAME")["SHAP_VALUE"]
        .apply(lambda x: x.abs().mean())
        .reset_index()
        .rename(columns={"SHAP_VALUE": "MEAN_ABS_SHAP"})
        .sort_values("MEAN_ABS_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    importance_pd["RANK"] = importance_pd.index + 1
    importance_pd["RUN_TIMESTAMP"] = now

    full_importance_table = fq(db, inf_schema, importance_table)
    print(f"Writing feature importance to {full_importance_table} ...")
    session.create_dataframe(importance_pd).write.mode("overwrite").save_as_table(full_importance_table)

    print("\nTop 10 features by SHAP importance:")
    for _, row in importance_pd.head(10).iterrows():
        print(f"  {row['RANK']:2d}. {row['FEATURE_NAME']:<45s} {row['MEAN_ABS_SHAP']:.4f}")

    print("\nExplainability complete.")
    return True


if __name__ == "__main__":
    run()
