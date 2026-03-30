from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snowflake.ml.feature_store import FeatureStore, FeatureView, Entity
import snowflake.snowpark.functions as F
import snowflake.snowpark.types as T

from utils.config_loader import load_config, fq
from utils.connection import get_session, configure_session


def run(session=None, cfg=None):
    if cfg is None:
        cfg = load_config()
    if session is None:
        session = get_session()
    session = configure_session(session, cfg)

    db = cfg["snowflake"]["database"]
    fs_schema = cfg["schemas"]["feature_store"]
    wh = cfg["snowflake"]["warehouse"]
    fs_cfg = cfg["feature_store"]

    fs = FeatureStore(
        session=session,
        database=db,
        name=fs_schema,
        default_warehouse=wh,
    )

    print(f"Registering entity {fs_cfg['entity_name']} ...")
    customer_entity = Entity(
        name=fs_cfg["entity_name"],
        join_keys=[fs_cfg["entity_join_key"]],
    )
    fs.register_entity(customer_entity)

    print("Building feature query ...")
    customers_df = session.table(fq(db, cfg["schemas"]["source"], "CUSTOMERS"))
    behavior_df = session.table(fq(db, cfg["schemas"]["source"], "PURCHASE_BEHAVIOR"))

    joined_df = customers_df.join(
        behavior_df,
        customers_df["CUSTOMER_ID"] == behavior_df["CUSTOMER_ID"],
        join_type="left",
    ).select(
        customers_df["CUSTOMER_ID"],
        customers_df["AGE"],
        customers_df["GENDER"],
        customers_df["STATE"],
        customers_df["LOYALTY_TIER"],
        customers_df["TENURE_MONTHS"],
        customers_df["SIGNUP_DATE"],
        customers_df["UPDATED_AT"].alias("CUSTOMER_UPDATED_AT"),
        customers_df["ANNUAL_INCOME"],
        behavior_df["AVG_ORDER_VALUE"],
        behavior_df["PURCHASE_FREQUENCY"],
        behavior_df["RETURN_RATE"],
        behavior_df["MONTHLY_CUSTOMER_VALUE"],
        behavior_df["LAST_PURCHASE_DATE"],
        behavior_df["TOTAL_ORDERS"],
        behavior_df["UPDATED_AT"].alias("BEHAVIOR_UPDATED_AT"),
    )

    feature_df = joined_df.select(
        F.col("CUSTOMER_ID"),
        F.col("AGE"),
        F.col("GENDER"),
        F.col("STATE"),
        F.col("LOYALTY_TIER"),
        F.col("TENURE_MONTHS"),
        F.col("SIGNUP_DATE"),
        F.col("CUSTOMER_UPDATED_AT"),
        F.col("ANNUAL_INCOME"),
        F.col("AVG_ORDER_VALUE"),
        F.col("PURCHASE_FREQUENCY"),
        F.col("RETURN_RATE"),
        F.col("MONTHLY_CUSTOMER_VALUE"),
        F.col("LAST_PURCHASE_DATE"),
        F.col("TOTAL_ORDERS"),
        F.col("BEHAVIOR_UPDATED_AT"),
        (F.col("TOTAL_ORDERS") / F.col("TENURE_MONTHS")).alias("AVERAGE_ORDER_PER_MONTH"),
        F.datediff("day", F.col("LAST_PURCHASE_DATE"), F.col("BEHAVIOR_UPDATED_AT")).alias("DAYS_SINCE_LAST_PURCHASE"),
        F.datediff("day", F.col("SIGNUP_DATE"), F.col("BEHAVIOR_UPDATED_AT")).alias("DAYS_SINCE_SIGNUP"),
        (F.lit(30) / F.col("PURCHASE_FREQUENCY")).alias("EXPECTED_DAYS_BETWEEN_PURCHASES"),
        F.round(
            F.datediff("day", F.col("LAST_PURCHASE_DATE"), F.col("BEHAVIOR_UPDATED_AT"))
            - (F.lit(30) / F.col("PURCHASE_FREQUENCY")),
            0,
        ).alias("DAYS_SINCE_EXPECTED_LAST_PURCHASE_DATE"),
        (F.col("ANNUAL_INCOME") / F.iff(F.col("TOTAL_ORDERS") == 0, F.lit(None), F.col("TOTAL_ORDERS"))).alias("INCOME_PER_ORDER"),
        (F.col("AVG_ORDER_VALUE") * F.col("PURCHASE_FREQUENCY")).alias("VALUE_PER_FREQUENCY"),
        (F.col("AVG_ORDER_VALUE") * (F.lit(1) - F.col("RETURN_RATE") / F.lit(100))).alias("RETURN_ADJUSTED_VALUE"),
    )

    print(f"Creating feature view {fs_cfg['feature_view_name']} ...")
    fv = FeatureView(
        name=fs_cfg["feature_view_name"],
        entities=[customer_entity],
        feature_df=feature_df,
        timestamp_col=fs_cfg["timestamp_col"],
        refresh_freq=fs_cfg["refresh_lag"],
        desc="Customer features for monthly value regression (V2)",
    )
    fv = fs.register_feature_view(
        feature_view=fv,
        version=fs_cfg["feature_view_version"],
    )
    print(f"  Feature view registered: {fv.name} v{fv.version}")

    print("Generating training dataset ...")
    spine_df = session.table(fq(db, cfg["schemas"]["source"], "PURCHASE_BEHAVIOR")).select(
        F.col("CUSTOMER_ID"),
        F.col("MONTHLY_CUSTOMER_VALUE"),
        F.col("UPDATED_AT").alias("BEHAVIOR_UPDATED_AT"),
    )

    dataset = fs.generate_dataset(
        name="customer_value_training_v2",
        spine_df=spine_df,
        features=[fv],
        spine_timestamp_col="BEHAVIOR_UPDATED_AT",
        spine_label_cols=["MONTHLY_CUSTOMER_VALUE"],
        output_type="dataset",
    )
    print(f"  Training dataset generated: {dataset.fully_qualified_name}")

    print("Feature engineering complete.")
    return dataset.fully_qualified_name


if __name__ == "__main__":
    run()
