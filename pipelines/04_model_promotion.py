from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
    model_name = cfg["model"]["name"]

    session.sql(f"USE SCHEMA {db}.{model_schema}").collect()
    reg = Registry(session=session, database_name=db, schema_name=model_schema)

    model_ref = reg.get_model(model_name)
    versions = model_ref.versions()
    print(f"Found {len(versions)} versions for model {model_name}")

    latest_version = versions[-1]
    latest_name = latest_version.version_name
    latest_metrics = latest_version.get_metric()
    latest_rmse = latest_metrics.get("rmse", float("inf"))
    print(f"  Latest version: {latest_name} (RMSE={latest_rmse})")

    aliases = model_ref.aliases()
    current_prod_name = aliases.get("PROD")

    if current_prod_name is None:
        print(f"  No PROD alias found. Setting PROD on {latest_name} ...")
        latest_version.set_alias("PROD")
        print(f"  PROD alias set on {latest_name}.")
    elif current_prod_name == latest_name:
        print(f"  Latest version {latest_name} is already PROD. No action needed.")
    else:
        current_prod_version = model_ref.version(current_prod_name)
        current_prod_metrics = current_prod_version.get_metric()
        current_prod_rmse = current_prod_metrics.get("rmse", float("inf"))
        print(f"  Current PROD: {current_prod_name} (RMSE={current_prod_rmse})")

        if latest_rmse < current_prod_rmse:
            print(f"  New version {latest_name} is better. Promoting ...")
            current_prod_version.set_alias("STAGING")
            latest_version.set_alias("PROD")
            print(f"  PROD: {latest_name} (RMSE={latest_rmse})")
            print(f"  STAGING: {current_prod_name} (RMSE={current_prod_rmse})")
        else:
            print(f"  Current PROD ({current_prod_name}) is still better. No promotion.")
            latest_version.set_alias("STAGING")
            print(f"  STAGING set on {latest_name}.")

    print("Model promotion complete.")
    return True


if __name__ == "__main__":
    run()
