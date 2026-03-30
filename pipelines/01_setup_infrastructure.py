from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config_loader import load_config
from utils.connection import get_session, configure_session


def run(session=None, cfg=None):
    if cfg is None:
        cfg = load_config()
    if session is None:
        session = get_session()
    session = configure_session(session, cfg)

    db = cfg["snowflake"]["database"]
    wh = cfg["snowflake"]["warehouse"]
    cp = cfg["snowflake"]["compute_pool"]

    for schema_key, schema_name in cfg["schemas"].items():
        if schema_key == "source":
            continue
        print(f"Creating schema {db}.{schema_name} ...")
        session.sql(f"CREATE SCHEMA IF NOT EXISTS {db}.{schema_name}").collect()

    print(f"Creating stage {db}.{cfg['schemas']['models']}.MODEL_ARTIFACTS ...")
    session.sql(
        f"CREATE STAGE IF NOT EXISTS {db}.{cfg['schemas']['models']}.MODEL_ARTIFACTS"
    ).collect()

    print("Validating warehouse ...")
    result = session.sql(f"SHOW WAREHOUSES LIKE '{wh}'").collect()
    assert len(result) > 0, f"Warehouse {wh} not found"
    print(f"  Warehouse {wh} exists.")

    print("Validating compute pool ...")
    result = session.sql(f"SHOW COMPUTE POOLS LIKE '{cp}'").collect()
    assert len(result) > 0, f"Compute pool {cp} not found"
    print(f"  Compute pool {cp} exists (state: {result[0]['state']}).")

    print("Infrastructure setup complete.")
    return True


if __name__ == "__main__":
    run()
