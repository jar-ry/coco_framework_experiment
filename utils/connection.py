from __future__ import annotations

import os
from snowflake.snowpark import Session


def get_session(connection_name: str | None = None) -> Session:
    name = connection_name or os.getenv("SNOWFLAKE_CONNECTION_NAME")
    if name:
        return Session.builder.configs({"connection_name": name}).create()
    return Session.builder.configs({"connection_name": "default"}).create()


def configure_session(session: Session, cfg: dict) -> Session:
    session.sql(f"USE ROLE {cfg['snowflake']['role']}").collect()
    session.sql(f"USE DATABASE {cfg['snowflake']['database']}").collect()
    session.sql(f"USE WAREHOUSE {cfg['snowflake']['warehouse']}").collect()
    return session
