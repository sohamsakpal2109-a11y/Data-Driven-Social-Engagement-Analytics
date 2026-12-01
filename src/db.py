"""Database layer. SQLite by default (free, no setup); PostgreSQL/MySQL via DB_URL + SQLAlchemy."""
import sqlite3
import pandas as pd
import config


def _sqlite_path() -> str:
    return config.DB_URL.replace("sqlite:///", "", 1)


def _connect():
    if config.DB_URL.startswith("sqlite"):
        return sqlite3.connect(_sqlite_path())
    from sqlalchemy import create_engine  # needs: pip install sqlalchemy psycopg2-binary
    return create_engine(config.DB_URL)


def write_table(df: pd.DataFrame, name: str) -> None:
    con = _connect()
    try:
        out = df.copy()
        for c in out.columns:  # SQLite-friendly datetimes
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].astype(str)
        out.to_sql(name, con, if_exists="replace", index=False)
    finally:
        if hasattr(con, "close"):
            con.close()


def read_table(name: str) -> pd.DataFrame:
    con = _connect()
    try:
        df = pd.read_sql(f"SELECT * FROM {name}", con)
    finally:
        if hasattr(con, "close"):
            con.close()
    for c in df.columns:
        if c.endswith("_at") or c in ("week", "week_start"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def table_exists(name: str) -> bool:
    try:
        read_table(name).head(1)
        return True
    except Exception:
        return False
