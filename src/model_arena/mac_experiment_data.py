"""Common canonical input for the SQLite and Athena MAC experiment."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

KEY = "cross_key_id"
DATE = "cutoff_date"
TARGETS = ("saldo", "variacion")
VALUES = ["gl_mthly_ab_mxn_amount", "prev_day_bal_cbl_vary_amount"]
TAX = "gl_account_hist_behaviour_type"
SIGN = "classification_account_type"
COLUMNS = [KEY, DATE, "currency_id", "gl_account_id", TAX, SIGN, *VALUES]
TABLE = "mac_input"


def canonical(frame):
    out = frame[COLUMNS].copy()
    for name in COLUMNS[:-2]:
        if out[name].isna().any():
            raise ValueError(f"Missing {name}")
        out[name] = out[name].astype(str)
    dates = pd.to_datetime(out[DATE], format="%Y-%m-%d", errors="raise")
    out[DATE] = dates.dt.strftime("%Y-%m-%d")
    out[VALUES] = out[VALUES].astype("float64")
    if out.empty or not np.isfinite(out[VALUES]).all().all():
        raise ValueError("Expected a nonempty panel with finite saldo/variación")
    if out.duplicated([KEY, DATE]).any():
        raise ValueError("Duplicate account/date")
    if out.groupby(KEY)[["currency_id", "gl_account_id"]].nunique().gt(1).any().any():
        raise ValueError("Account identity changes over time")
    return out.sort_values([KEY, DATE], kind="stable").reset_index(drop=True)


def fingerprint(frame):
    data = frame.to_csv(index=False, lineterminator="\n", float_format="%.17g")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def import_sqlite(parquet, destination):
    frame = canonical(pd.read_parquet(parquet, columns=COLUMNS))
    path = Path(destination)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.sqlite")
    with closing(sqlite3.connect(temp)) as conn:
        frame.to_sql(TABLE, conn, index=False, if_exists="fail")
        conn.execute(f"CREATE UNIQUE INDEX mac_series_date ON {TABLE} ({KEY}, {DATE})")
        conn.commit()
    temp.replace(path)
    return frame


def read_sqlite(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return canonical(pd.read_sql_query(f"SELECT {', '.join(COLUMNS)} FROM {TABLE}", conn))


def read_athena(config):
    """Query the corresponding immutable snapshot, using the ADA AWS role."""
    import boto3

    table = config["table"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise ValueError("Invalid Athena table identifier")
    client = boto3.client("athena", region_name=config["region"])
    request = client.start_query_execution(
        QueryString=f'SELECT {", ".join(COLUMNS)} FROM "{table}"',
        QueryExecutionContext={"Database": config["database"], "Catalog": config.get("catalog", "AwsDataCatalog")},
        WorkGroup=config["workgroup"],
        ResultConfiguration={"OutputLocation": config["query_output"]},
    )
    query = request["QueryExecutionId"]
    deadline = time.monotonic() + config.get("timeout_seconds", 600)
    while True:
        execution = client.get_query_execution(QueryExecutionId=query)["QueryExecution"]
        status = execution["Status"]
        if status["State"] == "SUCCEEDED":
            break
        if status["State"] in {"FAILED", "CANCELLED"}:
            raise RuntimeError(status.get("StateChangeReason", status["State"]))
        if time.monotonic() > deadline:
            client.stop_query_execution(QueryExecutionId=query)
            raise TimeoutError("Athena query timed out")
        time.sleep(2)
    uri = urlsplit(execution["ResultConfiguration"]["OutputLocation"])
    if uri.scheme != "s3":
        raise ValueError("Athena must write query results to S3")
    s3 = boto3.client("s3", region_name=config["region"])
    with closing(s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"))["Body"]) as body:
        return canonical(pd.read_csv(io.BytesIO(body.read()), dtype={c: str for c in COLUMNS[:-2]},
                                     float_precision="round_trip", keep_default_na=False))


def load_contract(path, frame, calendar_path):
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    if fingerprint(frame) != contract["input_sha256"]:
        raise ValueError("Input differs from the reference panel (canonical SHA-256)")
    if hashlib.sha256(Path(calendar_path).read_bytes()).hexdigest() != contract["calendar_sha256"]:
        raise ValueError("Calendar differs from the frozen MAC view")
    return contract
