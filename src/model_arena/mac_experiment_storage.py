"""Store the same tabular experiment outputs in SQLite or Athena.

Parquet files are the transport to Athena. SQLite uses the same rows and names.
"""
from contextlib import closing
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import pandas as pd
import pyarrow.parquet as pq

FILES = {
    "point_forecasts": "point_forecasts.parquet",
    "learning": "learning.parquet",
    "mac2_metrics_by_account": "mac2_metrics_by_account.parquet",
    "mac2_reference_rank": "mac2_reference_rank.parquet",
    "horizon_dynamics": "horizon_dynamics.parquet",
    "metrics_by_horizon": "metrics_by_horizon.csv",
    "metrics_by_event": "metrics_by_event.csv",
    "test_summary": "test_summary.csv",
    "engine2_mac2": "engine2_mac2.parquet",
    "engine3_mac2": "engine3_mac2.parquet",
    "engine3_scope": "engine3_scope.csv",
    "engine3_summary": "engine3_summary.csv",
    "inventory": "inventory.csv",
}


def outputs(root):
    for table, filename in FILES.items():
        path = Path(root) / filename
        if not path.exists():
            continue
        if path.suffix == ".parquet":
            yield table, pd.read_parquet(path)
        else:
            yield table, pd.read_csv(path, dtype={"cross_key_id":str}, keep_default_na=False, na_values=[""])


def write_sqlite(root):
    destination = Path(root) / "results.sqlite"
    if destination.exists():
        raise FileExistsError(destination)
    temp = destination.with_suffix(".tmp")
    with closing(sqlite3.connect(temp)) as conn:
        for table, frame in outputs(root):
            # SQLite stores fixed-precision Engine 3 monetary fields as exact decimal text.
            if table in ("engine2_mac2","engine3_mac2"):
                import decimal
                for name in frame.columns:
                    if any(isinstance(v,decimal.Decimal) for v in frame[name].dropna().head(1)):
                        frame[name] = frame[name].map(lambda v: str(v) if pd.notna(v) else None)
            frame.to_sql(table,conn,index=False,if_exists="fail")
        conn.executescript("CREATE INDEX forecast_lookup ON point_forecasts(account_id, target, fold, model, h);")
        conn.commit()
    temp.replace(destination)
    return destination


def write_athena(root, config, prefix):
    """Publish to a new dedicated namespace and S3 prefix. Called only when requested."""
    import boto3
    import pyarrow as pa

    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", prefix):
        raise ValueError("table prefix must be lower-case SQL identifier")
    base = urlsplit(config["publication_s3"])
    if base.scheme != "s3" or not base.netloc or not base.path.strip("/"):
        raise ValueError("publication_s3 must name a dedicated non-root S3 path")
    s3 = boto3.client("s3",region_name=config["region"])
    glue = boto3.client("glue",region_name=config["region"])
    base_key = base.path.strip("/") + "/" + prefix
    tables = list(outputs(root))
    for table, _ in tables:
        try:
            glue.get_table(DatabaseName=config["database"],Name=prefix+"_"+table)
        except glue.exceptions.EntityNotFoundException:
            continue
        raise FileExistsError(prefix+"_"+table)
    if s3.list_objects_v2(Bucket=base.netloc,Prefix=base_key+"/",MaxKeys=1).get("KeyCount",0):
        raise FileExistsError(base_key)
    for table, frame in tables:
        arrow = pa.Table.from_pandas(frame,preserve_index=False)
        # Preserve the original Decimal(24,8) schema, including all-null optional columns.
        if table in ("engine2_mac2","engine3_mac2"):
            arrow = pq.read_table(Path(root) / FILES[table])
        fields = [{"Name":f.name,"Type":athena_type(f.type)} for f in arrow.schema]
        key = f"{base_key}/{table}"
        buffer = pa.BufferOutputStream()
        pq.write_table(arrow,buffer,compression="snappy")
        s3.put_object(Bucket=base.netloc,Key=key+"/part-000.parquet",Body=buffer.getvalue().to_pybytes())
        glue.create_table(DatabaseName=config["database"],TableInput={
            "Name":prefix+"_"+table,"TableType":"EXTERNAL_TABLE","Parameters":{"EXTERNAL":"TRUE","classification":"parquet"},
            "StorageDescriptor":{"Columns":fields,"Location":f"s3://{base.netloc}/{key}/",
            "InputFormat":"org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
            "OutputFormat":"org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat",
            "SerdeInfo":{"SerializationLibrary":"org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"}}})
    return [prefix+"_"+table for table,_ in tables]


def athena_type(dtype):
    import pyarrow.types as t

    if t.is_decimal(dtype):
        return f"decimal({dtype.precision},{dtype.scale})"
    if t.is_floating(dtype):
        return "double"
    if t.is_integer(dtype):
        return "bigint" if dtype.bit_width == 64 else "int"
    if t.is_boolean(dtype):
        return "boolean"
    if t.is_date(dtype):
        return "date"
    return "string"
