"""Content-addressed daily prepared shards, shared between runs in one workspace."""
import hashlib
import os
from datetime import date
from pathlib import Path
from uuid import uuid4

import polars as pl


def prepare_days(root, signatures, fetch, verify):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entries = {}
    for row in signatures:
        day = date.fromisoformat(row["day"]).isoformat()
        count = int(row["rows_count"])
        token = hashlib.sha256(f'{day}/{count}/{row["signature"]}'.encode()).hexdigest()
        entries[day] = (root / (token+".parquet"), count)
    if not entries:
        raise ValueError("Empty prepared calendar")
    missing = [day for day, (path, _) in entries.items() if not path.exists()]
    if missing:
        frame = fetch(sorted(missing))
        parts = {key[0]: value for key, value in frame.partition_by("date", as_dict=True).items()}
        if set(parts) != set(missing) or any(len(parts[d]) != entries[d][1] for d in missing):
            raise ValueError("Prepared daily counts changed during extraction")
        if verify() != signatures:
            raise ValueError("Source changed during preparation; start a new run")
        for day, part in parts.items():
            path = entries[day][0]
            tmp = path.with_suffix("."+uuid4().hex+".tmp")
            try:
                part.drop("load_date").write_parquet(tmp, compression="zstd")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
    print(f"Preparación · {len(entries)} días · {len(missing)} exportados · "
          f"{len(entries)-len(missing)} reutilizados", flush=True)
    return pl.scan_parquet([p for p, _ in entries.values()]).collect()
