"""Build the local Fast snapshot from frozen history and completed results."""
from contextlib import closing
import itertools
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .mac_experiment_data import DATE, KEY, SIGN, TAX, VALUES, fingerprint, read_sqlite
from .mac_experiment_storage import outputs


def budget(values):
    windows = np.lib.stride_tricks.sliding_window_view(values,3)
    if not len(windows):
        return 1
    patterns = np.argsort(windows,axis=1,kind="stable")
    weights = windows.var(axis=1)
    mass = np.array([weights[np.all(patterns==item,axis=1)].sum()
                     for item in itertools.permutations(range(3))])
    if mass.sum() == 0:
        return 1
    p = mass[mass>0]/mass.sum()
    return min(10,int((-np.sum(p*np.log(p))/np.log(6))*10)+1)


def prepare(source, run, out):
    import json
    root = Path(run)
    frame = read_sqlite(source)
    meta = json.loads((root/"run.json").read_text(encoding="utf-8"))
    if fingerprint(frame) != meta["input_sha256"]:
        raise ValueError("History does not match the experiment snapshot")
    forecast = pd.read_parquet(root/"point_forecasts.parquet")
    inventory = frame.groupby(KEY).tail(1)[[KEY,"currency_id",TAX,SIGN]].rename(columns={
        KEY:"account_id","currency_id":"currency",TAX:"taxonomy",SIGN:"sign"})
    inventory["observations"] = inventory.account_id.map(frame.groupby(KEY).size())
    prefix = frame[frame[DATE]<=meta["cuts"]["F1"][0]]
    inventory["budget"] = inventory.account_id.map(prefix.groupby(KEY)[VALUES[0]].apply(lambda x:budget(x.to_numpy()) if len(x)>=3 else 1))
    inventory["cohort"] = np.where(inventory.account_id.isin(forecast.account_id),"Con pronóstico","Solo historial")
    hist = frame[[KEY,DATE,*VALUES]].rename(columns={KEY:"account_id",DATE:"date",VALUES[0]:"saldo",VALUES[1]:"variacion"})
    history = hist.melt(id_vars=["account_id","date"],var_name="target",value_name="observed")
    daily = forecast.rename(columns={"forecast":"q50","lower":"q025","upper":"q975"})
    daily["input"] = "X3"
    daily["candidate"] = daily.model+"_"+daily.candidate.astype(str)
    events = pd.read_parquet(root/"fast_events.parquet")
    budgets = inventory.set_index("account_id").budget
    events["budget"] = events.account_id.map(budgets)
    # Neutral rows keep accounts with no alerts available for inspection.
    neutral = daily[["account_id","currency","taxonomy","date","target","fold","model","observed"]].rename(columns={"model":"source"})
    neutral = neutral[neutral.fold!="FUTURO"].assign(severity="OK",reasons="",has_alert=False,overdraft=False,
                         cohort="seen",lower=np.nan,upper=np.nan,percentage=np.nan)
    neutral["budget"] = neutral.account_id.map(budgets)
    event_keys = ["account_id","date","target","fold","source"]
    event_rows = pd.concat([events,neutral],ignore_index=True).drop_duplicates(event_keys)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    with closing(sqlite3.connect(temp)) as conn:
        for name, table in dict(inventory=inventory,history=history,daily_raw=daily,events=event_rows).items():
            table.to_sql(name,conn,index=False,if_exists="fail")
        for name, table in outputs(root):
            if name in ("test_summary","engine2_mac2","engine3_mac2","engine3_scope","mac2_metrics_by_account","learning"):
                if name.startswith(("engine2_mac2","engine3_mac2")):
                    for col in table.select_dtypes(include="object"):
                        table[col] = table[col].map(lambda x:str(x) if pd.notna(x) else None)
                table.to_sql(name,conn,index=False,if_exists="fail")
        conn.executescript("""
        CREATE INDEX history_account ON history(account_id,date);
        CREATE INDEX daily_account ON daily_raw(account_id,model,fold);
        CREATE INDEX events_account ON events(source,account_id,date);
        """)
        conn.commit()
    temp.replace(out)
    return out
