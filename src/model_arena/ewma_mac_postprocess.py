"""Evaluate persisted EWMA bands through the original MAC 2 rule port."""
from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np
from .mac_experiment_data import read_sqlite,KEY,TAX,SIGN
from .mac_experiment import Panel
from .mac_experiment_alerts import alert_report


def prepare(base,snapshot,force=False,*,data=None,fx=None,panel=None):
    base,snapshot=Path(base),Path(snapshot)
    data=Path(data) if data else (base/'bundle/data' if (base/'bundle/data').exists() else base/'data')
    with closing(sqlite3.connect(snapshot)) as conn:
        names=set(pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'",conn).name)
        meta=pd.read_sql_query('SELECT * FROM ewma_postprocess',conn)
        if 'mac_rules' in meta and not force:return
        d=pd.read_sql_query('SELECT * FROM daily_ewma_raw',conn).rename(columns={'q50':'forecast','q025':'lower','q975':'upper'})
        inventory=pd.read_sql_query('SELECT * FROM inventory',conn).set_index('account_id')
        root=snapshot.parent/(snapshot.stem+'-ewma-mac');root.mkdir(exist_ok=True)
        known=d[d.observed.notna() & d.fold.ne('FUTURO')]
        if len(known):
            raw=read_sqlite(data/'mac_input.sqlite');raw=raw[raw[KEY].isin(d.account_id)]
            pinned=pd.read_parquet(data/'engine1_metadata.parquet').set_index('account_id')
            raw[TAX]=raw[KEY].map(pinned.taxonomy);raw[SIGN]=raw[KEY].map(pinned.sign)
            identity=raw.groupby(KEY).tail(1).set_index(KEY)
            d['gl_account_id']=d.account_id.map(identity.gl_account_id)
            panel=panel or Panel(raw,data/'calendar_ada_exact.parquet','cpu')
            alert_report(d[d.observed.notna()|d.fold.eq('FUTURO')],panel,root,fx=fx,require_complete_fx=fx is None)
            actual=pd.read_parquet(root/'fast_events.parquet')
        else:
            actual=pd.DataFrame()
        neutral=d[['account_id','currency','taxonomy','date','target','fold','model','observed','lower','upper']].rename(columns={'model':'source'}).copy()
        neutral=neutral.assign(has_alert=False,overdraft=False,severity='NO_EVALUADO',reasons='Sin observado futuro',percentage=np.nan)
        known_fx=neutral.currency.eq('MXP')
        if fx is not None:
            rates=pd.read_parquet(fx);keys=set(zip(rates.date.astype(str),rates.currency))
            known_fx|=pd.Series(list(zip(neutral.date.astype(str),neutral.currency)),index=neutral.index).isin(keys)
        eligible=neutral.observed.notna() & known_fx
        neutral.loc[eligible,['severity','reasons']]=['OK','']
        neutral.loc[neutral.observed.notna() & ~known_fx,'reasons']='Sin FX oficial para ejecutar MAC'
        result=pd.concat([actual,neutral],ignore_index=True).drop_duplicates(['account_id','date','target','fold','source'])
        for name in ['currency','taxonomy','budget','cohort']:result[name]=result.account_id.map(inventory[name])
        result.date=pd.to_datetime(result.date).dt.strftime('%Y-%m-%d')
        if 'events_ewma_crossings' not in names:conn.execute('CREATE TABLE events_ewma_crossings AS SELECT * FROM events_ewma')
        result.to_sql('events_ewma',conn,index=False,if_exists='replace')
        engine=root/'engine3_mac2.parquet'
        if engine.exists():
            official=pd.read_parquet(engine)
            for col in official.select_dtypes(include=['object','string']):official[col]=official[col].map(lambda v:str(v) if pd.notna(v) else None)
        else:official=pd.read_sql_query('SELECT * FROM engine3_mac2 WHERE 0',conn)
        official.to_sql('engine3_ewma_mac2',conn,index=False,if_exists='replace')
        meta['mac_rules']='OriginalMacRules / MAC 2'
        meta['evaluated_rows']=int(eligible.sum())
        meta['missing_fx_rows']=int((neutral.observed.notna() & ~known_fx).sum())
        meta['pending_future_rows']=int(neutral.observed.isna().sum())
        meta.to_sql('ewma_postprocess',conn,index=False,if_exists='replace')
        conn.executescript('CREATE INDEX IF NOT EXISTS ewma_event_lookup ON events_ewma(source,account_id,fold,date);')
        conn.commit()
    print('EWMA MAC evaluated:',snapshot,'rows',int(eligible.sum()),flush=True)


def prepare_all(base):
    for path in sorted((Path(base)/'runs').glob('*/fast/*.sqlite')):
        if '.tmp' not in path.name:prepare(base,path)


if __name__=='__main__':
    import sys
    prepare_all(sys.argv[1])
