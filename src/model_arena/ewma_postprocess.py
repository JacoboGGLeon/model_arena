"""Persist EWMA history, forecast bands and events before serving Fast."""
from contextlib import closing
from pathlib import Path
import json,sqlite3
import pandas as pd
import numpy as np
from ._mac_runtime.observatorio_athena.experimental_ewma import apply_ewma


def prepare(path,span=20,multiplier=2.,force=False):
    path=Path(path)
    with closing(sqlite3.connect(path)) as conn:
        tables=set(pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'",conn).name)
        if 'ewma_postprocess' in tables and not force:
            old=pd.read_sql_query('SELECT * FROM ewma_postprocess',conn)
            if len(old) and old.iloc[0]['span']==span and old.iloc[0]['multiplier']==multiplier:return
        history=pd.read_sql_query('SELECT * FROM history',conn)
        raw=pd.read_sql_query('SELECT * FROM daily_raw',conn)
        inventory=pd.read_sql_query('SELECT * FROM inventory',conn).set_index('account_id')
        model=raw[raw.model.eq('original50')].copy()
        baseline=raw[raw.model.eq('persistencia')].copy()
        keys=['account_id','target','date','fold']
        d=model.rename(columns={'q025':'model_q025','q50':'model_q50','q975':'model_q975'})
        d=d.merge(baseline[keys+['q025','q50','q975']].rename(columns={'q025':'baseline_q025','q50':'baseline_q50','q975':'baseline_q975'}),on=keys,validate='one_to_one')
        grouped={aid:g for aid,g in history.groupby('account_id',sort=False)}
        histories=[];forecasts=[];events=[]
        for aid,g in d.groupby('account_id',sort=False):
            h,w,e=apply_ewma(grouped[aid],g,span,multiplier,'model')
            _,w,b=apply_ewma(grouped[aid],w,span,multiplier,'baseline')
            histories.append(h)
            for source,prefix,actual in [('original50','model',e),('persistencia','baseline',b)]:
                f=w.rename(columns={prefix+'_q025':'q025',prefix+'_q50':'q50',prefix+'_q975':'q975'}).copy()
                f['model']=source
                forecasts.append(f)
                neutral=w[['account_id','date','target','fold','observed']].copy()
                neutral=neutral.assign(lower=w[prefix+'_q025'],upper=w[prefix+'_q975'],has_alert=False,
                    severity='NO_EVALUADO',reasons='Sin observado o referencia suficiente',overdraft=False)
                e=pd.concat([actual,neutral],ignore_index=True).drop_duplicates(keys)
                e['source']=source
                for name in ['currency','taxonomy','budget','cohort']:e[name]=inventory.loc[aid,name]
                e['percentage']=np.nan
                events.append(e)
        h=pd.concat(histories,ignore_index=True)
        # Preserve accounts with history but no forecast in this publication.
        rest=history[~history.account_id.isin(d.account_id)]
        if not rest.empty:
            from ._mac_runtime.observatorio_athena.history_bands import ewma_reference
            rest=rest.copy()
            for _,g in rest.groupby(['account_id','target']):
                g=g.sort_values('date');ref=ewma_reference(g.observed.to_numpy(),span)
                rest.loc[g.index,'hist_lower']=ref.center.to_numpy()-multiplier*ref.sigma.to_numpy()
                rest.loc[g.index,'hist_upper']=ref.center.to_numpy()+multiplier*ref.sigma.to_numpy()
            h=pd.concat([h,rest],ignore_index=True)
        f=pd.concat(forecasts,ignore_index=True)
        keep=list(raw.columns)+['ewma_width_source']
        f=f[[c for c in keep if c in f]].copy()
        e=pd.concat(events,ignore_index=True)
        for table in [h,f,e]:
            for name in ['date','origin']:
                if name in table:table[name]=pd.to_datetime(table[name]).dt.strftime('%Y-%m-%d')
        h.to_sql('history_ewma',conn,index=False,if_exists='replace')
        f.to_sql('daily_ewma_raw',conn,index=False,if_exists='replace')
        e.to_sql('events_ewma',conn,index=False,if_exists='replace')
        pd.DataFrame([dict(span=span,multiplier=multiplier,method='EWMA causal',calibration='experimental; prior-error pool or historical proxy',generated_at=pd.Timestamp.now(tz='UTC').isoformat())]).to_sql('ewma_postprocess',conn,index=False,if_exists='replace')
        conn.executescript('CREATE INDEX IF NOT EXISTS ewma_history_lookup ON history_ewma(account_id,date); CREATE INDEX IF NOT EXISTS ewma_daily_lookup ON daily_ewma_raw(account_id,model,fold,date,target); CREATE INDEX IF NOT EXISTS ewma_event_lookup ON events_ewma(source,account_id,fold,date);')
        conn.commit()
    print('EWMA persisted:',path,flush=True)


def prepare_all(base):
    base=Path(base)
    paths=[base/'runs/ada-0110-original-50/fast/fast.sqlite']
    paths+=sorted((base/'runs').glob('*/fast/*.sqlite'))
    for path in dict.fromkeys(paths):
        if '.tmp' not in path.name:
            prepare(path)
            from .ewma_mac_postprocess import prepare as prepare_mac
            prepare_mac(base,path)


if __name__=='__main__':
    import sys
    prepare_all(sys.argv[1])
