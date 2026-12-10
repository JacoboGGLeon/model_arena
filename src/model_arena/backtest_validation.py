"""Verify the saved native publication, independently of its Streamlit rendering."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


def validate(base, root):
    base, root = Path(base), Path(root)
    plan = json.loads((root/'plan.json').read_text())
    lineage = json.loads((root/'lineage.json').read_text())
    rows = []
    for model in plan['models']:
        snapshot = root/'fast'/(model+'.sqlite')
        with closing(sqlite3.connect(snapshot)) as conn:
            raw = pd.read_sql_query('SELECT * FROM daily_raw',conn)
            ewma = pd.read_sql_query('SELECT * FROM daily_ewma_raw',conn)
            events = pd.read_sql_query('SELECT * FROM events_ewma',conn)
            scope = pd.read_sql_query('SELECT * FROM ewma_postprocess',conn).iloc[0]
        keys = ['account_id','target','fold','date','model']
        assert not raw.duplicated(keys).any()
        assert not ewma.duplicated(keys).any()
        raw, ewma = raw.sort_values(keys).reset_index(drop=True), ewma.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(raw[keys],ewma[keys])
        np.testing.assert_array_equal(raw.q50,ewma.q50)
        rounding=32*np.finfo(float).eps*np.maximum(1,np.maximum(ewma.q025.abs(),ewma.q975.abs()))
        assert (((ewma.q025+ewma.q975)/2-ewma.q50).abs() <= rounding).all()
        assert ewma[['q025','q975']].notna().all().all()
        assert (ewma.q025 <= ewma.q975).all()
        assert set(raw.fold)=={'F1','F2','F3','FUTURO'}
        known = raw[raw.fold.ne('FUTURO')]
        assert (pd.to_datetime(known.date)>pd.to_datetime(known.origin)).all()
        for fold in plan['folds']:
            g = raw[raw.fold.eq(fold['fold'])]
            assert set(g.origin)=={fold['origin']}
            assert g.date.min()==fold['first'] and g.date.max()==fold['last']
        future = events[events.fold.eq('FUTURO')]
        assert future.has_alert.sum()==0 and future.overdraft.sum()==0
        assert future.severity.eq('NO_EVALUADO').all()
        actual = events[events.observed.notna()]
        assert len(actual)>0 and scope.evaluated_rows>0 and scope.mac_rules
        for target in plan['targets']:
            source = base/'runs'/plan['source_run']/(model+'_'+target)/'point_forecasts.parquet'
            assert hashlib.sha256(source.read_bytes()).hexdigest()==lineage[model+'_'+target]
            original = pd.read_parquet(source).sort_values(['account_id','h'])
            saved = raw[raw.model.eq('original50') & raw.target.eq(target) & raw.fold.eq('FUTURO')].sort_values(['account_id','h'])
            np.testing.assert_array_equal(original.forecast.to_numpy(dtype=float),saved.q50.to_numpy())
        grouped = raw.groupby(['model','target','fold']).agg(accounts=('account_id','nunique'),rows=('h','size'))
        for (source,target,fold),counts in grouped.iterrows():
            if fold=='FUTURO':
                expected=1000
            else:
                participation=pd.read_parquet(root/fold/(model+'_'+target)/'participation.parquet')
                expected=int(participation.forecast_eligible.sum())
            assert counts.accounts==expected and counts.rows==expected*20
        coverage={fold:int(raw.loc[raw.fold.eq(fold),'account_id'].nunique()) for fold in ['F1','F2','F3','FUTURO']}
        rows.append(dict(model=model,accounts=int(raw.account_id.nunique()),folds='F1/F2/F3/FUTURO',
            accounts_F1=coverage['F1'],accounts_F2=coverage['F2'],accounts_F3=coverage['F3'],accounts_FUTURO=coverage['FUTURO'],forecast_rows=len(raw),
            evaluated_rows=int(scope.evaluated_rows),missing_fx_rows=int(scope.missing_fx_rows),
            ewma_alert_events=int(events.has_alert.sum()),ewma_overdraft_events=int(events.overdraft.sum()),
            final_forecast_unchanged=True))
    result = pd.DataFrame(rows)
    result.to_csv(root/'verification.csv',index=False)
    return result
