"""Materialize completed experimental forecasts for the original Fast layout."""
from pathlib import Path
import json,sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
from .mac_experiment_data import read_sqlite,KEY,DATE,TAX,SIGN,VALUES
from .mac_fast_local import budget
from .mad import mad_envelopes
from ._mac_runtime.observatorio_athena.schemas import SCHEMAS


def build(base,run,model=None,*,panel=None,fx=None):
    base,run=Path(base),Path(run)
    forecast_path=run/model/'point_forecasts.parquet' if False else run/'point_forecasts.parquet'
    cfg=json.loads((run/'plan.json').read_text())
    percentile=cfg.get('trainer')=='ada_x3'
    backtest=cfg.get('trainer') in ('backtest_x3','ada_x3')
    final=cfg.get('trainer')=='final_x3'
    if final:
        paths=[run/(model+'_'+t)/'point_forecasts.parquet' for t in ['saldo','variacion']]
        forecasts=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
        key=run.name+'-'+model
    elif backtest:
        paths=[run/model/'point_forecasts.parquet']
        forecasts=pd.read_parquet(paths[0])
        key=run.name+'-'+model
    else:
        paths=[forecast_path];forecasts=pd.read_parquet(forecast_path)
        forecasts=forecasts[forecasts.model.ne('persistencia')].copy();key=run.name
    out=run/'fast'/((model or 'joint')+'.sqlite');out.parent.mkdir(exist_ok=True)
    manifest=out.with_suffix('.json')
    stamp=[p.stat().st_mtime_ns for p in paths]
    if manifest.exists() and json.loads(manifest.read_text()).get('stamp')==stamp:return out
    template=base/'runs/ada-0110-original-50/fast/fast.sqlite'
    data=Path(cfg['data_dir']) if cfg.get('data_dir') else (base/'bundle/data' if (base/'bundle/data').exists() else base/'data')
    raw=read_sqlite(data/'mac_input.sqlite')
    ids=forecasts.account_id.unique()
    if cfg.get('trainer')!='ada_x3':raw=raw[raw[KEY].isin(ids)].copy()
    metadata=pd.read_parquet(data/'engine1_metadata.parquet').set_index('account_id')
    raw[TAX]=raw[KEY].map(metadata.taxonomy);raw[SIGN]=raw[KEY].map(metadata.sign)
    inventory=raw.groupby(KEY).tail(1)[[KEY,'currency_id',TAX,SIGN]].rename(columns={KEY:'account_id','currency_id':'currency',TAX:'taxonomy',SIGN:'sign'})
    inventory['observations']=inventory.account_id.map(raw.groupby(KEY).size())
    inventory['budget']=inventory.account_id.map(raw.groupby(KEY)[VALUES[0]].apply(lambda x:budget(x.to_numpy())))
    inventory['cohort']=np.where(inventory.account_id.isin(ids),'Con pronóstico','Solo historial')
    identity=inventory.set_index('account_id')
    history=raw[[KEY,DATE,*VALUES]].rename(columns={KEY:'account_id',DATE:'date',VALUES[0]:'saldo',VALUES[1]:'variacion'}).melt(id_vars=['account_id','date'],var_name='target',value_name='observed')
    f=forecasts.copy();f['forecast']=f.forecast.astype('float64');f['model']='original50';f['candidate']=model or cfg.get('model',key);f['input']=cfg.get('input','X2')
    for name in ['currency','taxonomy','sign','budget']:
        f[name]=f.account_id.map(identity[name])
    baseline=f.copy();baseline['model']='persistencia'
    histories={aid:g.sort_values(DATE) for aid,g in raw.groupby(KEY,sort=False)}
    for (aid,target,origin),g in f.groupby(['account_id','target','origin']):
        h=histories[aid];h=h[h[DATE]<=origin]
        balance=h[VALUES[0]].to_numpy()[-20:]
        b=np.repeat(h[VALUES[0]].iloc[-1] if target=='saldo' else 0.,len(g))
        baseline.loc[g.index,'forecast']=b
        if 'lower' not in forecasts and not percentile:
            bounds=mad_envelopes(g.sort_values('h').forecast.to_numpy()[None,:,None,None],balance[None],target=target,window=20,multiplier=2.)[0,:,0]
            f.loc[g.sort_values('h').index,'lower']=bounds[:,0];f.loc[g.sort_values('h').index,'upper']=bounds[:,2]
        if not percentile:
            bounds=mad_envelopes(b[None,:,None,None],balance[None],target=target,window=20,multiplier=2.)[0,:,0]
            baseline.loc[g.index,'lower']=bounds[:,0];baseline.loc[g.index,'upper']=bounds[:,2]
    if percentile:
        f['lower']=np.nan;f['upper']=np.nan;baseline['lower']=np.nan;baseline['upper']=np.nan
    daily=pd.concat([f,baseline],ignore_index=True).rename(columns={'forecast':'q50','lower':'q025','upper':'q975'})
    if percentile:
        from .percentile_postprocess import forecast_bands
        daily=forecast_bands(history,daily)
    report_root=run/'fast'/((model or 'joint')+('-percentiles-mac' if percentile else '-mad-mac')) if backtest else run
    if backtest:
        report_root.mkdir(exist_ok=True)
        from .mac_experiment import Panel
        from .mac_experiment_alerts import alert_report
        from .mac_experiment_metrics import report
        panel=panel or Panel(raw,data/'calendar_ada_exact.parquet','cpu')
        evaluated=daily.rename(columns={'q50':'forecast','q025':'lower','q975':'upper'}).copy()
        evaluated['gl_account_id']=evaluated.account_id.map(raw.groupby(KEY).tail(1).set_index(KEY).gl_account_id)
        evaluated=evaluated.sort_values(['model','account_id','target','fold','h'])
        for (_,aid,target,origin),g in evaluated.groupby(['model','account_id','target','origin'],sort=False):
            anchor=histories[aid].loc[lambda h:h[DATE].le(origin),VALUES[0]].iloc[-1] if target=='saldo' else 0.
            for name,outcol in [('forecast','predicted_movement'),('observed','observed_movement')]:
                evaluated.loc[g.index,outcol]=np.diff(np.r_[anchor,g[name].to_numpy()]) if target=='saldo' else g[name].to_numpy()
        scored=evaluated[evaluated.observed.notna()|evaluated.fold.eq('FUTURO')]
        alert_report(scored,panel,report_root,fx=fx,require_complete_fx=fx is None)
        report(scored,panel,report_root)
        metrics=pd.read_parquet(report_root/'mac2_metrics_by_account.parquet')
        summary=[]
        for keys,g in metrics.groupby(['model','target','currency','fold']):
            summary.append(dict(zip(['model','target','currency','fold'],keys))|dict(n=int(g.n.sum()),
                rmse=float(np.sqrt(np.average(g.mse,weights=g.n))),mae=float(np.average(g.mae,weights=g.n)),
                sesgo=float(np.average(g.sesgo,weights=g.n)),
                error_magnitud=float(np.average(g.error_magnitud,weights=g.n)),
                acierto_direccion=float(np.average(g.acierto_direccion,weights=g.n))))
        pd.DataFrame(summary).to_csv(run/'fast'/(model+'-metrics.csv'),index=False)
    events_path=report_root/'fast_events.parquet'
    events=pd.read_parquet(events_path) if events_path.exists() and not final else pd.DataFrame(columns=SCHEMAS['events'].names)
    if not events.empty:events['source']=np.where(events.source.eq('persistencia'),'persistencia','original50')
    neutral=daily[['account_id','currency','taxonomy','date','target','fold','model','observed','budget']].rename(columns={'model':'source'})
    neutral=neutral.assign(severity='OK',reasons='',has_alert=False,overdraft=False,cohort='seen',lower=np.nan,upper=np.nan,percentage=np.nan)
    neutral.loc[neutral.observed.isna(),['severity','reasons']]=['NO_EVALUADO','Sin observado futuro']
    if backtest:
        known_fx=neutral.currency.eq('MXP')
        if fx is not None:
            rates=pd.read_parquet(fx);keys=set(zip(rates.date.astype(str),rates.currency))
            known_fx|=pd.Series(list(zip(neutral.date.astype(str),neutral.currency)),index=neutral.index).isin(keys)
        neutral.loc[neutral.observed.notna() & ~known_fx,['severity','reasons']]=['NO_EVALUADO','Sin FX oficial para ejecutar MAC']
    events=pd.concat([events,neutral],ignore_index=True).drop_duplicates(['account_id','date','target','fold','source'])
    candidates=pd.DataFrame([dict(candidate=f.candidate.iloc[0],input=f.input.iloc[0],parameters_json=json.dumps(cfg))])
    winners=f[['account_id','target','candidate']].drop_duplicates().assign(selection_source='HPO global por modelo/objetivo' if cfg.get('mode')=='hpo' else 'Configuración fija')
    if backtest:
        learning=pd.read_parquet(run/model/'learning.parquet').assign(candidate=f.candidate.iloc[0],validation=np.nan)
    elif final:
        learning=pd.concat([pd.read_parquet(run/(model+'_'+t)/'learning.parquet').assign(candidate=f.candidate.iloc[0],fold='FUTURO',validation=np.nan) for t in ['saldo','variacion']])
    else:
        learning=pd.read_parquet(run/'learning.parquet').copy()
        if 'target' not in learning:learning['target']='conjunto'
        learning['candidate']=f.candidate.iloc[0]
        if 'validation' not in learning:learning['validation']=np.nan
    learning['model']='original50'
    tmp=out.with_suffix('.tmp.sqlite')
    has_template=template.exists()
    with closing(sqlite3.connect(template if has_template else ':memory:')) as source,closing(sqlite3.connect(tmp)) as conn:
        if has_template:source.backup(conn)
        else:
            for table,schema in [('engine2_mac2',SCHEMAS['engine2']),('engine3_mac2',SCHEMAS['engine3'])]:
                schema.empty_table().to_pandas().to_sql(table,conn,index=False,if_exists='replace')
            pd.DataFrame(columns=['model','target','currency','fold','account_id','n','mape_n','smape_n','mape','smape','mae','mse','rmse','sesgo','error_magnitud','acierto_direccion','cruces_banda']).to_sql('mac2_metrics_by_account',conn,index=False)
            pd.DataFrame(columns=['model','target','currency']).to_sql('test_summary',conn,index=False)
        for table in ['history_ewma','daily_ewma_raw','events_ewma','events_ewma_crossings','engine3_ewma_mac2','ewma_postprocess']:
            conn.execute('DROP TABLE IF EXISTS '+table)
        for table in ['engine2_mac2','engine3_mac2','mac2_metrics_by_account','test_summary']:
            conn.execute('DELETE FROM '+table)
        metric=report_root/'mac2_metrics_by_account.parquet'
        if metric.exists() and not final:
            m=pd.read_parquet(metric);m['model']=np.where(m.model.eq('persistencia'),'persistencia','original50');m.to_sql('mac2_metrics_by_account',conn,index=False,if_exists='replace')
        if backtest:
            for table in ['engine2_mac2','engine3_mac2']:
                source_file=report_root/(table+'.parquet')
                if source_file.exists():
                    official=pd.read_parquet(source_file)
                    for col in official.select_dtypes(include=['object','string']):
                        official[col]=official[col].map(lambda value:str(value) if pd.notna(value) else None)
                    official.to_sql(table,conn,index=False,if_exists='replace')
        for name,df in dict(inventory=inventory,history=history,daily_raw=daily,events=events,original_candidates=candidates,original_winners=winners,learning=learning).items():df.to_sql(name,conn,index=False,if_exists='replace')
        conn.executescript('CREATE INDEX IF NOT EXISTS history_account ON history(account_id,date); CREATE INDEX IF NOT EXISTS daily_account ON daily_raw(account_id,model,fold);')
        conn.commit()
    tmp.replace(out)
    protocol=('X3 · '+str(len(ids))+' cuentas · '+('HPO' if cfg.get('mode')=='hpo' else 'configuración fija')+' · F1–F3 y Horizonte') if cfg.get('trainer')=='ada_x3' else ('X3 · 1000 cuentas · configuración fija · evaluación F1–F3 · Horizonte final conservado' if backtest else ('X3 · ajuste final · 1000 cuentas · Sin evaluación fuera de muestra · Bandas MAD derivadas para visualización' if final else 'TFT conjunto · '+f.input.iloc[0]+' · Triplete · F1–F3 y FUTURO'))
    manifest.write_text(json.dumps(dict(name=key,protocol=protocol,base_band_method='Percentiles' if percentile else 'MAD',default_band_method='EWMA',folds=[x for x in ['F1','F2','F3','TEST','FUTURO'] if x in f.fold.unique()],stamp=stamp),indent=2))
    return out


def publish_all(base):
    base=Path(base);result=[]
    for name in ['tft-x1-triplete-100','tft-x2-triplete-100','final-x3-rmse-1000','backtest-x3-rmse-1000']:
        root=base/'runs'/name
        if not (root/'status.json').exists():continue
        if json.loads((root/'status.json').read_text()).get('state')!='COMPLETE':continue
        cfg=json.loads((root/'plan.json').read_text())
        for model in cfg['models'] if cfg.get('trainer') in ('final_x3','backtest_x3') else [None]:result.append(str(build(base,root,model)))
    from .ewma_postprocess import prepare
    from .ewma_mac_postprocess import prepare as prepare_mac
    for snapshot in result:
        prepare(snapshot)
        prepare_mac(base,snapshot)
    original=base/'runs/ada-0110-original-50/fast/fast.sqlite'
    prepare(original)
    prepare_mac(base,original)
    return result
