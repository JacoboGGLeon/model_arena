import json
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
import pytest
import torch
from model_arena.ada import ADADataset,ADARun
from model_arena.ada_config import ADAConfig
from model_arena.ada_cache import CachedPanel,windows
from model_arena.ada_training import Task
from model_arena.ada_models import network
from model_arena.percentile_postprocess import forecast_bands


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    root=tmp_path_factory.mktemp('ada')
    dates=pd.bdate_range('2025-01-01',periods=160).strftime('%Y-%m-%d')
    pd.DataFrame({'fecha':dates,'día de cobro de quincena':(np.arange(160)%10==0).astype(int),
                  'festivo':(np.arange(160)%23==0).astype(int)}).to_parquet(root/'calendar.parquet',index=False)
    frames=[]
    for i in range(5):
        balance=1000+i*100+np.arange(140)*2+np.sin(np.arange(140)/3+i)*20
        ccy='USD' if i==4 else 'MXP'
        frames.append(pd.DataFrame(dict(cross_key_id=str(1000+i)+ccy,cutoff_date=dates[:140],currency_id=ccy,gl_account_id=str(1000+i),
            gl_account_hist_behaviour_type='cuentas_entrenamiento' if i<3 else 'cuentas_atipicos',classification_account_type='positiva',
            gl_mthly_ab_mxn_amount=balance,prev_day_bal_cbl_vary_amount=np.r_[0,np.diff(balance)],fx=1. if ccy=='MXP' else 20.)))
    frame=pd.concat(frames,ignore_index=True)
    frame.loc[frame.currency_id.eq('USD')&frame.cutoff_date.eq(dates[90]),'fx']=np.nan
    frame.to_parquet(root/'input.parquet',index=False)
    source={'kind':'parquet','path':str(root/'input.parquet')}
    dataset=ADADataset.create(root/'dataset',source=source,calendar_path=root/'calendar.parquet').prepare()
    result={}
    for mode in ['fixed','hpo']:
        cfg=ADAConfig(source=source,mode=mode,epochs=1,hpo_trials=1,hpo_epochs=1,device='cpu',cpu_threads=2,batch_size=32,samples_per_epoch=32)
        run=ADARun.create(root/'runs'/mode,config=cfg,dataset=dataset).run_all()
        assert run.status()['state']=='COMPLETE'
        result[mode]=run
    return result


def test_only_three_models_full_universe_and_ewma_default():
    source={'kind':'parquet','path':'input.parquet'}
    cfg=ADAConfig(source=source)
    assert cfg.default_band_method=='EWMA' and cfg.bands==('Percentiles','EWMA')
    assert cfg.plan()['hpo_fold_fits']==0
    assert ADAConfig(source=source,mode='hpo').plan()['hpo_fold_fits']==270
    with pytest.raises(ValueError):ADAConfig(source=source,models=('nhits',))
    with pytest.raises(ValueError):ADAConfig(source=source|{'account_limit':1000})


def test_atypical_accounts_are_forecast_but_never_fitted(completed):
    run=completed['fixed'];panel=CachedPanel(run.dataset.path)
    for fold in panel.cuts():
        for target in ['saldo','variacion']:
            d=pd.read_parquet(run.dataset.path/'cache'/fold['fold']/target/'participation.parquet')
            assert d.loc[d.taxonomy.eq('cuentas_atipicos'),'training_windows'].eq(0).all()
            assert d.forecast_eligible.all()
    for model in run.config.models:
        d=pd.read_parquet(run.path/model/'point_forecasts.parquet')
        assert d.account_id.nunique()==5 and d.fold.nunique()==4 and len(d)==5*20*2*4


def test_both_band_methods_preserve_points_and_fx_is_evaluated_per_close(completed):
    for run in completed.values():
        for model in run.config.models:
            assert not list((run.path/'fast').glob('*mad*'))
            with closing(sqlite3.connect(run.path/'fast'/(model+'.sqlite'))) as c:
                raw=pd.read_sql_query('SELECT * FROM daily_raw',c)
                ewma=pd.read_sql_query('SELECT * FROM daily_ewma_raw',c)
                events=pd.read_sql_query('SELECT * FROM events_ewma',c)
                scope=pd.read_sql_query('SELECT * FROM ewma_postprocess',c).iloc[0]
                e2=pd.read_sql_query('SELECT * FROM engine2_ewma_mac2',c)
            keys=['account_id','target','fold','date','model']
            left=raw.sort_values(keys);right=ewma.sort_values(keys)
            np.testing.assert_array_equal(left.q50.to_numpy(),right.q50.to_numpy())
            assert raw[['q025','q975']].notna().all().all()
            assert scope.missing_fx_rows==4 # one USD close × two targets × two origins
            assert scope.evaluated_rows==5*60*2*2-4
            assert events.loc[events.fold.eq('FUTURO'),'severity'].eq('NO_EVALUADO').all()
            assert not events.loc[events.fold.eq('FUTURO'),'has_alert'].any()
            future=ewma[ewma.fold.eq('FUTURO')&ewma.model.eq('original50')].copy()
            future['cross_key_id']=future.account_id+np.where(future.target.eq('variacion'),'_var','')
            paired=future.merge(e2,left_on=['cross_key_id','date'],right_on=['cross_key_id','cutoff_date'],validate='one_to_one')
            np.testing.assert_allclose(paired.q025,paired.dmlm_lower_interval_number.astype(float),atol=1e-7)


def test_hpo_is_per_model_target_and_refits_complete(completed):
    run=completed['hpo'];selection=json.loads((run.path/'selection.json').read_text())
    assert len(selection)==6
    assert all(s['selection_folds']==['F1','F2','F3'] and not s['independent_test'] for s in selection.values())
    assert len(list(run.path.glob('F*/*/checkpoint.pt')))==24
    assert all(json.loads(p.read_text())['epochs']==1 for p in run.path.glob('F*/*/COMPLETE.json'))
    before={p: p.stat().st_mtime_ns for p in run.path.glob('F*/*/checkpoint.pt')}
    run.run_all()
    assert before=={p:p.stat().st_mtime_ns for p in before}


def test_checkpoint_restores_dropout_optimizer_and_rng_exactly(completed,tmp_path):
    run=completed['fixed'];panel=CachedPanel(run.dataset.path);fold=panel.cuts()[0]
    a=Task(panel,run.config,'tft_gru','saldo',fold,tmp_path/'a',{'fixture':'resume'})
    a.fit(2,lambda _:None)
    b=Task(panel,run.config,'tft_gru','saldo',fold,tmp_path/'b',{'fixture':'resume'})
    b.fit(1,lambda _:None)
    resumed=Task(panel,run.config,'tft_gru','saldo',fold,tmp_path/'b',{'fixture':'resume'})
    resumed.fit(2,lambda _:None)
    assert a.history==resumed.history
    for name,value in a.model.state_dict().items():
        torch.testing.assert_close(value,resumed.model.state_dict()[name],rtol=0,atol=0)


def test_hpo_extreme_declared_dimensions_have_real_gradients():
    torch.set_num_threads(2)
    for kind,a in [('dlinear',{'kernel_size':11}),
                   ('tide',dict(width=64,encoder_depth=2,head_depth=2,dropout=.2)),
                   ('tft_gru',dict(width=64,encoder_depth=2,head_depth=2,dropout=.2))]:
        model=network(kind,3,{'lr':.001,'architecture':a})
        out=model(torch.randn(2,20,1),torch.zeros(2,20,3),torch.ones(2,20,3))
        assert out.shape==(2,20)
        out.square().mean().backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_percentile_bands_do_not_see_later_errors(completed):
    run=completed['fixed'];path=run.path/'fast/dlinear.sqlite'
    with closing(sqlite3.connect(path)) as c:
        h=pd.read_sql_query("SELECT * FROM history WHERE account_id='1000MXP'",c)
        d=pd.read_sql_query("SELECT * FROM daily_raw WHERE account_id='1000MXP'",c)
    original=forecast_bands(h,d)
    changed=d.copy();changed.loc[changed.fold.eq('F3'),'observed']+=1e12
    after=forecast_bands(h,changed)
    keys=['model','target','fold','date']
    a=original[original.fold.isin(['F1','F2','F3'])].sort_values(keys)
    b=after[after.fold.isin(['F1','F2','F3'])].sort_values(keys)
    np.testing.assert_allclose(a[['q025','q975']],b[['q025','q975']])


def test_athena_unload_uses_complete_snapshot_without_sampling(completed,tmp_path):
    from model_arena.ada_source import AthenaSource
    frame=pd.read_parquet(completed['fixed'].dataset.path/'data/engine1.parquet')
    frame['fx']=1.
    transport=tmp_path/'transport.parquet';frame.to_parquet(transport,index=False)
    class S3:
        def get_paginator(self,name):return self
        def paginate(self,**kwargs):return [{'Contents':[{'Key':'owned/part-0'}]}]
        def download_file(self,bucket,key,path):shutil.copy2(transport,path)
    class Session:
        def client(self,name):return S3() if name=='s3' else object()
    class Source(AthenaSource):
        def rows(self,sql,name):
            if name=='snapshot':return [{'value':'2025-08-01'}]
            if name=='cutoff':return [{'value':frame.cutoff_date.max()}]
            if name=='contracts':return [dict(rows=len(frame),invalid_metadata=0,invalid_values=0,missing_fx=0)]
            return [{'conflicts':0}]
        def query(self,sql,name):self.sql=sql;return 'qid'
    source=Source(dict(region='us-east-1',catalog='AwsDataCatalog',database='source',table='engine1',
        fx_database='source',fx_table='rates',unload_s3='s3://bucket/owned'),tmp_path/'source',Session())
    got=source.freeze()
    assert len(got)==len(frame)
    assert 'LIMIT' not in source.sql.upper()
    assert 'cuentas_entrenamiento' in source.sql and 'cuentas_atipicos' in source.sql
    assert "currency_quote_type='S'" in source.sql and 'entity_id=74' in source.sql


def test_publication_is_owned_idempotent_and_ewma_is_default(completed):
    from model_arena.ada_publication import publish
    run=completed['fixed']
    # Supply the deployment destination without executing an AWS request.
    object.__setattr__(run.config,'publication',dict(database='publication',table_prefix='ma',s3_prefix='s3://bucket/owned'))
    class Glue:
        class exceptions:
            class EntityNotFoundException(Exception):pass
        def __init__(self):self.tables={}
        def get_table(self,DatabaseName,Name):
            if Name not in self.tables:raise self.exceptions.EntityNotFoundException()
            return {'Table':self.tables[Name]}
        def create_table(self,DatabaseName,TableInput):self.tables[TableInput['Name']]=TableInput
    class S3:
        def upload_file(self,*args,**kwargs):pass
        def put_object(self,**kwargs):pass
    glue=Glue()
    class Session:
        def client(self,name):return glue if name=='glue' else S3()
    first=publish(run,Session());second=publish(run,Session())
    assert first==second and first['default_band_method']=='EWMA'
    assert len(first['tables'])==24 and len(first['default_tables'])==12
    table=next(iter(glue.tables.values()));table['Parameters']['model_arena_run']='another-owner'
    with pytest.raises(FileExistsError):publish(run,Session())
