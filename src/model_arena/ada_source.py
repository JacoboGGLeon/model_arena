"""Freeze the full eligible Engine 1 universe from Athena, using the ADA role."""
from contextlib import closing
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import uuid
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from .ada_config import ELIGIBLE
from .experiment_console import atomic_json
from .mac_experiment_data import COLUMNS,KEY,DATE,TAX,SIGN,VALUES,canonical


def s3_prefix(value):
    p=urlsplit(value)
    if p.scheme!='s3' or not p.netloc or not p.path.strip('/') or p.query or p.fragment or any(c in value for c in "'\"\\\n\r<>"):
        raise ValueError('Configure a dedicated non-root S3 prefix')
    return p.netloc,p.path.strip('/')


class AthenaSource:
    def __init__(self,config,root,session=None):
        import boto3
        self.config=config;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.session=session or boto3.Session(region_name=config['region'])
        self.client=self.session.client('athena');self.s3=self.session.client('s3')

    def query(self,sql,name):
        path=self.root/(name+'.json');cfg=self.config
        sql_sha=hashlib.sha256(sql.encode()).hexdigest()
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['sha256']!=sql_sha:raise ValueError('Changed SQL in a frozen source: '+name)
            qid=saved['query_id']
        else:
            qid=self.client.start_query_execution(QueryString=sql,
                QueryExecutionContext={'Catalog':cfg['catalog'],'Database':cfg['database']},
                WorkGroup=cfg['workgroup'],ResultConfiguration={'OutputLocation':cfg['query_output']})['QueryExecutionId']
            atomic_json(path,dict(query_id=qid,sha256=sql_sha));path.with_suffix('.sql').write_text(sql)
        start=time.monotonic()
        while True:
            result=self.client.get_query_execution(QueryExecutionId=qid)['QueryExecution']
            state=result['Status']['State']
            if state=='SUCCEEDED':
                atomic_json(self.root/(name+'-receipt.json'),dict(query_id=qid,state=state,statistics=result.get('Statistics',{})))
                return qid
            if state in ('FAILED','CANCELLED'):raise RuntimeError('Athena '+name+': '+str(result['Status']))
            if time.monotonic()-start>cfg.get('timeout_seconds',1800):
                self.client.stop_query_execution(QueryExecutionId=qid);raise TimeoutError(name)
            time.sleep(2)

    def rows(self,sql,name):
        qid=self.query(sql,name);rows=[];token=None
        while True:
            response=self.client.get_query_results(QueryExecutionId=qid,MaxResults=1000,**({'NextToken':token} if token else {}))
            result=response['ResultSet'];names=[c['Name'] for c in result['ResultSetMetadata']['ColumnInfo']]
            data=result['Rows'] if token else result['Rows'][1:]
            rows.extend(dict(zip(names,[x.get('VarCharValue') for x in r['Data']])) for r in data)
            token=response.get('NextToken')
            if not token:return rows

    def freeze(self):
        c=self.config
        table=f'"{c["catalog"]}"."{c["database"]}"."{c["table"]}"'
        fx_table=f'"{c["catalog"]}"."{c["fx_database"]}"."{c["fx_table"]}"'
        pin=c.get('metadata_load_date') or self.rows(f'SELECT CAST(MAX(load_date) AS VARCHAR) value FROM {table}','snapshot')[0]['value']
        date.fromisoformat(pin)
        bound=self.rows(f"SELECT CAST(MAX(cutoff_date) AS VARCHAR) value FROM {table} WHERE load_date<=DATE '{pin}'",'cutoff')[0]['value']
        cutoff=c.get('cutoff_date') or bound;date.fromisoformat(cutoff)
        if cutoff>bound:raise ValueError('Requested cutoff is after available history')
        # Latest snapshot labels define training/inference membership. Historical labels do not override them.
        ctes=f'''WITH metadata_rows AS (
 SELECT DISTINCT TRIM(CAST(cross_key_id AS VARCHAR)) cross_key_id,CAST(gl_account_id AS VARCHAR) gl_account_id,
 UPPER(TRIM(currency_id)) currency_id,gl_account_hist_behaviour_type taxonomy,classification_account_type sign
 FROM {table} WHERE load_date=DATE '{pin}'),
 metadata AS (SELECT cross_key_id,count(*) variants,max(gl_account_id) gl_account_id,max(currency_id) currency_id,
 max(taxonomy) taxonomy,max(sign) sign FROM metadata_rows GROUP BY 1),
 eligible AS (SELECT * FROM metadata WHERE cross_key_id IN (SELECT cross_key_id FROM metadata_rows WHERE taxonomy IN ('cuentas_entrenamiento','cuentas_atipicos'))),
 ranked AS (SELECT TRIM(CAST(h.cross_key_id AS VARCHAR)) cross_key_id,CAST(h.cutoff_date AS DATE) cutoff_date,
 CAST(h.gl_mthly_ab_mxn_amount AS DOUBLE) amount,CAST(h.prev_day_bal_cbl_vary_amount AS DOUBLE) variation,
 CAST(h.load_date AS DATE) source_load_date,UPPER(TRIM(h.currency_id)) source_currency,
 row_number() OVER(PARTITION BY h.cross_key_id,h.cutoff_date ORDER BY h.load_date DESC) rn
 FROM {table} h JOIN eligible e ON TRIM(CAST(h.cross_key_id AS VARCHAR))=e.cross_key_id
 WHERE h.load_date<=DATE '{pin}' AND h.cutoff_date<=DATE '{cutoff}'),
 fx AS (SELECT CAST(currency_value_date AS DATE) date,UPPER(TRIM(currency_id)) currency_id,
 count(*) matches,max(CAST(fix_exchange_amount AS DOUBLE)) rate FROM {fx_table}
 WHERE currency_quote_type='S' AND currency_instrument_type='M' AND entity_id=74
 AND currency_value_date<=DATE '{cutoff}' GROUP BY 1,2),
 joined AS (SELECT r.*,e.variants,e.gl_account_id,e.currency_id,e.taxonomy,e.sign,
 CASE WHEN e.currency_id='MXP' THEN 1.0 WHEN f.matches=1 AND f.rate>0 AND is_finite(f.rate) THEN f.rate END fx
 FROM ranked r JOIN eligible e ON r.cross_key_id=e.cross_key_id
 LEFT JOIN fx f ON f.date=r.cutoff_date AND f.currency_id=e.currency_id WHERE r.rn=1)'''
        audit=self.rows(ctes+''' SELECT count(*) rows,
 sum(CASE WHEN variants<>1 OR source_currency<>currency_id OR sign NOT IN ('positiva','negativa','ambos_signos') OR sign IS NULL THEN 1 ELSE 0 END) invalid_metadata,
 sum(CASE WHEN amount IS NULL OR variation IS NULL OR NOT is_finite(amount) OR NOT is_finite(variation) THEN 1 ELSE 0 END) invalid_values,
 sum(CASE WHEN fx IS NULL THEN 1 ELSE 0 END) missing_fx FROM joined''','contracts')[0]
        if not int(audit['rows']) or int(audit['invalid_metadata']) or int(audit['invalid_values']):
            raise ValueError('Engine1 data contract failed: '+str(audit))
        conflicts=self.rows(ctes+''' SELECT count(*) conflicts FROM (SELECT cross_key_id,cutoff_date,source_load_date FROM ranked
 GROUP BY 1,2,3 HAVING count(DISTINCT amount)>1 OR count(DISTINCT variation)>1)''','same-load-conflicts')[0]
        if int(conflicts['conflicts']):raise ValueError('Conflicting same-load Engine1 observations')
        identity=self.root/'identity.json'
        if not identity.exists():atomic_json(identity,dict(id=uuid.uuid4().hex))
        bucket,prefix=s3_prefix(c['unload_s3']);owned=prefix+'/'+json.loads(identity.read_text())['id']
        sql=ctes+f''' SELECT cross_key_id,CAST(cutoff_date AS VARCHAR) cutoff_date,currency_id,gl_account_id,
 taxonomy gl_account_hist_behaviour_type,sign classification_account_type,amount gl_mthly_ab_mxn_amount,
 variation prev_day_bal_cbl_vary_amount,fx,CAST(source_load_date AS VARCHAR) source_load_date FROM joined'''
        self.query(f"UNLOAD ({sql}) TO 's3://{bucket}/{owned}/' WITH(format='PARQUET',compression='SNAPPY')",'unload')
        parts=self.root/'parts';parts.mkdir(exist_ok=True);paths=[]
        for page in self.s3.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=owned+'/'):
            for item in page.get('Contents',[]):
                key=item['Key']
                if key.endswith(('.csv','.metadata','.manifest','.json','/')):continue
                local=parts/(hashlib.sha256(key.encode()).hexdigest()+'.parquet')
                if not local.exists():self.s3.download_file(bucket,key,str(local))
                with local.open('rb') as stream:
                    if stream.read(4)==b'PAR1':paths.append(local)
        if not paths:raise ValueError('Athena UNLOAD returned no Parquet parts')
        # Local materialization is explicit; resource preflight never samples rows to fit memory.
        frame=pd.read_parquet(paths)
        if len(frame)!=int(audit['rows']):raise ValueError('Frozen UNLOAD differs from audited row count')
        if frame[DATE].max()!=cutoff:raise ValueError('Eligible history does not reach the resolved cutoff')
        atomic_json(self.root/'receipt.json',dict(rows=len(frame),metadata_load_date=pin,cutoff=cutoff,
                    missing_fx=int(audit['missing_fx']),taxonomy_policy='current Engine1 snapshot',account_limit=0,history_limit=0))
        return frame


def freeze(config,root):
    root=Path(root);data=root/'data';data.mkdir(exist_ok=True)
    if config['kind']=='athena':
        frame=AthenaSource(config,root/'source').freeze()
    else:
        frame=pd.read_parquet(config['path'])
    original=frame.copy()
    frame=canonical(frame)
    latest=frame.groupby(KEY,sort=False).tail(1).set_index(KEY)
    frame[TAX]=frame[KEY].map(latest[TAX]);frame[SIGN]=frame[KEY].map(latest[SIGN])
    excluded=frame.loc[~frame[TAX].isin(ELIGIBLE),KEY].nunique()
    frame=frame[frame[TAX].isin(ELIGIBLE)].copy()
    if frame.empty:raise ValueError('No entrenables/atípicas in the source')
    # Missing FX keeps the forecast; MAC will mark those observations as not evaluated.
    fx=original[[KEY,DATE,'currency_id']].copy()
    fx['fx']=pd.to_numeric(original['fx'],errors='coerce') if 'fx' in original else np.nan
    fx.loc[fx.currency_id.eq('MXP'),'fx']=1.
    fx=fx[fx.fx.gt(0)&np.isfinite(fx.fx)].rename(columns={DATE:'date','currency_id':'currency'})
    if fx.groupby(['date','currency']).fx.nunique().gt(1).any():raise ValueError('Conflicting official FX')
    fx[['date','currency','fx']].drop_duplicates().to_parquet(data/'fx.parquet',index=False)
    frame.to_parquet(data/'engine1.parquet',index=False,compression='zstd')
    latest.loc[frame[KEY].unique()].reset_index().rename(columns={KEY:'account_id',TAX:'taxonomy',SIGN:'sign'})[['account_id','taxonomy','sign']].to_parquet(data/'engine1_metadata.parquet',index=False)
    with closing(sqlite3.connect(data/'mac_input.sqlite')) as conn:
        frame.to_sql('mac_input',conn,index=False,if_exists='replace',chunksize=10000)
        conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS mac_series_date ON mac_input(cross_key_id,cutoff_date)');conn.commit()
    atomic_json(data/'inventory.json',dict(rows=len(frame),accounts=frame[KEY].nunique(),
                taxonomy=latest.loc[frame[KEY].unique(),TAX].value_counts().to_dict(),excluded_other_taxonomies=int(excluded),account_limit=0,history_limit=0))
    return frame
