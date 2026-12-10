"""Idempotent, owned Athena/S3 deliveries for fixed and HPO runs."""
from contextlib import closing
import hashlib,json
from pathlib import Path
import re
import shutil
import sqlite3
import uuid
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .ada_source import s3_prefix
from .experiment_console import atomic_json
from .mac_experiment_storage import athena_type


def publish(run,session=None):
    import boto3
    cfg=run.config.publication
    for name in ('database','table_prefix'):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,30}',cfg.get(name,'')):raise ValueError('Invalid publication '+name)
    bucket,prefix=s3_prefix(cfg['s3_prefix'])
    session=session or boto3.Session(region_name=run.config.source.get('region','us-east-1'))
    s3=session.client('s3');glue=session.client('glue')
    path=run.path/'publication-id.json'
    if not path.exists():atomic_json(path,dict(id=uuid.uuid4().hex[:12]))
    identity=json.loads(path.read_text())['id'];owned=prefix+'/'+identity
    receipt={'run':identity,'mode':run.config.mode,'default_band_method':'EWMA','tables':[],'snapshots':[],'default_tables':[]}
    exports=run.path/'exports';exports.mkdir(exist_ok=True)
    for model in run.config.models:
        snapshot=run.path/'fast'/(model+'.sqlite')
        for method in ('Percentiles','EWMA'):
            directory=exports/(model+'_'+method.lower());directory.mkdir(exist_ok=True)
            reports=run.path/'fast'/(model+('-percentiles-mac' if method=='Percentiles' else '-ewma-mac'))
            with closing(sqlite3.connect(snapshot.as_uri()+'?mode=ro',uri=True)) as conn:
                forecasts=pd.read_sql_query('SELECT * FROM '+('daily_raw' if method=='Percentiles' else 'daily_ewma_raw'),conn)
                forecasts.to_parquet(directory/'point_forecasts.parquet',index=False)
                events=pd.read_sql_query('SELECT * FROM '+('events' if method=='Percentiles' else 'events_ewma'),conn)
                events[['has_alert','overdraft']]=events[['has_alert','overdraft']].astype(bool)
                events.to_parquet(directory/'events.parquet',index=False)
            for name in ('engine3_mac2.parquet','engine3_scope.csv','engine3_summary.csv'):
                if (reports/name).exists():shutil.copy2(reports/name,directory/name)
            if method=='Percentiles':
                shutil.copy2(reports/'engine2_mac2.parquet',directory/'engine2_mac2.parquet')
            else:
                from .mac_experiment_metrics import engine2_layout
                scores=pd.read_parquet(run.path/'fast'/(model+'-percentiles-mac')/'mac2_reference_rank.parquet')
                engine2_layout(forecasts.rename(columns={'q50':'forecast','q025':'lower','q975':'upper'}),scores,directory)
            for file in directory.glob('*.parquet'):
                schema=pq.read_schema(file)
                with file.open('rb') as stream:
                    sha=hashlib.file_digest(stream,'sha256').hexdigest()
                # A run-specific name permits recovery without overwriting any older release.
                name=f'{cfg["table_prefix"]}_{identity}_{model}_{method.lower()}_{file.stem}'
                key=f'{owned}/{model}/{method.lower()}/{file.stem}/part-000.parquet'
                try:
                    existing=glue.get_table(DatabaseName=cfg['database'],Name=name)['Table']
                except glue.exceptions.EntityNotFoundException:
                    existing=None
                if existing:
                    if existing.get('Parameters',{}).get('model_arena_sha256')!=sha or existing.get('Parameters',{}).get('model_arena_run')!=identity:
                        raise FileExistsError('Existing publication has a different owner or content: '+name)
                    receipt['tables'].append(name)
                    if method=='EWMA':receipt['default_tables'].append(name)
                    continue
                s3.upload_file(str(file),bucket,key,ExtraArgs={'Metadata':{'sha256':sha,'model-arena-run':identity}})
                glue.create_table(DatabaseName=cfg['database'],TableInput=dict(Name=name,TableType='EXTERNAL_TABLE',
                    Parameters={'EXTERNAL':'TRUE','classification':'parquet','model_arena_run':identity,'model_arena_sha256':sha},
                    StorageDescriptor=dict(Columns=[{'Name':f.name,'Type':athena_type(f.type)} for f in schema],
                        Location=f's3://{bucket}/{owned}/{model}/{method.lower()}/{file.stem}/',
                        InputFormat='org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat',
                        OutputFormat='org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat',
                        SerdeInfo={'SerializationLibrary':'org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe'})))
                receipt['tables'].append(name)
                if method=='EWMA':receipt['default_tables'].append(name)
        key=f'{owned}/fast/{model}.sqlite'
        s3.upload_file(str(snapshot),bucket,key)
        receipt['snapshots'].append(f's3://{bucket}/{key}')
    atomic_json(run.path/'publication.json',receipt)
    s3.put_object(Bucket=bucket,Key=owned+'/COMMIT.json',Body=json.dumps(receipt).encode(),ContentType='application/json')
    return receipt
