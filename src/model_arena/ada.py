"""Didactic Run All API: one immutable dataset, fixed/HPO experiments, native Fast."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

from .ada_config import ADAConfig
from .experiment_console import atomic_json,atomic_parquet,run_lock


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


class ADADataset:
    def __init__(self,path):
        self.path=Path(path).resolve();self.identity=json.loads((self.path/'dataset.json').read_text())

    @classmethod
    def create(cls,path,*,source,calendar_path):
        path=Path(path).resolve();calendar_path=Path(calendar_path).resolve()
        identity=dict(source=source,calendar_sha256=sha(calendar_path))
        if (path/'dataset.json').exists():
            if json.loads((path/'dataset.json').read_text())!=identity:raise ValueError('Choose a new dataset path for changed inputs')
            return cls(path)
        path.mkdir(parents=True,exist_ok=True);(path/'data').mkdir(exist_ok=True)
        # Convert CSV explicitly; the model calendar contract is binary and ordered.
        import pandas as pd
        cal=pd.read_parquet(calendar_path) if calendar_path.suffix=='.parquet' else pd.read_csv(calendar_path)
        cal.to_parquet(path/'data/calendar_ada_exact.parquet',index=False)
        atomic_json(path/'dataset.json',identity)
        return cls(path)

    def prepare(self):
        from .ada_source import freeze
        from .ada_cache import make_panel,windows
        with run_lock(self.path):
            if (self.path/'receipt.json').exists():self.verify();return self
            frame=freeze(self.identity['source'],self.path)
            panel=make_panel(self.path,frame)
            for fold in panel.cuts():
                for target in ('saldo','variacion'):windows(panel,target,fold)
            files={p.relative_to(self.path).as_posix():sha(p) for folder in ('data','cache')
                   for p in (self.path/folder).rglob('*') if p.is_file()}
            atomic_json(self.path/'receipt.json',dict(state='COMPLETE',files=files))
        return self

    def verify(self):
        receipt=json.loads((self.path/'receipt.json').read_text())
        for name,expected in receipt['files'].items():
            if sha(self.path/name)!=expected:raise ValueError('Frozen dataset changed: '+name)
        return self

    def summary(self):
        return json.loads((self.path/'data/inventory.json').read_text())


class ADARun:
    def __init__(self,path):
        self.path=Path(path).resolve();self.config=ADAConfig.read(self.path/'config.json')
        self.dataset=ADADataset(json.loads((self.path/'plan.json').read_text())['dataset'])

    @classmethod
    def create(cls,path,*,config,dataset):
        config=ADAConfig.read(config) if isinstance(config,(str,Path)) else config
        if not isinstance(config,ADAConfig):config=ADAConfig(**config)
        if not isinstance(dataset,ADADataset):dataset=ADADataset(dataset)
        if config.source!=dataset.identity['source']:raise ValueError('Run source differs from its shared dataset')
        path=Path(path).resolve()
        if (path/'config.json').exists():
            existing=cls(path)
            if existing.config.as_dict()!=config.as_dict() or existing.dataset.path!=dataset.path:
                raise ValueError('Create a new experiment for a changed configuration')
            return existing
        path.mkdir(parents=True,exist_ok=True)
        atomic_json(path/'config.json',config.as_dict())
        plan=config.plan()|dict(trainer='ada_x3',model=path.name,mode=config.mode,dataset=str(dataset.path),
            data_dir=str(dataset.path/'data'),models=list(config.models),targets=list(config.targets),folds=[],
            input='X3',epochs=config.epochs,base_version='0.1.10')
        atomic_json(path/'plan.json',plan);atomic_json(path/'status.json',dict(state='CREATED'))
        return cls(path)

    def plan(self):return json.loads((self.path/'plan.json').read_text())
    def status(self):return json.loads((self.path/'status.json').read_text())

    def _signature(self):
        from . import _version
        names=['ada_training.py','ada_models.py','ada_cache.py','final_x3.py','models/tft.py','models/complete.py']
        return dict(config=self.config.as_dict(),dataset=sha(self.dataset.path/'receipt.json'),
            code={name:sha(Path(__file__).parent/name) for name in names},
            providers={p:version(p) for p in ['torch','darts','neuralforecast']},sdk=_version.__version__)

    def _stage(self,name,function):
        with run_lock(self.path):
            self.dataset.verify() if name!='prepare' else None
            signature=self._signature() if name!='prepare' else None
            receipt=self.path/(name+'-receipt.json')
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                if saved['signature']!=signature:raise ValueError('Changed configuration, code or data for '+name)
                for path,expected in saved.get('outputs',{}).items():
                    if not (self.path/path).exists() or sha(self.path/path)!=expected:raise ValueError('Modified or missing '+name+' output: '+path)
                return self
            import os,psutil
            atomic_json(self.path/'process.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
            atomic_json(self.path/'status.json',dict(state=name.upper(),started_at=time.time()))
            try:
                function()
                patterns={'fit':['F*/*/checkpoint.pt','F*/*/learning.parquet','selection.json'],
                          'predict':[m+'/point_forecasts.parquet' for m in self.config.models],
                          'postprocess':['fast/*.sqlite'],'publish':['publication.json']}
                outputs={p.relative_to(self.path).as_posix():sha(p) for pattern in patterns.get(name,[]) for p in self.path.glob(pattern)}
                atomic_json(receipt,dict(state='COMPLETE',signature=self._signature(),outputs=outputs))
            except KeyboardInterrupt:
                atomic_json(self.path/'status.json',dict(state='INTERRUPTED',stage=name,error='Se conserva la última época completa'))
                raise
            except Exception as error:
                atomic_json(self.path/'status.json',dict(state='FAILED',stage=name,error=str(error)));raise
        return self

    def prepare(self):
        # Dataset prepare has its own writer lock and is reusable by the two modes.
        self.dataset.prepare()
        from .ada_cache import CachedPanel
        panel=CachedPanel(self.dataset.path)
        plan=self.plan();plan['folds']=panel.cuts();plan['participants']=self.dataset.summary()
        atomic_json(self.path/'plan.json',plan)
        atomic_json(self.path/'status.json',dict(state='PREPARED'))
        return self

    def fit(self):
        def execute():
            import torch
            from .ada_cache import CachedPanel
            from .ada_training import Task,tune
            cfg=self.config
            if cfg.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
            torch.set_num_threads(cfg.cpu_threads)
            panel=CachedPanel(self.dataset.path);signature=self._signature()
            def progress(row):atomic_json(self.path/'status.json',dict(state='TRAINING',**row))
            selection=tune(panel,cfg,self.path,signature,progress) if cfg.mode=='hpo' else {}
            for fold in panel.cuts():
                for kind in cfg.models:
                    for target in cfg.targets:
                        parameters=selection.get(kind+'_'+target,{}).get('parameters')
                        task=Task(panel,cfg,kind,target,fold,self.path/fold['fold']/(kind+'_'+target),signature,parameters)
                        task.fit(cfg.epochs,progress)
            plan=self.plan();plan['selection']=selection;atomic_json(self.path/'plan.json',plan)
        return self._stage('fit',execute)

    def predict(self):
        if not (self.path/'fit-receipt.json').exists():raise ValueError('Fit must complete first')
        def execute():
            import pandas as pd
            from .ada_cache import CachedPanel
            from .ada_training import Task
            panel=CachedPanel(self.dataset.path);cfg=self.config;selection=self.plan().get('selection',{})
            for kind in cfg.models:
                forecasts=[];learning=[]
                for fold in panel.cuts():
                    for target in cfg.targets:
                        path=self.path/fold['fold']/(kind+'_'+target)
                        task=Task(panel,cfg,kind,target,fold,path,self._signature(),selection.get(kind+'_'+target,{}).get('parameters'))
                        if task.epoch!=cfg.epochs:raise ValueError('Incomplete fitted task')
                        forecasts.append(task.predict());learning.append(pd.read_parquet(path/'learning.parquet'))
                out=self.path/kind;out.mkdir(exist_ok=True)
                atomic_parquet(out/'point_forecasts.parquet',pd.concat(forecasts,ignore_index=True))
                atomic_parquet(out/'learning.parquet',pd.concat(learning,ignore_index=True))
        return self._stage('predict',execute)

    def postprocess(self):
        if not (self.path/'predict-receipt.json').exists():raise ValueError('Predict must complete first')
        def execute():
            from .ada_cache import CachedPanel
            from .fast_publications import build
            from .ewma_postprocess import prepare as ewma
            from .ewma_mac_postprocess import prepare as mac
            panel=CachedPanel(self.dataset.path);data=self.dataset.path/'data';fx=data/'fx.parquet'
            for model in self.config.models:
                snapshot=build(self.path,self.path,model,panel=panel,fx=fx)
                ewma(snapshot,span=self.config.ewma_span,multiplier=self.config.ewma_multiplier)
                mac(self.path,snapshot,data=data,fx=fx,panel=panel)
                # Both official Engine 2 downloads must use the selected method's bounds.
                import sqlite3,pandas as pd
                from contextlib import closing
                from .mac_experiment_metrics import engine2_layout
                with closing(sqlite3.connect(snapshot)) as conn:
                    forecasts=pd.read_sql_query('SELECT * FROM daily_ewma_raw',conn).rename(columns={'q50':'forecast','q025':'lower','q975':'upper'})
                    scores=pd.read_parquet(self.path/'fast'/(model+'-percentiles-mac')/'mac2_reference_rank.parquet')
                    dest=self.path/'fast'/(model+'-ewma-mac')
                    engine2_layout(forecasts,scores,dest)
                    official=pd.read_parquet(dest/'engine2_mac2.parquet')
                    for col in official.select_dtypes(include=['object','string']):official[col]=official[col].map(lambda v:str(v) if pd.notna(v) else None)
                    official.to_sql('engine2_ewma_mac2',conn,index=False,if_exists='replace');conn.commit()
        return self._stage('postprocess',execute)

    def publish(self):
        if not (self.path/'postprocess-receipt.json').exists():raise ValueError('Postprocess must complete first')
        if self.config.publication.get('enabled'):
            from .ada_publication import publish
            self._stage('publish',lambda:publish(self))
        atomic_json(self.path/'status.json',dict(state='COMPLETE',mode=self.config.mode,models=list(self.config.models)))
        return self

    def run_all(self):
        return self.prepare().fit().predict().postprocess().publish()

    def show_fast(self,port=0):
        from .ada_front import launch
        return launch(self.path,port=port,app='fast')

    def show_progress(self,port=0):
        from .ada_front import launch
        return launch(self.path,port=port,app='progress')
