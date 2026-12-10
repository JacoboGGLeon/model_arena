"""Local experiment registry and launch/checkpoint contract, independent of the UI."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

import pandas as pd
import psutil


def atomic_json(path,value):
    path=Path(path)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,path)


def atomic_parquet(path,frame):
    path=Path(path); tmp=path.with_suffix('.tmp.parquet')
    frame.to_parquet(tmp,index=False)
    os.replace(tmp,path)


def atomic_checkpoint(path,value):
    import torch
    path=Path(path); tmp=path.with_suffix('.tmp.pt')
    torch.save(value,tmp)
    os.replace(tmp,path)


@contextmanager
def run_lock(root):
    """OS lock prevents concurrent writers even after the UI is closed/reopened."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'worker.lock').open('a+b') as handle:
        if os.name=='nt':
            import msvcrt
            handle.write(b'0');handle.flush();handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if os.name=='nt':
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def input_signature(base):
    base=Path(base)
    files=['bundle/data/mac_input.sqlite','bundle/data/calendar_ada_exact.parquet',
           'runs/ada-0110-original-full/engine1.parquet']
    result={}
    for name in files:
        with (base/name).open('rb') as handle:result[name]=hashlib.file_digest(handle,'sha256').hexdigest()
    # Refuse exact continuation after numerical implementation changes.
    for name in ['experiment_worker.py','mac_experiment_model.py','models/tft.py']:
        path=Path(__file__).parent/name
        result['code/'+name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


@dataclass(frozen=True)
class ExperimentConfig:
    input: str='X1'
    family: str='03_encoder_decoder'
    encoder: str='tft_compact'
    encoder_depth: int=1
    decoder_depth: int=1
    width: int=32
    activation: str='GELU'
    lr: float=.001
    weight_decay: float=0.
    layer_norm: bool=False
    dropout: float=.1
    epochs: int=75
    series: int=100
    samples_per_epoch: int=4096
    batch_size: int=128
    seed: int=42
    device: str='cuda'
    loss: str='triplete'

    def validate(self):
        if self.input not in ('X1','X2') or self.family!='03_encoder_decoder' or self.encoder!='tft_compact':
            raise ValueError('This registered trainer supports family 03, TFT X1/X2')
        if self.activation!='GELU' or self.weight_decay!=0 or self.layer_norm or self.loss!='triplete':
            raise ValueError('Unsupported activation, normalization, weight decay or loss')
        if self.width<4 or self.width%4 or min(self.encoder_depth,self.decoder_depth,self.epochs,self.batch_size,self.samples_per_epoch,self.series)<1:
            raise ValueError('Positive dimensions required; TFT width must be divisible by four')
        if not 0<self.lr<=.1 or not 0<=self.dropout<1 or self.device not in ('cuda','cpu'):
            raise ValueError('Invalid learning rate, dropout or device')


def create_experiment(base,name,config=ExperimentConfig()):
    base=Path(base).resolve();config.validate()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,90}',name):raise ValueError('Invalid experiment name')
    reference=base/'runs/tft-x2-triplete-100/plan.json'
    ids=json.loads(reference.read_text())['ids']
    if config.series>len(ids):raise ValueError('This frozen dataset selection supports up to 100 accounts')
    root=base/'runs'/name
    root.mkdir(exist_ok=False)
    cfg=asdict(config)|dict(schema_version=1,trainer='joint_tft',model=name,ids=ids[:config.series],
        window=20,horizon=20,targets=['saldo','variacion'],transform='original',bands='original MAD',hpo=False,
        scheduler=dict(name='ReduceLROnPlateau',factor=.5,patience=5,min_lr=1e-6,monitor='fixed_training_triplete'))
    atomic_json(root/'plan.json',cfg)
    atomic_json(root/'status.json',dict(state='CREATED',epoch=0,fold='F1',elapsed_seconds=0))
    return root


def is_running(root):
    path=Path(root)/'process.json'
    if not path.exists():return False
    try:
        info=json.loads(path.read_text())
        proc=psutil.Process(info['pid'])
        return proc.is_running() and abs(proc.create_time()-info['created'])<.01
    except (OSError,ValueError,psutil.Error):return False


def discover(base):
    rows=[]
    for root in sorted((Path(base)/'runs').iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
        if not root.is_dir() or not (root/'plan.json').exists():continue
        try:
            plan=json.loads((root/'plan.json').read_text())
            status=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
        except (OSError,ValueError):continue
        state=status.get('state','LEGACY')
        running=is_running(root)
        if state in ('TRAINING','EVALUATING','STARTING') and not running:state='INTERRUPTED'
        rows.append(dict(name=root.name,path=str(root),state=state,running=running,
                         resumable=(root/'checkpoint.pt').exists() and not running and state!='COMPLETE',
                         registered=plan.get('trainer')=='joint_tft',plan=plan))
    return rows


def launch(base,root,resume=False):
    base,root=Path(base).resolve(),Path(root).resolve()
    if root.parent!=base/'runs':raise ValueError('Run must be in the registry')
    with run_lock(root):
        if is_running(root):raise ValueError('This experiment already has an active process')
        status=json.loads((root/'status.json').read_text())
        if status.get('state')=='COMPLETE':raise ValueError('Completed runs cannot be overwritten')
        if resume and not (root/'checkpoint.pt').exists():raise ValueError('No complete checkpoint available')
        if not resume and (root/'checkpoint.pt').exists():raise ValueError('Use resume for an existing checkpoint')
        if json.loads((root/'plan.json').read_text()).get('trainer')!='joint_tft':raise ValueError('Legacy run is read-only')
        args=[sys.executable,'-m','model_arena.experiment_worker',str(base),str(root)]
        if resume:args.append('--resume')
        env=os.environ.copy();env['PYTHONPATH']=str(base/'src')+os.pathsep+env.get('PYTHONPATH','')
        atomic_json(root/'status.json',status|dict(state='STARTING'))
        with (root/'stdout.log').open('ab') as out,(root/'stderr.log').open('ab') as err:
            proc=subprocess.Popen(args,cwd=base,env=env,stdout=out,stderr=err,
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        atomic_json(root/'process.json',dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time()))
    return proc.pid


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Launch the local Model Arena experiment console')
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8511)
    args=parser.parse_args()
    app=Path(__file__).with_name('experiment_app.py')
    raise SystemExit(subprocess.call([sys.executable,'-m','streamlit','run',str(app),
        '--server.address','127.0.0.1','--server.port',str(args.port),
        '--server.headless','true','--',str(args.workspace.resolve())]))


if __name__=='__main__':main()
