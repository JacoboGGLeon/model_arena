"""Final-only X3 comparison using pinned providers and resumable single-target fits."""
import json,os,time,hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from .experiment_console import atomic_json,atomic_parquet,atomic_checkpoint,run_lock,input_signature,is_running
from .mac_experiment_data import read_sqlite,KEY,DATE,TAX,SIGN
from .mac_experiment import Panel


class GRUState(nn.GRU):
    def forward(self,x):
        y,h=super().forward(x)
        return y,(h,None)


class ProviderNetwork(nn.Module):
    def __init__(self,kind,flags):
        super().__init__();self.kind=kind
        if kind=='dlinear':
            from darts.models.forecasting.dlinear import _DLinearModule
            self.core=_DLinearModule(input_dim=1+flags,output_dim=1,future_cov_dim=flags,
                static_cov_dim=0,nr_params=1,shared_weights=False,kernel_size=5,const_init=True,
                input_chunk_length=20,output_chunk_length=20)
        elif kind=='tide':
            from .models.complete import CompleteNetwork,CompleteParameters
            self.core=CompleteNetwork(family='tide',targets=1,window=20,h=20,historical=flags,future=flags,
                parameters=CompleteParameters(architecture=dict(hidden_size=32,num_encoder_layers=1,
                num_decoder_layers=1,decoder_output_dim=8,temporal_decoder_dim=32,dropout=.1,
                layernorm=False,activation='GELU')),point=True)
        elif kind=='tft_gru':
            from .models.tft import Network,TFTParameters
            self.core=Network(1,20,flags,flags,TFTParameters(encoder_kind='tft_compact',
                encoder_design='shared',width=32,depth=1,decoder_depth=1,activation='GELU',dropout=.1),window=20,point=True)
            self.core.encoders[0].encoder=GRUState(32,32,1,batch_first=True)
        else:raise ValueError(kind)

    def forward(self,z,past,future):
        if self.kind=='dlinear':
            from darts.utils.data.torch_datasets.utils import PLModuleInput
            return self.core(PLModuleInput(past_target=z,past_covariates=past,
                future_covariates=future)).prediction.squeeze(-1).squeeze(-1)
        # The upstream adapter expects asinh input and restores linear values.
        if self.kind=='tide':
            return self.core.models[0](dict(insample_y=z,insample_mask=torch.ones_like(z),hist_exog=past,
                futr_exog=torch.cat((past,future),dim=1),stat_exog=None)).squeeze(-1)
        return self.core(z,past,future).squeeze(-1).squeeze(-1)


def prepare(base,name='final-x3-rmse-1000'):
    base=Path(base).resolve();root=base/'runs'/name
    if root.exists():return root
    data=base/'bundle/data' if (base/'bundle/data').exists() else base/'data'
    frame=read_sqlite(data/'mac_input.sqlite')
    if frame[KEY].nunique()!=1000:raise ValueError('Expected the frozen 1000 series')
    cfg=dict(schema_version=1,trainer='final_x3',model=name,input='X3',series=1000,epochs=75,
        models=['dlinear','tide','tft_gru'],targets=['saldo','variacion'],window=20,horizon=20,
        transform='affine: saldo anchor=last, variation anchor=0; scale=max(window std,0.05*training median positive window std)',
        loss='RMSE mean over sampled windows and 20 steps; epsilon=1e-8',lr=.001,
        samples_per_epoch=4096,batch_size=128,seed=42,gradient_clip=1.,weight_decay=0,
        final_only=True,architecture=dict(dlinear=dict(kernel_size=5,shared_weights=False,const_init=True),
            tide=dict(width=32,encoder_depth=1,decoder_depth=1,decoder_output_dim=8,temporal_decoder_dim=32,GELU=True,LayerNorm=False,dropout=.1),
            tft_gru=dict(width=32,encoder_depth=1,head_depth=1,attention_heads=4,GELU=True,LayerNorm=True,dropout=.1)),
        providers=dict(darts=version('darts'),neuralforecast=version('neuralforecast'),torch=version('torch')))
    root.mkdir(parents=True)
    atomic_json(root/'plan.json',cfg);atomic_json(root/'status.json',dict(state='CREATED'))
    return root


def launch(base,root):
    import subprocess,sys,psutil
    base,root=Path(base).resolve(),Path(root).resolve()
    with run_lock(root):
        if is_running(root):return json.loads((root/'process.json').read_text())['pid']
        if json.loads((root/'status.json').read_text()).get('state')=='COMPLETE':return None
        env=os.environ.copy();env['PYTHONPATH']=str(base/'src')+os.pathsep+env.get('PYTHONPATH','')
        with (root/'stdout.log').open('ab') as out,(root/'stderr.log').open('ab') as err:
            proc=subprocess.Popen([sys.executable,'-m','model_arena.final_x3',str(base),str(root)],
                env=env,cwd=base,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        atomic_json(root/'process.json',dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time()))
    return proc.pid


def run(base,root):
    import psutil
    base,root=Path(base),Path(root)
    cfg=json.loads((root/'plan.json').read_text());torch.set_num_threads(4)
    device=torch.device('cuda')
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for this run')
    atomic_json(root/'process.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
    data=base/'bundle/data' if (base/'bundle/data').exists() else base/'data'
    signature={'final_x3.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'providers':cfg['providers']}
    for name in ['mac_input.sqlite','calendar_ada_exact.parquet','engine1_metadata.parquet']:
        with (data/name).open('rb') as handle:signature[name]=hashlib.file_digest(handle,'sha256').hexdigest()
    frame=read_sqlite(data/'mac_input.sqlite')
    pinned=pd.read_parquet(data/'engine1_metadata.parquet').set_index('account_id')
    frame[TAX]=frame[KEY].map(pinned.taxonomy);frame[SIGN]=frame[KEY].map(pinned.sign)
    panel=Panel(frame,data/'calendar_ada_exact.parquet',device)
    trace=[];start=time.time()
    for kind in cfg['models']:
        for target in cfg['targets']:
            task=kind+'_'+target;path=root/task;path.mkdir(exist_ok=True)
            if (path/'COMPLETE.json').exists():continue
            j=cfg['targets'].index(target)
            values=panel.values[j]
            refs=[]
            stds=[]
            for i in range(len(panel.ids)):
                finite=np.isfinite(values[i])
                for origin in range(20,panel.size-20+1):
                    if finite[origin-20:origin+20].all():
                        refs.append((i,origin));stds.append(values[i,origin-20:origin].std())
            refs=np.asarray(refs,dtype=np.int64)
            if not len(refs):raise ValueError('No complete training windows')
            stds=np.asarray(stds);floor=max(.05*np.median(stds[stds>0]),1e-8)
            eval_ids=np.flatnonzero(np.isfinite(values[:,-20:]).all(axis=1))
            participation=pd.DataFrame(dict(account_id=panel.ids,training_windows=np.bincount(refs[:,0],minlength=len(panel.ids)),forecast_eligible=np.isin(np.arange(len(panel.ids)),eval_ids)))
            participation.to_parquet(path/'participation.parquet',index=False)
            atomic_json(path/'scale.json',dict(floor=float(floor),positive_window_std_median=float(floor/.05),scope='training only'))
            torch.manual_seed(42);rng=np.random.default_rng(42)
            model=ProviderNetwork(kind,len(panel.flags)).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=5,min_lr=1e-6)
            tensor=torch.as_tensor(values,dtype=torch.float32,device=device)
            steps=torch.arange(20,device=device)
            def batch(r,truth=True):
                a=torch.as_tensor(r[:,0],device=device);o=torch.as_tensor(r[:,1],device=device)
                hist=tensor[a[:,None],o[:,None]-20+steps]
                center=hist[:,-1] if target=='saldo' else torch.zeros(len(r),device=device)
                scale=hist.std(dim=1,correction=0).clamp_min(float(floor))
                z=(hist-center[:,None])/scale[:,None]
                pred=model(z[...,None],panel.calendar[o[:,None]-20+steps],panel.calendar[o[:,None]+steps])
                if not truth:return center[:,None]+scale[:,None]*pred
                actual=tensor[a[:,None],o[:,None]+steps]
                normalized=(actual-center[:,None])/scale[:,None]
                return ((pred-normalized).double().square().mean()+1e-8).sqrt()
            first=1;checkpoint=path/'checkpoint.pt';history=[]
            if checkpoint.exists():
                saved=torch.load(checkpoint,map_location=device,weights_only=False)
                if saved['signature']!=signature or saved['config']!=cfg:raise ValueError('Resume inputs/code/config changed')
                model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
                rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
                first=saved['epoch']+1;history=saved['history']
            fixed=refs[np.random.default_rng(943).choice(len(refs),512)]
            # Balanced account sampling; then choose a valid origin for that account.
            unique=np.unique(refs[:,0]);by_account={i:refs[refs[:,0]==i] for i in unique}
            for epoch in range(first,76):
                model.train();total=0
                accounts=rng.permutation(np.r_[unique,rng.choice(unique,max(4096-len(unique),0))])
                schedule=np.stack([by_account[i][rng.integers(len(by_account[i]))] for i in accounts])
                for offset in range(0,len(schedule),128):
                    optimizer.zero_grad(set_to_none=True);loss=batch(schedule[offset:offset+128])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                    total+=loss.item()*len(schedule[offset:offset+128])
                model.eval()
                with torch.inference_mode():fixed_loss=float(np.mean([batch(fixed[i:i+128]).item() for i in range(0,len(fixed),128)]))
                scheduler.step(fixed_loss)
                row=dict(model=kind,target=target,epoch=epoch,train=total/len(schedule),fixed_train=fixed_loss,lr=optimizer.param_groups[0]['lr'])
                history.append(row)
                atomic_checkpoint(checkpoint,dict(config=cfg,signature=signature,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),history=history))
                atomic_parquet(path/'learning.parquet',pd.DataFrame(history))
                atomic_json(root/'status.json',dict(state='TRAINING',task=task,epoch=epoch,epochs=75,elapsed_seconds=round(time.time()-start),completed_tasks=len(list(root.glob('*/COMPLETE.json')))))
                print(json.dumps(row),flush=True)
            model.eval()
            with torch.inference_mode():
                pred=np.concatenate([batch(np.column_stack((eval_ids[i:i+128],np.full(len(eval_ids[i:i+128]),panel.size))),False).cpu().numpy() for i in range(0,len(eval_ids),128)])
            forecast=pd.DataFrame(dict(account_id=np.repeat(panel.ids[eval_ids],20),currency=np.repeat(panel.currencies[eval_ids],20),target=target,model=kind,fold='FUTURO',origin=panel.dates[panel.size-1],date=np.tile(panel.dates[panel.size:panel.size+20],len(eval_ids)),h=np.tile(np.arange(1,21),len(eval_ids)),forecast=pred.ravel(),observed=np.nan))
            atomic_parquet(path/'point_forecasts.parquet',forecast)
            atomic_json(path/'COMPLETE.json',dict(state='COMPLETE',accounts=len(eval_ids),epochs=75))
    atomic_json(root/'status.json',dict(state='COMPLETE',completed_tasks=6,elapsed_seconds=round(time.time()-start)))


if __name__=='__main__':
    import sys
    root=Path(sys.argv[2])
    with run_lock(root):
        try:run(sys.argv[1],root)
        except Exception as e:
            atomic_json(root/'status.json',dict(state='FAILED',message=str(e)));raise
