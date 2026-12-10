"""Fixed joint X2 TFT experiment, original window transform and point Triplete."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .models.tft import Network, TFTParameters
from .mac_experiment import Panel, Fold, Settings, forecast_frame
from .mac_experiment_data import KEY, DATE, TAX, SIGN, read_sqlite
from .mac_experiment_model import triplete
from .mac_experiment_metrics import report
from .mac_experiment_alerts import alert_report


def make_network(flags, cfg):
    params = TFTParameters(encoder_kind='tft_compact', encoder_design='shared',
                           depth=cfg['encoder_depth'], decoder_depth=cfg['decoder_depth'], width=cfg['width'], activation='GELU',
                           lr=cfg['lr'], weight_decay=0., dropout=cfg['dropout'])
    model = Network(2,20,flags if cfg['input']=='X1' else 0,flags if cfg['input']=='X2' else 0,params,window=20,point=True)
    def remove_norm(module):
        for name, child in list(module.named_children()):
            if isinstance(child,nn.LayerNorm):
                setattr(module,name,nn.Identity())
            else:
                remove_norm(child)
    remove_norm(model)
    assert not any(isinstance(m,nn.LayerNorm) for m in model.modules())
    return model


def execute(base, destination, cfg, resume=False, stop_after=None):
    base, root = Path(base), Path(destination)
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device(cfg['device'])
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this experiment')
    frame = read_sqlite(base/'bundle/data/mac_input.sqlite')
    pinned = pd.read_parquet(base/'runs/ada-0110-original-full/engine1.parquet')
    latest = pinned.groupby('account_id').tail(1).set_index('account_id')
    complete = frame.groupby(KEY)[DATE].nunique().eq(frame[DATE].nunique())
    eligible = sorted(set(complete[complete].index)&set(latest[latest.taxonomy.eq('cuentas_entrenamiento')].index))
    ids = cfg['ids']
    if not set(ids)<=set(eligible):raise ValueError('Selected accounts are not eligible')
    frame = frame[frame[KEY].isin(ids)].copy()
    frame[TAX],frame[SIGN] = frame[KEY].map(latest.taxonomy),frame[KEY].map(latest.sign)
    panel = Panel(frame,base/'bundle/data/calendar_ada_exact.parquet',device)
    config = Settings(candidates=((cfg['width'],cfg['lr']),),samples=cfg['samples_per_epoch'],batch_size=cfg['batch_size'],train_epochs=cfg['epochs'],final_epochs=cfg['epochs'])
    from .experiment_console import atomic_json, atomic_parquet, atomic_checkpoint, input_signature
    import os, psutil
    plan = cfg
    signature=input_signature(base)
    checkpoint_path=root/'checkpoint.pt'
    saved=torch.load(checkpoint_path,map_location=device,weights_only=False) if resume else None
    if saved and (saved['config']!=cfg or saved['input_signature']!=signature):
        raise ValueError('Checkpoint configuration or frozen inputs changed')
    if resume and saved is None:raise ValueError('No resumable checkpoint')
    traces=saved['traces'].copy() if saved else []
    outputs=[]
    if saved and (root/'point_forecasts.parquet').exists():
        outputs=[pd.read_parquet(root/'point_forecasts.parquet')]
    atomic_json(root/'process.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
    elapsed_before=saved.get('elapsed_seconds',0) if saved else 0
    start_time=time.time()
    values=torch.as_tensor(panel.values.transpose(1,2,0),dtype=torch.float64,device=device)
    steps=torch.arange(20,device=device)
    def save_status(**kw):
        atomic_json(root/'status.json', dict(elapsed_seconds=elapsed_before+round(time.time()-start_time),**kw))
    for stage,end in [('F1',panel.size-60),('F2',panel.size-40),('F3',panel.size-20),('FUTURO',panel.size)]:
        if outputs and stage in pd.concat(outputs).fold.unique():continue
        folds=[Fold(panel,signal,end,config) for signal in ('saldo','variacion')]
        torch.manual_seed(cfg['seed'])
        rng=np.random.default_rng(cfg['seed'])
        model=make_network(len(panel.flags),cfg).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=0)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=5,min_lr=1e-6)
        fit_ids=np.intersect1d(folds[0].fit_ids,folds[1].fit_ids)
        def batch(accounts,origins,truth=True):
            a=torch.as_tensor(accounts,device=device)
            o=torch.as_tensor(origins,device=device)
            hist=values[a[:,None],o[:,None]-20+steps]
            scale=torch.maximum(hist.abs().quantile(.5,dim=1),hist.quantile(.75,dim=1)-hist.quantile(.25,dim=1)).clamp_min(1)
            future=panel.calendar[o[:,None]+steps] if cfg['input']=='X2' else None
            past=panel.calendar[o[:,None]-20+steps] if cfg['input']=='X1' else None
            pred=model((hist/scale[:,None]).asinh().float(),past,future).squeeze(-1).double()*scale[:,None]
            if not truth:return pred,None
            actual=values[a[:,None],o[:,None]+steps]
            losses=[]
            for j,fold in enumerate(folds):
                losses.append(triplete(pred[:,:,j],actual[:,:,j],hist[:,-1,j],torch.zeros_like(scale[:,j]),
                    scale[:,j],fold.fit_scale[a],fold.threshold[a],fold.signal))
            return pred,torch.stack(losses,dim=-1)
        monitor_rng=np.random.default_rng(943)
        monitor_ids=monitor_rng.choice(fit_ids,512)
        monitor_ends=monitor_rng.integers(20,end-20+1,size=512)
        first_epoch=1
        if saved and saved['fold']==stage:
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            rng.bit_generator.state=saved['numpy_rng']
            torch.set_rng_state(saved['torch_rng'].cpu())
            if device.type=='cuda':torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
            first_epoch=saved['epoch']+1
        for epoch in range(first_epoch,cfg['epochs']+1):
            model.train()
            accounts=rng.permutation(np.r_[fit_ids,rng.choice(fit_ids,max(cfg['samples_per_epoch']-len(fit_ids),0))])
            origins=rng.integers(20,end-20+1,size=len(accounts))
            total=np.zeros(2)
            for offset in range(0,len(accounts),cfg['batch_size']):
                optimizer.zero_grad(set_to_none=True)
                _,losses=batch(accounts[offset:offset+cfg['batch_size']],origins[offset:offset+cfg['batch_size']])
                loss=losses.mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite Triplete')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total+=losses.detach().sum(0).cpu().numpy()
            model.eval()
            with torch.inference_mode():
                fixed_targets=np.mean([batch(monitor_ids[i:i+128],monitor_ends[i:i+128])[1].mean(0).cpu().numpy() for i in range(0,512,128)],axis=0)
                fixed=float(fixed_targets.mean())
            scheduler.step(fixed)
            row=dict(fold=stage,epoch=epoch,train=float(total.mean()/len(accounts)),
                     train_saldo=float(total[0]/len(accounts)),train_variacion=float(total[1]/len(accounts)),
                     fixed_train=float(fixed),fixed_saldo=float(fixed_targets[0]),fixed_variacion=float(fixed_targets[1]),lr=optimizer.param_groups[0]['lr'])
            traces.append(row)
            atomic_checkpoint(checkpoint_path,dict(config=cfg,input_signature=signature,fold=stage,epoch=epoch,
                model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],traces=traces.copy(),
                elapsed_seconds=elapsed_before+round(time.time()-start_time)))
            atomic_parquet(root/'learning.parquet',pd.DataFrame(traces))
            save_status(state='TRAINING',**row)
            print(json.dumps(row),flush=True)
            if stop_after is not None and len(traces)>=stop_after:
                save_status(state='INTERRUPTED',**row)
                return
        torch.save(dict(state_dict=model.state_dict(),plan=plan),root/f'model_{stage}.pt')
        eval_ids=np.intersect1d(folds[0].eval_ids,folds[1].eval_ids)
        with torch.inference_mode():
            predicted=batch(eval_ids,np.full(len(eval_ids),end),False)[0].cpu().numpy()
        for j,fold in enumerate(folds):
            outputs.append(forecast_frame(fold,eval_ids,predicted[:,:,j],cfg['model'],stage,np.zeros(len(eval_ids),dtype=int)))
            baseline=np.repeat(panel.values[j,eval_ids,end-1:end],20,axis=1) if j==0 else np.zeros((len(eval_ids),20))
            outputs.append(forecast_frame(fold,eval_ids,baseline,'persistencia',stage,np.zeros(len(eval_ids),dtype=int)))
        atomic_parquet(root/'point_forecasts.parquet',pd.concat(outputs))
    forecasts=pd.concat(outputs)
    save_status(state='EVALUATING',fold='FUTURO',epoch=cfg['epochs'])
    report(forecasts,panel,root)
    alert_report(forecasts,panel,root)
    save_status(state='COMPLETE',fold='FUTURO',epoch=cfg['epochs'])


if __name__=='__main__':
    import argparse
    from .experiment_console import run_lock, atomic_json
    parser=argparse.ArgumentParser()
    parser.add_argument('base');parser.add_argument('run');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args()
    root=Path(args.run)
    with run_lock(root):
        try:
            execute(args.base,root,json.loads((root/'plan.json').read_text()),args.resume,args.stop_after)
        except Exception as exc:
            atomic_json(root/'status.json',dict(state='FAILED',message=str(exc)))
            raise
