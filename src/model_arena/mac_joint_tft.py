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


def make_network(flags):
    params = TFTParameters(encoder_kind='tft_compact', encoder_design='shared',
                           depth=2, decoder_depth=2, width=32, activation='GELU',
                           lr=.001, weight_decay=0., dropout=.1)
    model = Network(2,20,0,flags,params,window=20,point=True)
    def remove_norm(module):
        for name, child in list(module.named_children()):
            if isinstance(child,nn.LayerNorm):
                setattr(module,name,nn.Identity())
            else:
                remove_norm(child)
    remove_norm(model)
    assert not any(isinstance(m,nn.LayerNorm) for m in model.modules())
    return model


def run(base, destination):
    base, root = Path(base), Path(destination)
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this experiment')
    frame = read_sqlite(base/'bundle/data/mac_input.sqlite')
    pinned = pd.read_parquet(base/'runs/ada-0110-original-full/engine1.parquet')
    latest = pinned.groupby('account_id').tail(1).set_index('account_id')
    complete = frame.groupby(KEY)[DATE].nunique().eq(frame[DATE].nunique())
    eligible = sorted(set(complete[complete].index)&set(latest[latest.taxonomy.eq('cuentas_entrenamiento')].index))
    old = json.loads((base/'runs/ada-0110-original-50/series_selection.json').read_text())['ids']
    extras = np.random.default_rng(42).choice(sorted(set(eligible)-set(old)),50,replace=False).tolist()
    ids = sorted(old+extras)
    frame = frame[frame[KEY].isin(ids)].copy()
    frame[TAX],frame[SIGN] = frame[KEY].map(latest.taxonomy),frame[KEY].map(latest.sign)
    panel = Panel(frame,base/'bundle/data/calendar_ada_exact.parquet',device)
    config = Settings(candidates=((32,.001),),samples=4096,batch_size=128,train_epochs=75,final_epochs=75)
    plan = dict(model='joint_tft_x2_triplete',series=100,ids=ids,epochs=75,window=20,horizon=20,
                encoder='tft_compact',encoder_depth=2,decoder_depth=2,width=32,activation='GELU',
                layer_norm=False,weight_decay=0,dropout=.1,lr=.001,
                scheduler=dict(name='ReduceLROnPlateau',factor=.5,patience=5,min_lr=1e-6,monitor='fixed_training_triplete'),
                transform='original: asinh(history/scale), prediction*scale',
                objective='mean across targets: level + .5 trajectory + .25 magnitude + .25 direction',
                bands='original MAD',hpo=False,samples_per_epoch=4096,batch_size=128,seed=42)
    (root/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    traces, outputs = [],[]
    start_time=time.time()
    values=torch.as_tensor(panel.values.transpose(1,2,0),dtype=torch.float64,device=device)
    steps=torch.arange(20,device=device)
    def save_status(**kw):
        (root/'status.json').write_text(json.dumps(dict(elapsed_seconds=round(time.time()-start_time),**kw),indent=2))
    for stage,end in [('F1',panel.size-60),('F2',panel.size-40),('F3',panel.size-20),('FUTURO',panel.size)]:
        folds=[Fold(panel,signal,end,config) for signal in ('saldo','variacion')]
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        model=make_network(len(panel.flags)).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=5,min_lr=1e-6)
        fit_ids=np.intersect1d(folds[0].fit_ids,folds[1].fit_ids)
        def batch(accounts,origins,truth=True):
            a=torch.as_tensor(accounts,device=device)
            o=torch.as_tensor(origins,device=device)
            hist=values[a[:,None],o[:,None]-20+steps]
            scale=torch.maximum(hist.abs().quantile(.5,dim=1),hist.quantile(.75,dim=1)-hist.quantile(.25,dim=1)).clamp_min(1)
            future=panel.calendar[o[:,None]+steps]
            pred=model((hist/scale[:,None]).asinh().float(),None,future).squeeze(-1).double()*scale[:,None]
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
        for epoch in range(1,76):
            model.train()
            accounts=rng.permutation(np.r_[fit_ids,rng.choice(fit_ids,4096-len(fit_ids))])
            origins=rng.integers(20,end-20+1,size=len(accounts))
            total=np.zeros(2)
            for offset in range(0,len(accounts),128):
                optimizer.zero_grad(set_to_none=True)
                _,losses=batch(accounts[offset:offset+128],origins[offset:offset+128])
                loss=losses.mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite Triplete')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total+=losses.detach().sum(0).cpu().numpy()
            model.eval()
            with torch.inference_mode():
                fixed=np.mean([batch(monitor_ids[i:i+128],monitor_ends[i:i+128])[1].mean().item() for i in range(0,512,128)])
            scheduler.step(fixed)
            row=dict(fold=stage,epoch=epoch,train=float(total.mean()/len(accounts)),
                     train_saldo=float(total[0]/len(accounts)),train_variacion=float(total[1]/len(accounts)),
                     fixed_train=float(fixed),lr=optimizer.param_groups[0]['lr'])
            traces.append(row)
            pd.DataFrame(traces).to_parquet(root/'learning.parquet',index=False)
            save_status(state='TRAINING',**row)
            print(json.dumps(row),flush=True)
        torch.save(dict(state_dict=model.state_dict(),plan=plan),root/f'model_{stage}.pt')
        eval_ids=np.intersect1d(folds[0].eval_ids,folds[1].eval_ids)
        with torch.inference_mode():
            predicted=batch(eval_ids,np.full(len(eval_ids),end),False)[0].cpu().numpy()
        for j,fold in enumerate(folds):
            outputs.append(forecast_frame(fold,eval_ids,predicted[:,:,j],'joint_tft_x2_triplete',stage,np.zeros(len(eval_ids),dtype=int)))
            baseline=np.repeat(panel.values[j,eval_ids,end-1:end],20,axis=1) if j==0 else np.zeros((len(eval_ids),20))
            outputs.append(forecast_frame(fold,eval_ids,baseline,'persistencia',stage,np.zeros(len(eval_ids),dtype=int)))
        pd.concat(outputs).to_parquet(root/'point_forecasts.parquet',index=False)
    forecasts=pd.concat(outputs)
    report(forecasts,panel,root)
    alert_report(forecasts,panel,root)
    save_status(state='COMPLETE',fold='FUTURO',epoch=75)


if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2])
