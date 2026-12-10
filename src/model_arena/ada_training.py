"""Shared fit/predict math for fixed and HPO ADA runs, with full epoch resume."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .ada_cache import windows
from .ada_models import network
from .ada_config import TRAINABLE
from .experiment_console import atomic_checkpoint,atomic_json,atomic_parquet


class Task:
    def __init__(self,panel,config,kind,target,fold,path,signature,parameters=None):
        self.panel=panel;self.config=config;self.kind=kind;self.target=target;self.fold=fold;self.path=Path(path)
        self.parameters=parameters or dict(lr=config.lr);self.signature=signature
        self.path.mkdir(parents=True,exist_ok=True)
        self.spec=windows(panel,target,fold);self.device=torch.device(config.device)
        directory=panel.root/'cache'/fold['fold']/target
        self.refs=np.load(directory/'refs.npy',mmap_mode='r');self.offsets=np.load(directory/'offsets.npy')
        self.participation=pd.read_parquet(directory/'participation.parquet')
        self.values=panel.values[('saldo','variacion').index(target)]
        torch.manual_seed(config.seed);self.rng=np.random.default_rng(config.seed)
        self.model=network(kind,len(panel.flags),parameters).to(self.device)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=self.parameters['lr'],weight_decay=0)
        self.scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer,factor=.5,patience=5,min_lr=1e-6)
        self.calendar=panel.calendar.to(self.device)
        self.history=[];self.epoch=0
        checkpoint=self.path/'checkpoint.pt'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location=self.device,weights_only=False)
            if saved['signature']!=signature or saved['parameters']!=self.parameters or saved['fold']!=fold:
                raise ValueError('Checkpoint data, implementation or parameters changed')
            self.model.load_state_dict(saved['model']);self.optimizer.load_state_dict(saved['optimizer']);self.scheduler.load_state_dict(saved['scheduler'])
            self.rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu())
            if self.device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
            self.epoch=saved['epoch'];self.history=saved['history']

    def batch(self,refs,truth=True):
        a,o=refs[:,0],refs[:,1];steps=np.arange(20)
        hist=torch.as_tensor(np.array(self.values[a[:,None],o[:,None]-20+steps],copy=True),dtype=torch.float32,device=self.device)
        center=hist[:,-1] if self.target=='saldo' else torch.zeros(len(a),device=self.device)
        scale=hist.std(dim=1,correction=0).clamp_min(self.spec['floor'])
        z=(hist-center[:,None])/scale[:,None]
        past=torch.as_tensor(o[:,None]-20+steps,device=self.device)
        future=torch.as_tensor(o[:,None]+steps,device=self.device)
        prediction=self.model(z[...,None],self.calendar[past],self.calendar[future])
        if not truth:return center[:,None]+scale[:,None]*prediction
        actual=torch.as_tensor(np.array(self.values[a[:,None],o[:,None]+steps],copy=True),dtype=torch.float32,device=self.device)
        normalized=(actual-center[:,None])/scale[:,None]
        return (prediction-normalized).double().square()

    def fit(self,epochs,progress):
        train=np.flatnonzero(self.participation.training_windows.gt(0))
        fixed=self.refs[np.random.default_rng(943).choice(len(self.refs),512)]
        for epoch in range(self.epoch+1,epochs+1):
            self.model.train();total=0.
            accounts=self.rng.permutation(np.r_[train,self.rng.choice(train,max(self.config.samples_per_epoch-len(train),0))])
            indices=np.array([self.rng.integers(self.offsets[i],self.offsets[i+1]) for i in accounts])
            schedule=self.refs[indices]
            for offset in range(0,len(schedule),self.config.batch_size):
                block=schedule[offset:offset+self.config.batch_size]
                if int(block[:,1].max())+20>self.fold['end']:raise ValueError('Training label crosses origin')
                self.optimizer.zero_grad(set_to_none=True);loss=(self.batch(block).mean()+1e-8).sqrt()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True);self.optimizer.step()
                total+=loss.item()*len(block)
            self.model.eval()
            with torch.inference_mode():
                monitor=float(np.mean([(self.batch(fixed[i:i+128]).mean()+1e-8).sqrt().item() for i in range(0,512,128)]))
            self.scheduler.step(monitor)
            row=dict(model=self.kind,target=self.target,fold=self.fold['fold'],epoch=epoch,train=total/len(schedule),fixed_train=monitor,lr=self.optimizer.param_groups[0]['lr'])
            self.history.append(row);self.epoch=epoch
            atomic_checkpoint(self.path/'checkpoint.pt',dict(signature=self.signature,parameters=self.parameters,fold=self.fold,
                epoch=epoch,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),
                numpy_rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else [],history=self.history))
            atomic_parquet(self.path/'learning.parquet',pd.DataFrame(self.history));progress(row)
        atomic_json(self.path/'COMPLETE.json',dict(epochs=self.epoch,origin=self.fold['origin'],parameters=self.parameters))

    def validation(self):
        if self.fold['fold']=='FUTURO':raise ValueError('No future observed targets')
        eligible=self.participation.forecast_eligible & self.panel.inventory.taxonomy.eq(TRAINABLE)
        ids=np.flatnonzero(eligible & np.isfinite(self.values[:,self.fold['end']:self.fold['end']+20]).all(axis=1))
        if not len(ids):raise ValueError('No trainable validation accounts')
        total=0.;n=0;self.model.eval()
        with torch.inference_mode():
            for start in range(0,len(ids),128):
                block=ids[start:start+128];r=np.column_stack((block,np.full(len(block),self.fold['end'])))
                loss=self.batch(r);total+=loss.sum().item();n+=loss.numel()
        return float(np.sqrt(total/n+1e-8))

    def predict(self):
        end=self.fold['end'];ids=np.flatnonzero(self.participation.forecast_eligible)
        frames=[];self.model.eval()
        with torch.inference_mode():
            for offset in range(0,len(ids),128):
                block=ids[offset:offset+128];r=np.column_stack((block,np.full(len(block),end)))
                prediction=self.batch(r,False).cpu().numpy()
                if not np.isfinite(prediction).all():raise ValueError('Nonfinite forecast')
                actual=self.values[block,end:end+20] if end<self.panel.size else np.full_like(prediction,np.nan)
                frames.append(pd.DataFrame(dict(account_id=np.repeat(self.panel.ids[block],20),currency=np.repeat(self.panel.currencies[block],20),
                    target=self.target,model=self.kind,fold=self.fold['fold'],origin=self.fold['origin'],
                    date=np.tile(self.panel.dates[end:end+20],len(block)),h=np.tile(np.arange(1,21),len(block)),forecast=prediction.ravel(),observed=actual.ravel())))
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def tune(panel,config,root,signature,progress):
    import optuna
    import pickle
    from .ada_models import suggest
    root=Path(root);selected={}
    for kind in config.models:
        for target in config.targets:
            name=kind+'_'+target
            sampler_path=root/(name+'-sampler.pkl')
            sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(seed=config.seed)
            study=optuna.create_study(study_name=name,storage='sqlite:///'+str((root/'hpo.sqlite').resolve()),
                direction='minimize',sampler=sampler,load_if_exists=True)
            def save_sampler(study,trial=None):
                temporary=sampler_path.with_suffix('.tmp.pkl')
                temporary.write_bytes(pickle.dumps(study.sampler));temporary.replace(sampler_path)
            # A killed process leaves RUNNING trials; retry their exact parameters explicitly.
            for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
                study.tell(trial.number,state=optuna.trial.TrialState.FAIL)
                study.enqueue_trial(trial.params,user_attrs={'resume_trial':trial.user_attrs.get('resume_trial',trial.number)})
            def objective(trial):
                parameters=suggest(trial,kind);scores=[]
                save_sampler(study)
                for fold in panel.cuts()[:3]:
                    task=Task(panel,config,kind,target,fold,root/'trials'/name/str(trial.user_attrs.get('resume_trial',trial.number))/fold['fold'],signature,parameters)
                    task.fit(config.hpo_epochs,lambda row:progress(row|dict(phase='HPO',trial=trial.number)))
                    scores.append(task.validation())
                    trial.set_user_attr(fold['fold']+'_RMSE',scores[-1])
                trial.set_user_attr('parameters',parameters)
                return float(np.mean(scores))
            completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
            if completed<config.hpo_trials:
                study.optimize(objective,n_trials=config.hpo_trials-completed,callbacks=[save_sampler])
            best=study.best_trial
            selected[name]=dict(parameters=best.user_attrs['parameters'],trial=best.number,score=best.value,
                                selection_folds=['F1','F2','F3'],independent_test=False)
            atomic_json(root/'selection.json',selected)
            study.trials_dataframe().to_parquet(root/(name+'-trials.parquet'),index=False)
    return selected
