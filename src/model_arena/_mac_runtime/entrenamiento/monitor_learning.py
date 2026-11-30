"""Post-epoch fixed-set loss measurement. No optimizer or checkpoint selection."""
from model_arena.timing import timed
import numpy as np
import torch
from model_arena.approximation import trajectory_loss
from types import SimpleNamespace
from model_arena.mad import point_forecast
from model_arena.disk import check_space
from model_arena.loss_store import write_parquet
from agentic_forecasting.curve_models import make_batch,CURVE_PROBS

def build_monitor(training,full,end,spec,candidate,device,calendar,fold,cfg,detail_path=None):
    targets = [candidate.target] if getattr(candidate, 'target', None) else ['saldo','variacion']
    requested=cfg.get('loss_monitor_accounts',128)
    limit=len(training) if requested is None else int(requested)
    if limit<1:raise ValueError('loss_monitor_accounts debe ser positivo')
    rng=np.random.default_rng(spec.seed+901)
    selected=sorted(rng.choice(len(training),min(limit,len(training)),replace=False).tolist())
    origins=rng.integers(max(spec.window,spec.horizon),end-spec.horizon+1,size=len(selected))
    train_refs=list(zip(selected,origins.tolist()))
    validation_refs=[(i,end) for i in selected] if fold!='FUTURO' else []
    epoch_counters={}
    point = point_forecast(candidate)
    outputs = 1 if point else len(CURVE_PROBS)
    if detail_path is not None:
        from pathlib import Path
        detail_path=Path(detail_path)
        detail_path.parent.mkdir(parents=True,exist_ok=True)
        detail_path.mkdir(exist_ok=True)
        detail_path.with_suffix(".parquet").unlink(missing_ok=True)
        # This is called only when the fit has no completed checkpoint.
        for old in detail_path.glob("epoch_*.parquet"):
            old.unlink()
    @timed("monitor")
    def measure(model):
        if detail_path is not None:
            check_space(detail_path, stage=f"{candidate.id} {fold} época")
        component=getattr(model,"label_index",None)
        epoch=epoch_counters.get(component,0)+1
        epoch_counters[component]=epoch
        details=[]
        previous=model.training;model.eval()
        def loss(series,refs,split):
            total=np.zeros(len(targets),dtype=np.float64);count=0
            with torch.inference_mode():
                for start in range(0,len(refs),spec.batch_size):
                    member = candidate
                    if getattr(candidate, "approximation", False):
                        member = SimpleNamespace(**dict(vars(candidate), label_index=model.label_index))
                    features,_,truth=make_batch(series,refs[start:start+spec.batch_size],spec,member,device,calendar,True)
                    residual=truth.unsqueeze(-1)-model(features)
                    tau=truth.new_tensor(CURVE_PROBS)
                    elements=(residual.abs() if point else torch.maximum(tau*residual,(tau-1)*residual)).double()
                    if getattr(candidate, "approximation", False):
                        elements = trajectory_loss(residual.double()).expand_as(residual)
                    total+=elements.sum(dim=(0,1,3)).cpu().numpy()
                    individual=elements.mean(dim=(1,3)).cpu().numpy()
                    for (index,origin),values in zip(refs[start:start+spec.batch_size],individual):
                        item=series[index]
                        for target,value in zip(targets,values):
                            details.append(dict(account_id=item.id,currency=item.currency,budget=item.budget,
                                cohort=item.cohort,taxonomy='cuentas_entrenamiento',candidate=candidate.id,
                                fold=fold,target=target,split=split,epoch=epoch,loss=float(value),
                                n_observations=spec.horizon*outputs))
                    count+=len(truth)*spec.horizon*outputs
            return dict(zip(targets,total/count if count else [None]*len(targets)))
        try:
            train=loss(training,train_refs,'train');validation=loss(full,validation_refs,'validation')
            if detail_path is not None and details:
                import polars as pl
                path=detail_path/f"epoch_{epoch:04d}.parquet"
                current=pl.DataFrame(details)
                if component in (1,2):
                    previous_rows=pl.read_parquet(path)
                    keys=['account_id','target','split','epoch','candidate','fold']
                    current=current.join(previous_rows.select(*keys,pl.col('loss').alias('prior_loss'),
                        pl.col('n_observations').alias('prior_n')),on=keys,validate='1:1',how='left')
                    if current['prior_n'].null_count() or current.height!=previous_rows.height:
                        raise ValueError('Componentes de seguimiento con distinta población')
                    current=current.with_columns(
                        ((pl.col('loss')*pl.col('n_observations')+pl.col('prior_loss')*pl.col('prior_n')) /
                         (pl.col('n_observations')+pl.col('prior_n'))).alias('loss'),
                        (pl.col('n_observations')+pl.col('prior_n')).alias('n_observations')
                    ).drop('prior_loss','prior_n')
                write_parquet(current,path)
            return {**{f'fixed_train_{t}':train.get(t) for t in ['saldo','variacion']}, **{f'fixed_validation_{t}':validation.get(t) for t in ['saldo','variacion']}}
        finally:model.train(previous)
    measure.selection=dict(account_ids=[training[i].id for i in selected],train_origins=[o for i,o in train_refs],validation_origin=end if validation_refs else None,seed=spec.seed+901)
    return measure
