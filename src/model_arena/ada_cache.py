"""Disk-backed series and reusable causal window indices; no zero imputation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .ada_config import TRAINABLE
from .experiment_console import atomic_json,atomic_parquet
from .mac_experiment_data import KEY,DATE,TAX,SIGN,VALUES


def make_panel(root,frame):
    root=Path(root);cache=root/'cache';cache.mkdir(exist_ok=True)
    cal=pd.read_parquet(root/'data/calendar_ada_exact.parquet').set_index('fecha')
    cal.index=cal.index.astype(str)
    if not cal.index.is_unique or not cal.index.is_monotonic_increasing or not np.isin(cal.to_numpy(),[0,1]).all():
        raise ValueError('Sorted unique binary calendar required')
    first,last=frame[DATE].min(),frame[DATE].max()
    axis=cal.loc[first:last].index
    if set(frame[DATE])-set(axis):raise ValueError('Source dates fall outside the authoritative calendar')
    if last not in axis or len(cal.loc[last:].iloc[1:])<20 or len(axis)<100:
        raise ValueError('Calendar/history must cover L20, F1–F3 and 20 known future dates')
    calendar=cal.loc[first:].iloc[:len(axis)+20]
    inventory=frame.groupby(KEY,sort=True).tail(1).sort_values(KEY)
    inventory=inventory[[KEY,'currency_id','gl_account_id',TAX,SIGN]].rename(columns={KEY:'account_id','currency_id':'currency',TAX:'taxonomy',SIGN:'sign'}).reset_index(drop=True)
    atomic_parquet(cache/'inventory.parquet',inventory)
    pd.DataFrame(calendar).reset_index().to_parquet(cache/'calendar.parquet',index=False)
    ids=pd.Index(inventory.account_id)
    dates=pd.Index(axis)
    for target,column in zip(('saldo','variacion'),VALUES):
        values=np.lib.format.open_memmap(cache/(target+'.npy'),mode='w+',dtype='float64',shape=(len(ids),len(axis)))
        values[:]=np.nan
        for aid,g in frame.groupby(KEY,sort=False):
            values[ids.get_loc(aid),dates.get_indexer(g[DATE])]=g[column].to_numpy(dtype=float)
        values.flush();del values
    atomic_json(cache/'panel.json',dict(size=len(axis),accounts=len(ids),dates=calendar.index.tolist()))
    return CachedPanel(root)


class CachedPanel:
    def __init__(self,root):
        self.root=Path(root);cache=self.root/'cache'
        meta=json.loads((cache/'panel.json').read_text())
        inv=pd.read_parquet(cache/'inventory.parquet')
        cal=pd.read_parquet(cache/'calendar.parquet').set_index('fecha')
        self.size=meta['size'];self.ids=pd.Index(inv.account_id);self.dates=pd.Index(meta['dates'])
        self.inventory=inv;self.currencies=inv.currency.to_numpy();self.gl_ids=inv.gl_account_id.to_numpy()
        self.values=[np.load(cache/(t+'.npy'),mmap_mode='r') for t in ('saldo','variacion')]
        self.flags=cal.columns.tolist();self.calendar=torch.as_tensor(cal.to_numpy(dtype=np.float32,copy=True))
        self.taxes=np.broadcast_to(inv.taxonomy.to_numpy()[:,None],(len(inv),self.size))
        self.signs=np.broadcast_to(inv.sign.to_numpy()[:,None],(len(inv),self.size))
        self.device=torch.device('cpu')

    def cuts(self):
        return [dict(fold=name,end=end,origin=self.dates[end-1],first=self.dates[end],last=self.dates[end+19])
                for name,end in [('F1',self.size-60),('F2',self.size-40),('F3',self.size-20),('FUTURO',self.size)]]


def windows(panel,target,fold):
    directory=panel.root/'cache'/fold['fold']/target
    receipt=directory/'windows.json'
    if receipt.exists():return json.loads(receipt.read_text())
    directory.mkdir(parents=True,exist_ok=True)
    values=panel.values[('saldo','variacion').index(target)];end=fold['end']
    train=panel.inventory.taxonomy.eq(TRAINABLE).to_numpy()
    counts=np.zeros(len(panel.ids),dtype=np.int64)
    # Two bounded passes avoid keeping the complete window population in RAM.
    def origins(i):
        if not train[i]:return np.empty(0,dtype=np.int32)
        finite=np.isfinite(values[i,:end])
        valid=np.lib.stride_tricks.sliding_window_view(finite,40).all(axis=1)
        return np.flatnonzero(valid).astype(np.int32)+20
    for i in range(len(panel.ids)):counts[i]=len(origins(i))
    n=int(counts.sum())
    if not n:raise ValueError('No complete TRAINABLE windows at '+fold['fold']+'/'+target)
    refs=np.lib.format.open_memmap(directory/'refs.npy',mode='w+',dtype='int32',shape=(n,2))
    deviations=np.lib.format.open_memmap(directory/'positive_std.npy',mode='w+',dtype='float64',shape=(n,))
    offsets=np.r_[0,counts.cumsum()];positive=0
    for i in np.flatnonzero(counts):
        o=origins(i);refs[offsets[i]:offsets[i+1],0]=i;refs[offsets[i]:offsets[i+1],1]=o
        hist=values[i,o[:,None]-20+np.arange(20)]
        sd=hist.std(axis=1);sd=sd[sd>0]
        deviations[positive:positive+len(sd)]=sd;positive+=len(sd)
    if positive:
        block=deviations[:positive];mid=positive//2
        block.partition([mid-1,mid] if positive%2==0 else mid)
        median=float((block[mid-1]+block[mid])/2 if positive%2==0 else block[mid])
    else:median=0.
    refs.flush();deviations.flush()
    eligible=np.isfinite(values[:,end-20:end]).all(axis=1)
    participation=panel.inventory[['account_id','taxonomy']].copy()
    participation['training_windows']=counts;participation['forecast_eligible']=eligible
    participation['reason']=np.where(eligible,'','INSUFFICIENT_OR_INCOMPLETE_CONTEXT')
    atomic_parquet(directory/'participation.parquet',participation)
    np.save(directory/'offsets.npy',offsets)
    result=dict(refs=n,floor=max(.05*median,1e-8),training_accounts=int((counts>0).sum()),
                forecast_accounts=int(eligible.sum()),origin=fold['origin'],latest_training_label=panel.dates[end-1])
    atomic_json(receipt,result)
    return result
