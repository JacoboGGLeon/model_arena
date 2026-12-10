"""Fixed-configuration rolling origins for the existing X3 implementations.

Historical fits never see observations after their origin. The already published
final forecasts are copied verbatim, rather than refitted or reconstructed.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from . import final_x3
from .final_x3 import ProviderNetwork
from .experiment_console import atomic_json, atomic_parquet, atomic_checkpoint, is_running, run_lock
from .mac_experiment import Panel
from .mac_experiment_data import read_sqlite, KEY, DATE, TAX, SIGN


def data_directory(base):
    base = Path(base)
    return base/'bundle/data' if (base/'bundle/data').exists() else base/'data'


def prepare(base, name='backtest-x3-rmse-1000'):
    base = Path(base).resolve()
    root = base/'runs'/name
    if (root/'plan.json').exists():
        return root
    source = base/'runs/final-x3-rmse-1000'
    if json.loads((source/'status.json').read_text())['state'] != 'COMPLETE':
        raise ValueError('The original final forecasts must be complete')
    cfg = json.loads((source/'plan.json').read_text())
    calendar = pd.read_parquet(data_directory(base)/'calendar_ada_exact.parquet').fecha.astype(str)
    frame = read_sqlite(data_directory(base)/'mac_input.sqlite')
    axis = calendar[calendar.between(frame[DATE].min(), frame[DATE].max())].tolist()
    folds = [dict(fold=f'F{i+1}', end=len(axis)-60+20*i,
                  origin=axis[len(axis)-61+20*i], first=axis[len(axis)-60+20*i],
                  last=axis[len(axis)-41+20*i]) for i in range(3)]
    cfg.update(schema_version=1, trainer='backtest_x3', model=name, final_only=False,
               source_run=source.name, folds=folds, hpo=False,
               protocol='Three expanding-origin evaluations; fixed configuration; final forecasts preserved')
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'plan.json', cfg)
    atomic_json(root/'status.json', dict(state='CREATED', completed_tasks=0, total_tasks=18))
    return root


def launch(base, root):
    base, root = Path(base).resolve(), Path(root).resolve()
    with run_lock(root):
        if is_running(root):
            return json.loads((root/'process.json').read_text())['pid']
        if json.loads((root/'status.json').read_text()).get('state') == 'COMPLETE':
            return None
        env = os.environ.copy()
        env['PYTHONPATH'] = str(base/'src')+os.pathsep+env.get('PYTHONPATH', '')
        with (root/'stdout.log').open('ab') as out, (root/'stderr.log').open('ab') as err:
            proc = subprocess.Popen([sys.executable, '-m', 'model_arena.backtest_x3', str(base), str(root)],
                                    cwd=base, env=env, stdout=out, stderr=err,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        atomic_json(root/'process.json', dict(pid=proc.pid, created=psutil.Process(proc.pid).create_time()))
    return proc.pid


def training_windows(values, end, window=20, horizon=20):
    """All labels end before the origin; missing observations never become zeros."""
    refs, stds = [], []
    for i, row in enumerate(values):
        finite = np.isfinite(row)
        for origin in range(window, end-horizon+1):
            if finite[origin-window:origin+horizon].all():
                refs.append((i, origin))
                stds.append(row[origin-window:origin].std())
    refs = np.asarray(refs, dtype=np.int64)
    stds = np.asarray(stds)
    if not len(refs):
        raise ValueError('No complete training windows before cutoff')
    positive = stds[stds > 0]
    floor = max(.05*float(np.median(positive)), 1e-8) if len(positive) else 1e-8
    return refs, floor


def fit_target(panel, kind, target, fold, cfg, path, signature, progress):
    path.mkdir(parents=True, exist_ok=True)
    end = fold['end']
    values = panel.values[cfg['targets'].index(target)]
    refs, floor = training_windows(values, end)
    # Eligibility uses the available context only. Missing later actuals stay NaN.
    eval_ids = np.flatnonzero(np.isfinite(values[:,end-20:end]).all(axis=1))
    atomic_parquet(path/'participation.parquet', pd.DataFrame(dict(
        account_id=panel.ids, training_windows=np.bincount(refs[:,0], minlength=len(panel.ids)),
        forecast_eligible=np.isin(np.arange(len(panel.ids)), eval_ids))))
    atomic_json(path/'scale.json', dict(floor=floor, scope='training only', origin=fold['origin'],
                                      latest_training_label=panel.dates[end-1]))
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    model = ProviderNetwork(kind, len(panel.flags)).to(panel.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=5, min_lr=1e-6)
    tensor = torch.as_tensor(values, dtype=torch.float32, device=panel.device)
    steps = torch.arange(20, device=panel.device)

    def batch(r, truth=True):
        a = torch.as_tensor(r[:,0], device=panel.device)
        o = torch.as_tensor(r[:,1], device=panel.device)
        hist = tensor[a[:,None], o[:,None]-20+steps]
        center = hist[:,-1] if target=='saldo' else torch.zeros(len(r), device=panel.device)
        scale = hist.std(dim=1, correction=0).clamp_min(floor)
        z = (hist-center[:,None])/scale[:,None]
        prediction = model(z[...,None], panel.calendar[o[:,None]-20+steps], panel.calendar[o[:,None]+steps])
        if not truth:
            return center[:,None]+scale[:,None]*prediction
        if int(o.max())+20 > end:
            raise ValueError('A training label would cross the evaluation origin')
        actual = tensor[a[:,None], o[:,None]+steps]
        normalized = (actual-center[:,None])/scale[:,None]
        return ((prediction-normalized).double().square().mean()+1e-8).sqrt()

    checkpoint = path/'checkpoint.pt'
    first, history = 1, []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=panel.device, weights_only=False)
        if saved['signature'] != signature or saved['config'] != cfg or saved['fold'] != fold:
            raise ValueError('Resume inputs/code/config changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        first, history = saved['epoch']+1, saved['history']
    fixed = refs[np.random.default_rng(943).choice(len(refs), 512)]
    unique = np.unique(refs[:,0])
    by_account = {i: refs[refs[:,0]==i] for i in unique}
    for epoch in range(first, cfg['epochs']+1):
        model.train()
        total = 0.
        accounts = rng.permutation(np.r_[unique,rng.choice(unique,max(cfg['samples_per_epoch']-len(unique),0))])
        schedule = np.stack([by_account[i][rng.integers(len(by_account[i]))] for i in accounts])
        for offset in range(0, len(schedule), cfg['batch_size']):
            block = schedule[offset:offset+cfg['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            loss = batch(block)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(block)
        model.eval()
        with torch.inference_mode():
            fixed_loss = float(np.mean([batch(fixed[i:i+128]).item() for i in range(0,len(fixed),128)]))
        scheduler.step(fixed_loss)
        row = dict(model=kind, target=target, fold=fold['fold'], epoch=epoch,
                   train=total/len(schedule), fixed_train=fixed_loss, lr=optimizer.param_groups[0]['lr'])
        history.append(row)
        atomic_checkpoint(checkpoint, dict(config=cfg, signature=signature, fold=fold, epoch=epoch,
            model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), history=history))
        atomic_parquet(path/'learning.parquet', pd.DataFrame(history))
        progress(epoch)
        print(json.dumps(row), flush=True)
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate([batch(np.column_stack((eval_ids[i:i+128],np.full(len(eval_ids[i:i+128]),end))),False).cpu().numpy()
                               for i in range(0,len(eval_ids),128)])
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite forecast')
    actual = values[eval_ids,end:end+20]
    result = pd.DataFrame(dict(account_id=np.repeat(panel.ids[eval_ids],20),
        currency=np.repeat(panel.currencies[eval_ids],20), target=target, model=kind,
        fold=fold['fold'], origin=fold['origin'], date=np.tile(panel.dates[end:end+20],len(eval_ids)),
        h=np.tile(np.arange(1,21),len(eval_ids)), forecast=pred.ravel(), observed=actual.ravel()))
    atomic_parquet(path/'point_forecasts.parquet', result)
    atomic_json(path/'COMPLETE.json', dict(state='COMPLETE', accounts=len(eval_ids), epochs=cfg['epochs'], origin=fold['origin']))


def run(base, root):
    base, root = Path(base), Path(root)
    cfg = json.loads((root/'plan.json').read_text())
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the registered experiment')
    data = data_directory(base)
    signature = dict(providers=cfg['providers'])
    for path in [Path(__file__),Path(final_x3.__file__),data/'mac_input.sqlite',
                 data/'calendar_ada_exact.parquet',data/'engine1_metadata.parquet']:
        with path.open('rb') as handle:
            signature[path.name] = hashlib.file_digest(handle,'sha256').hexdigest()
    source = base/'runs'/cfg['source_run']
    for kind in cfg['models']:
        for target in cfg['targets']:
            p = source/(kind+'_'+target)/'point_forecasts.parquet'
            signature[kind+'_'+target] = hashlib.sha256(p.read_bytes()).hexdigest()
    atomic_json(root/'lineage.json', signature)
    frame = read_sqlite(data/'mac_input.sqlite')
    metadata = pd.read_parquet(data/'engine1_metadata.parquet').set_index('account_id')
    frame[TAX] = frame[KEY].map(metadata.taxonomy)
    frame[SIGN] = frame[KEY].map(metadata.sign)
    panel = Panel(frame,data/'calendar_ada_exact.parquet',torch.device('cuda'))
    start = time.time()
    for fold in cfg['folds']:
        for kind in cfg['models']:
            for target in cfg['targets']:
                path = root/fold['fold']/(kind+'_'+target)
                if (path/'COMPLETE.json').exists():
                    continue
                def progress(epoch):
                    atomic_json(root/'status.json',dict(state='TRAINING',fold=fold['fold'],
                        task=kind+'_'+target,epoch=epoch,epochs=cfg['epochs'],total_tasks=18,
                        completed_tasks=len(list(root.glob('F*/*/COMPLETE.json'))),
                        elapsed_seconds=round(time.time()-start)))
                progress(0)
                fit_target(panel,kind,target,fold,cfg,path,signature,progress)
    atomic_json(root/'status.json',dict(state='POSTPROCESSING',completed_tasks=18,total_tasks=18))
    for kind in cfg['models']:
        dest = root/kind
        dest.mkdir(exist_ok=True)
        frames = []
        traces = []
        for target in cfg['targets']:
            for fold in cfg['folds']:
                task = root/fold['fold']/(kind+'_'+target)
                frames.append(pd.read_parquet(task/'point_forecasts.parquet'))
                traces.append(pd.read_parquet(task/'learning.parquet'))
            frames.append(pd.read_parquet(source/(kind+'_'+target)/'point_forecasts.parquet'))
            traces.append(pd.read_parquet(source/(kind+'_'+target)/'learning.parquet').assign(fold='FUTURO'))
        result = pd.concat(frames,ignore_index=True)
        atomic_parquet(dest/'point_forecasts.parquet',result)
        atomic_parquet(dest/'learning.parquet',pd.concat(traces,ignore_index=True))
    from .fast_publications import build
    from .ewma_postprocess import prepare as prepare_ewma
    from .ewma_mac_postprocess import prepare as prepare_mac
    for kind in cfg['models']:
        snapshot = build(base,root,kind)
        prepare_ewma(snapshot)
        prepare_mac(base,snapshot)
    atomic_json(root/'status.json',dict(state='COMPLETE',completed_tasks=18,total_tasks=18,
        elapsed_seconds=round(time.time()-start),publications=cfg['models']))


if __name__ == '__main__':
    base, root = Path(sys.argv[1]), Path(sys.argv[2])
    with run_lock(root):
        atomic_json(root/'process.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
        try:
            run(base,root)
        except Exception as error:
            atomic_json(root/'status.json',dict(state='FAILED',message=str(error)))
            raise
