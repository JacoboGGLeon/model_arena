"""Execute the original 0.1.10 fit/batch engine; optionally adapt its input/output."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import sys
import time

import numpy as np
import torch
from torch import nn


@lru_cache
def runtime():
    root = Path(__file__).parent / "_mac_runtime" / "entrenamiento"
    for path in reversed(sorted(root.glob("libraries/*/src"))):
        if str(path) not in sys.path:
            sys.path.insert(0,str(path))
    from agentic_forecasting import ExperimentSpec, Series
    from agentic_forecasting.calendar import CalendarTable
    from agentic_forecasting.curve_models import CurveTFT, fit_curves, fit_neural, make_batch
    return SimpleNamespace(**locals())


class AffineOutput(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.model = network
        self.target_names = network.target_names

    def forward(self, features):
        output = self.model(features).double()
        return (output * features["affine_ratio"] + features["affine_offset"]).float()


class NativeFit(nn.Module):
    """Use the baseline's normalized target, so both arms have the identical MAE objective."""
    def __init__(self, fold, mode, width, lr, epochs):
        super().__init__()
        r = runtime()
        self.fold = fold
        self.mode = mode
        self.series = [
            r.Series(str(a), fold.panel.dates.tolist(),fold.panel.values[:,i].T,
                     str(fold.panel.currencies[i]),1,"seen")
            for i,a in enumerate(fold.panel.ids)
        ]
        self.calendar = r.CalendarTable(fold.panel.dates.tolist(),fold.panel.calendar.cpu().numpy(),
                                        list(fold.panel.flags),"frozen-input")
        cfg = fold.config
        self.spec = r.ExperimentSpec(epochs=epochs,samples_per_epoch=cfg.samples,
                                     batch_size=cfg.batch_size,calendar_features=len(fold.panel.flags),
                                     learning_rate=lr,seed=cfg.seed)
        self.candidate = SimpleNamespace(
            id=f"original_gru_X3_{mode}",family="encoder_decoder",encoder_kind="gru",
            encoder_design="single",inputs="X3",depth=2,decoder_depth=1,width=width,
            lr=lr,weight_decay=.00001,activation="GELU",target=fold.signal,
            interval={"method":"mad","window":20,"multiplier":2.})
        self.id_lookup = {s.id:i for i,s in enumerate(self.series)}

    def cached_inputs(self):
        panel = self.fold.panel
        if not hasattr(panel, "original_window_cache"):
            panel.original_window_cache = {}
        cached = panel.original_window_cache.get(self.fold.signal)
        if cached is None:
            target = ("saldo","variacion").index(self.fold.signal)
            values = panel.values[target]
            windows = np.lib.stride_tricks.sliding_window_view(values,self.spec.window,axis=1)
            scale = np.maximum(np.maximum(np.median(abs(windows),axis=2),
                               np.quantile(windows,.75,axis=2)-np.quantile(windows,.25,axis=2)),1.)
            arrays = (np.nan_to_num(np.arcsinh(windows/scale[:,:,None])).astype("float32"),
                      np.nan_to_num(scale).astype("float32"))
            cached = tuple(torch.as_tensor(array,device=panel.device) for array in arrays)
            panel.original_window_cache[self.fold.signal] = cached
        return cached

    def batch(self, series, refs, spec, candidate, device, calendar, observed):
        from .mac_experiment_model import encode
        ids = np.array([self.id_lookup[series[i].id] for i,_ in refs])
        origins = np.array([origin for _,origin in refs])
        steps = np.arange(spec.window)
        past = origins[:,None]-spec.window+steps
        future = origins[:,None]+np.arange(spec.horizon)
        z, scales = self.cached_inputs()
        original = scales[ids,origins-spec.window]
        features = dict(history_y=z[ids,origins-spec.window][...,None],scales=original[:,None],
                        history_calendar=self.fold.panel.calendar[past],future_calendar=self.fold.panel.calendar[future])
        truth = None
        if observed:
            truth = (self.fold.values[ids[:,None],future].float()/original[:,None])[...,None]
        if self.mode == "affine":
            history = self.fold.values[ids[:,None],past]
            normalized, center, scale = encode(history,self.fold.fit_scale[ids],candidate.target,"affine")
            features["history_y"] = normalized.float()[...,None]
            features["affine_offset"] = (center/original.double())[:,None,None,None]
            features["affine_ratio"] = (scale/original.double())[:,None,None,None]
        return features,None,truth

    def verify_baseline_batch(self, training):
        refs = [(i,self.spec.window+(i%5)) for i in range(min(len(training),32))]
        args = (training,refs,self.spec,self.candidate,self.fold.panel.device,self.calendar,True)
        expected,_,truth = runtime().make_batch(*args)
        actual,_,target = self.batch(*args)
        for key in ("history_y","scales","history_calendar","future_calendar"):
            torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
        torch.testing.assert_close(target,truth,rtol=0,atol=0)

    def evaluate_fold(self, ids, observed):
        self.model.eval()
        predictions, scores = [], []
        with torch.no_grad():
            for start in range(0,len(ids),self.spec.batch_size):
                batch = ids[start:start+self.spec.batch_size]
                features,_,truth = self.batch(self.series,[(i,self.fold.end) for i in batch],
                    self.spec,self.candidate,self.fold.panel.device,self.calendar,observed)
                values = self.model(features)[:,:,0,0]
                predictions.append((values.double()*features["scales"].double()).cpu().numpy())
                if observed:
                    scores.append((truth[:,:,0]-values).abs().mean(dim=1).cpu().numpy())
        return np.concatenate(predictions),np.concatenate(scores) if observed else None


def fit_native(fold, method, width, lr, epochs):
    r = runtime()
    estimator = NativeFit(fold,method,width,lr,epochs)
    training = [replace(estimator.series[i],values=estimator.series[i].values[:fold.end])
                for i in fold.fit_ids]
    timing_start = time.perf_counter()
    trace = []
    def on_epoch(row):
        trace.append(dict(epoch=row["epoch"],train=row["train_loss"],validation=None,
                          elapsed_seconds=time.perf_counter()-timing_start,
                          updates_per_epoch=int(np.ceil(max(fold.config.samples,len(training))/fold.config.batch_size))))
        if row["epoch"] in (1,epochs) or row["epoch"] % 15 == 0:
            print(f"{fold.signal} {method} origin={fold.end} epoch={row['epoch']}/{epochs} "
                  f"seconds={trace[-1]['elapsed_seconds']:.1f}",file=sys.stderr,flush=True)

    config = {"dropout":fold.config.dropout}
    if method == "post2":
        estimator.verify_baseline_batch(training)
        make_network = r.CurveTFT
    else:
        make_network = lambda *args: AffineOutput(r.CurveTFT(*args))
    with contextlib.redirect_stdout(io.StringIO()):
        estimator.model = r.fit_neural(series=training,end=fold.end,spec=estimator.spec,
            candidate=estimator.candidate,device=fold.panel.device,calendar=estimator.calendar,
            config=config,on_epoch=on_epoch,monitor=None,make_network=make_network,make_batch=estimator.batch)
    return estimator,trace
