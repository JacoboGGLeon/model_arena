"""Train and evaluate the same experiment from either storage adapter."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import __version__
from .mac_experiment_data import DATE, KEY, SIGN, TARGETS, TAX, VALUES, load_contract
from .mac_experiment_model import DirectGRU, encode, movement, original_gru, original_scale, triplete
from .mad import mad_envelopes

WINDOW = HORIZON = 20
TRAINABLE = "cuentas_entrenamiento"
ATYPICAL = "cuentas_atipicos"
EVALUABLE = (TRAINABLE, ATYPICAL)


@dataclass(frozen=True)
class Settings:
    candidates: tuple = ((24, .001), (32, .003))
    train_epochs: int = 15
    final_epochs: int = 75
    patience: int = 3
    samples: int = 1024
    batch_size: int = 128
    seed: int = 42
    dropout: float = .1
    native_fit: bool = False


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Panel:
    def __init__(self, frame, calendar_file, device):
        calendar = pd.read_parquet(calendar_file).set_index("fecha")
        calendar.index = calendar.index.astype(str)
        if not calendar.index.is_unique or not calendar.index.is_monotonic_increasing:
            raise ValueError("Expected sorted and unique calendar dates")
        self.ids = pd.Index(frame[KEY].unique())
        first, last = frame[DATE].min(), frame[DATE].max()
        observed_axis = calendar.loc[first:last].index
        if set(observed_axis) != set(frame[DATE]) or len(observed_axis) < WINDOW + 5 * HORIZON:
            raise ValueError("Panel and MAC calendar do not share the observed axis")
        self.size = len(observed_axis)
        calendar = calendar.loc[first:].iloc[:self.size + HORIZON]
        if len(calendar) != self.size + HORIZON or not np.isin(calendar.to_numpy(), [0, 1]).all():
            raise ValueError("Expected binary calendar with a complete future horizon")
        self.dates = calendar.index
        self.calendar = torch.as_tensor(calendar.to_numpy(dtype=np.float32, copy=True), device=device)
        self.flags = list(calendar.columns)
        self.values = np.stack([self.pivot(frame, name, observed_axis).to_numpy() for name in VALUES])
        self.taxes = self.pivot(frame, TAX, observed_axis).to_numpy()
        self.signs = self.pivot(frame, SIGN, observed_axis).to_numpy()
        identity = frame.drop_duplicates(KEY).set_index(KEY).reindex(self.ids)
        self.currencies = identity.currency_id.to_numpy()
        self.gl_ids = identity.gl_account_id.to_numpy()
        self.device = device

    def pivot(self, frame, name, axis):
        return frame.pivot(index=KEY, columns=DATE, values=name).reindex(index=self.ids, columns=axis)

    def cohort(self, end):
        history = np.isfinite(self.values[:, :, :end]).all(axis=0)
        full = history.all(axis=1)
        classified = self.taxes[:, end - 1]
        fit_ids = np.flatnonzero(full & (classified == TRAINABLE))
        eligible = full & np.isin(classified, EVALUABLE)
        if end < self.size:
            future = np.isfinite(self.values[:, :, end:end+HORIZON]).all(axis=(0, 2))
            eligible &= future
        return fit_ids, np.flatnonzero(eligible)


class Fold:
    def __init__(self, panel, signal, end, config):
        self.panel, self.signal, self.end, self.config = panel, signal, end, config
        self.fit_ids, self.eval_ids = panel.cohort(end)
        if not len(self.fit_ids) or not len(self.eval_ids):
            raise ValueError("Empty fold population")
        values = panel.values[TARGETS.index(signal)]
        self.values = torch.tensor(values, dtype=torch.float64, device=panel.device)
        fit = values[:, :end]
        valid_ids = np.flatnonzero(np.isfinite(fit).any(axis=1))
        scale = np.zeros(len(fit))
        scale[valid_ids] = np.nanstd(fit[valid_ids], axis=1)
        floor = np.median(scale[self.fit_ids][scale[self.fit_ids] > 0]) if (scale[self.fit_ids] > 0).any() else 1.
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, floor)
        changes = np.diff(fit, axis=1) if signal == "saldo" else fit
        active = np.isfinite(changes).any(axis=1)
        threshold = np.zeros(len(fit))
        threshold[active] = np.nanmedian(np.abs(changes[active]), axis=1) / scale[active]
        self.fit_scale = torch.as_tensor(scale, device=panel.device)
        self.threshold = torch.as_tensor(np.nan_to_num(threshold), device=panel.device)
        self.steps = np.arange(HORIZON)

    def batch(self, ids, origins, method):
        if hasattr(self.panel, "past_indices"):
            past = self.panel.past_indices[origins-WINDOW].astype(np.int64)
            future = self.panel.future_indices[origins-WINDOW].astype(np.int64)
        else:
            past = origins[:, None] - WINDOW + self.steps
            future = origins[:, None] + self.steps
        history = self.values[ids[:, None], past]
        normalized, center, scale = encode(history, self.fit_scale[ids], self.signal, method)
        return normalized.float()[..., None], self.panel.calendar[past], self.panel.calendar[future], history, center, scale

    def output(self, model, ids, origins, method, observed):
        z, past, future, history, center, scale = self.batch(ids, origins, method)
        raw = model(z, past, future).reshape(len(ids), HORIZON)
        forecast = center[:, None] + scale[:, None] * raw.double()
        if not observed:
            return forecast, None
        truth = self.values[ids[:, None], origins[:, None] + self.steps]
        if method in ("post2", "affine"):
            weight_scale = original_scale(history) if method == "affine" else scale
            score = ((forecast-truth) / weight_scale[:, None]).abs().mean(dim=1)
        else:
            score = triplete(forecast, truth, history[:, -1], center, scale, self.fit_scale[ids],
                             self.threshold[ids], self.signal)
        return forecast, score

    def evaluate(self, model, ids, method):
        if hasattr(model,"evaluate_fold"):
            return model.evaluate_fold(ids,self.end < self.panel.size)
        forecasts, losses = [], []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(ids), self.config.batch_size):
                batch = ids[start:start+self.config.batch_size]
                output, loss = self.output(model, batch, np.full(len(batch), self.end),
                                           method, self.end < self.panel.size)
                forecasts.append(output.cpu().numpy())
                if loss is not None:
                    losses.append(loss.cpu().numpy())
        result = np.concatenate(forecasts)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite forecast")
        return result, np.concatenate(losses) if losses else None


def fit(fold, candidate, method, epochs, prune, validate):
    cfg = fold.config
    width, lr = cfg.candidates[candidate]
    if cfg.native_fit:
        from .mac_native_gru import fit_native
        return fit_native(fold,method,width,lr,epochs)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    flags = len(fold.panel.flags)
    model = (original_gru(flags, width, 1, WINDOW, HORIZON, cfg.dropout, False) if method in ("post2", "affine")
             else DirectGRU(flags, width, 1, HORIZON, cfg.dropout)).to(fold.panel.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.00001)
    best, stale = float("inf"), 0
    trace = []
    evaluation_ids = np.intersect1d(fold.fit_ids, fold.eval_ids)
    for epoch in range(epochs):
        model.train()
        base = fold.fit_ids
        extra = rng.choice(base, max(cfg.samples - len(base), 0))
        samples = rng.permutation(np.r_[base, extra])
        ends = rng.integers(WINDOW, fold.end-HORIZON+1, size=len(samples))
        train_sum = 0.
        for start in range(0, len(samples), cfg.batch_size):
            block = slice(start, start+cfg.batch_size)
            batch = samples[block]
            optimizer.zero_grad(set_to_none=True)
            _, score = fold.output(model, batch, ends[block], method, True)
            loss = score.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            train_sum += loss.item() * len(batch)
        score = None
        if validate:
            _, losses = fold.evaluate(model, evaluation_ids, method)
            score = float(np.mean(losses))
            if score < best:
                best, stale = score, 0
            else:
                stale += 1
        row = {"epoch": epoch+1, "train": train_sum / len(samples), "validation": score}
        trace.append(row)
        if prune and stale >= cfg.patience:
            return None, trace
    return model, trace


def forecast_frame(fold, ids, forecast, name, stage, chosen):
    p = fold.panel
    end = fold.end
    n = len(ids)
    known_balance = p.values[0, ids, end-WINDOW:end]
    bounds = mad_envelopes(forecast[:, :, None, None], known_balance, target=fold.signal,
                           window=WINDOW, multiplier=2.)[:, :, 0]
    if end < p.size:
        actual = p.values[TARGETS.index(fold.signal), ids, end:end+HORIZON]
    else:
        actual = np.full_like(forecast, np.nan)
    last = p.values[TARGETS.index(fold.signal), ids, end-1:end]
    pred_move = np.diff(forecast, prepend=last, axis=1) if fold.signal == "saldo" else forecast
    real_move = np.diff(actual, prepend=last, axis=1) if fold.signal == "saldo" else actual
    return pd.DataFrame(dict(account_id=np.repeat(p.ids[ids], HORIZON), currency=np.repeat(p.currencies[ids], HORIZON),
          gl_account_id=np.repeat(p.gl_ids[ids], HORIZON), taxonomy=np.repeat(p.taxes[ids,end-1], HORIZON),
          sign=np.repeat(p.signs[ids,end-1], HORIZON), target=fold.signal, fold=stage, model=name,
          candidate=np.repeat(chosen, HORIZON), origin=p.dates[end-1], date=np.tile(p.dates[end:end+HORIZON], n),
          h=np.tile(np.arange(1,HORIZON+1), n), forecast=forecast.ravel(), observed=actual.ravel(),
          lower=bounds[...,0].ravel(), upper=bounds[...,2].ravel(),
          predicted_movement=pred_move.ravel(), observed_movement=real_move.ravel()))


def choose(panel, evidence):
    values = pd.concat(evidence)
    scores = values.groupby(["id","candidate"]).score.mean().unstack()
    fallback = values.groupby("candidate").score.mean().idxmin()
    return scores.reindex(range(len(panel.ids))).apply(
        lambda row: int(row.idxmin()) if row.notna().any() else int(fallback), axis=1).to_numpy()


def run(frame, calendar_path, contract_path, destination, *, device="cpu", config=Settings(), fx=None, cache=None, limit=None, methods=("post2","triplete")):
    if any(method not in ("post2","triplete","affine") for method in methods):
        raise ValueError("Unknown point protocol")
    if limit is not None and limit < 1:
        raise ValueError("Account limit must be positive")
    if cache is None:
        contract = load_contract(contract_path, frame, calendar_path)
        panel = Panel(frame,calendar_path,torch.device(device))
        if limit is not None:
            raise ValueError("Account limit requires the prepared windows")
    else:
        from .mac_window_cache import load
        contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
        panel = load(cache,contract_path,calendar_path,device,limit)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    ends = [panel.size - k*HORIZON for k in (4,3,2)]
    layout = dict(zip(("F1","F2","F3","TEST","FUTURO"), [*ends, panel.size-HORIZON, panel.size]))
    planned = {key: [panel.dates[v-1], panel.dates[v], panel.dates[v+HORIZON-1]] for key,v in layout.items()}
    save_json(root/"run.json", dict(version=__version__, input_sha256=contract["input_sha256"],
              calendar_sha256=contract["calendar_sha256"], settings=config.__dict__,
              torch=torch.__version__, device=device, cuts=planned, account_limit=limit, methods=methods,
              populations={k:dict(fit=len(panel.cohort(v)[0]), scored=len(panel.cohort(v)[1])) for k,v in layout.items()}))
    outputs, audit = [], []
    for signal in TARGETS:
        folds = {stage: Fold(panel, signal, end, config) for stage,end in layout.items()}
        for method in methods:
            evidence, forecasts, completed = [], {}, 0
            for candidate in range(len(config.candidates)):
                trial = []
                for stage in ("F1","F2","F3"):
                    fold = folds[stage]
                    model, trace = fit(fold, candidate, method, config.train_epochs, bool(completed), True)
                    audit.extend(dict(model=method,target=signal,candidate=candidate,fold=stage,**r) for r in trace)
                    print(f"{signal} {method} {candidate} {stage} {'pruned' if model is None else 'done'}", flush=True)
                    if model is None:
                        break
                    ids = fold.eval_ids
                    values, scores = fold.evaluate(model, ids, method)
                    seen = np.isin(ids, fold.fit_ids)
                    trial.append(pd.DataFrame(dict(id=ids[seen],candidate=candidate,score=scores[seen])))
                    forecasts[candidate,stage] = forecast_frame(fold,ids,values,method,stage,np.full(len(ids),candidate))
                else:
                    completed += 1
                    evidence.extend(trial)
            routing = choose(panel, evidence)
            for stage in ("F1","F2","F3"):
                for (candidate, key), result in forecasts.items():
                    if key == stage and all((candidate, f) in forecasts for f in ("F1","F2","F3")):
                        keep = routing[panel.ids.get_indexer(result.account_id)] == candidate
                        outputs.append(result.loc[keep])
            for stage in ("TEST","FUTURO"):
                fold = folds[stage]
                for candidate in np.unique(routing[fold.eval_ids]):
                    ids = fold.eval_ids[routing[fold.eval_ids] == candidate]
                    model, trace = fit(fold, int(candidate), method, config.final_epochs, False, False)
                    audit.extend(dict(model=method,target=signal,candidate=int(candidate),fold=stage,**r) for r in trace)
                    values, _ = fold.evaluate(model, ids, method)
                    outputs.append(forecast_frame(fold,ids,values,method,stage,np.full(len(ids),candidate)))
                    torch.save(model.state_dict(), root/f"{method}_{signal}_{stage}_{candidate}.pt")
                    print(f"{signal} {method} {candidate} {stage} done", flush=True)
        for stage, fold in folds.items():
            ids = fold.eval_ids
            last = panel.values[0,ids,fold.end-1] if signal == "saldo" else np.zeros(len(ids))
            outputs.append(forecast_frame(fold,ids,np.broadcast_to(last[:,None],(len(ids),HORIZON)),
                                          "persistencia",stage,np.full(len(ids),-1)))
    forecasts = pd.concat(outputs, ignore_index=True)
    forecasts.to_parquet(root/"point_forecasts.parquet", index=False)
    pd.DataFrame(audit).to_parquet(root/"learning.parquet", index=False)
    from .mac_experiment_metrics import report
    report(forecasts,panel,root)
    complete_reports(frame, forecasts, panel, root, fx)
    return root


def complete_reports(frame, forecasts, panel, root, fx=None):
    from .mac_experiment_alerts import alert_report
    from .mac_experiment_data import fingerprint

    observed = np.isfinite(panel.values).all(axis=0)
    days = panel.dates[:panel.size].to_numpy()
    history = pd.DataFrame({KEY:panel.ids,"observations":observed.sum(axis=1),
                            "first":days[observed.argmax(axis=1)],
                            "last":days[len(days)-1-observed[:,::-1].argmax(axis=1)]})
    history["complete_axis"] = history.observations == panel.size
    history.to_csv(root/"inventory.csv",index=False)
    alert_report(forecasts, panel, root, fx)
    import hashlib
    run = json.loads((root/"run.json").read_text(encoding="utf-8"))
    run["fx_sha256"] = hashlib.sha256(Path(fx).read_bytes()).hexdigest() if fx is not None else None
    if frame is not None and run["input_sha256"] != fingerprint(frame):
        raise ValueError("Input hash changed")
    run["status"] = "COMPLETED"
    save_json(root/"run.json",run)


def run_fixed_gru(frame, calendar_path, contract_path, destination, *, device="cpu", cache=None, limit=None, fx=None):
    """Compare original profile 03 GRU X3 vs affine with fixed weights architecture and objective."""
    config = Settings(candidates=((64,.001),), train_epochs=15, final_epochs=75, samples=2048)
    return run(frame,calendar_path,contract_path,destination,device=device,cache=cache,limit=limit,
               config=config,methods=("post2","affine"),fx=fx)


def run_native_gru(frame, calendar_path, contract_path, destination, *, device="cpu", cache=None, limit=None, fx=None):
    config = Settings(candidates=((64,.001),),train_epochs=15,final_epochs=75,samples=4096,native_fit=True)
    return run(frame,calendar_path,contract_path,destination,device=device,cache=cache,limit=limit,fx=fx,
               config=config,methods=("post2","affine"))
