"""Temporal competition, persisted candidates, and winner-only inference."""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import pickle
import hashlib
import math
from model_arena.timing import timed
import numpy as np
import optuna
import polars as pl
import torch
from model_arena.disk import check_space, DiskSpaceError
from model_arena.hpo_resume import enqueue_interrupted
from model_arena.pruning import optimize_complete, make_pruner, report_epoch, trial_records, enqueue_encoder_schedule
from model_arena.loss_store import write_parquet
from entrenar_curvas import (ROOT, read, write, spec_for, execute, sha, make_frame)
from agentic_forecasting import Series
from agentic_forecasting.data import weighted_entropy
from model_arena.winner_selection import assignments
from model_arena.models.engine import temporal_folds
from model_arena.input_spec import study_plan
from model_arena.profiles.forecasters import model_definitions
from model_arena.scoring import pinball_error
from curvas_modelo import CurveTFT, fit_curves, predict_curves
from curvas_metricas import REFERENCE
from curvas_contrato import KIND, RESULT
from observatorio_cuentas.calendar import read_calendar


def population(run, config, spec):
    if (run/"preparation.json").exists():
        from model_arena.prepared import shared_population
        return shared_population(run, Series)
    axis = read(run/'source/operational_axis.json')['dates']
    axis = axis[-config['observations']:] if config.get('observations') else axis
    initial = len(axis)-3*spec.horizon
    if initial < spec.window+spec.horizon:
        raise ValueError('Historia insuficiente para tres folds')
    data = (
        pl.scan_parquet(run / "source/engine1.parquet")
        .select("account_id", "date", "taxonomy", "balance", "variation", "currency")
        .filter(pl.col("date").is_in(axis))
        .sort("account_id", "date")
        .collect()
    )
    seen, atypical, inventory, exclusions = [], [], [], []
    for (aid,), group in data.group_by('account_id', maintain_order=True):
        tax = group['taxonomy'][0]
        if tax not in ('cuentas_entrenamiento','cuentas_atipicos'):
            continue
        values = group.select('balance','variation').to_numpy()
        if group['date'].to_list() != axis or not np.isfinite(values).all():
            exclusions.append(dict(account_id=aid,taxonomy=tax,reason='EJE_INCOMPLETO_O_NO_FINITO'))
            continue
        budget = 1 if config['curvas'].get('policies', {}).get('segmenter') == 'none' else min(10,int(weighted_entropy(values[:initial,0])*10)+1)
        cohort = 'seen' if tax == 'cuentas_entrenamiento' else 'zero_shot'
        item = Series(aid,axis,values,group['currency'][0],budget,cohort)
        (seen if cohort == 'seen' else atypical).append(item)
        inventory.append(dict(account_id=aid,currency=item.currency,budget=budget,cohort=cohort,taxonomy=tax))
    write(run/'elegibilidad.json',dict(exclusiones=exclusions,entrenables=len(seen),atipicas=len(atypical)))
    if not seen:
        raise ValueError('Sin entrenables elegibles, revisar elegibilidad.json')
    return axis, seen, atypical, pl.DataFrame(inventory)


def candidate_for(trial, inp, cfg, *, window=20):
    from model_arena.models.complete import MAC_ACTIVATIONS
    from model_arena.contracts import SearchSpec

    family = cfg.get("family", "encoder_decoder")
    search = SearchSpec(width=cfg["widths"], depth=cfg["depths"], decoder_depth=cfg["decoder_depths"],
                        lr_range=cfg["lr_range"], wd_range=cfg["wd_range"], dropout=cfg["dropout"],
                        activation=cfg.get("activations", list(MAC_ACTIVATIONS)))
    params = model_definitions()[family].suggest(trial, cfg, search, window=window)
    default_id = f"{inp}_T{trial.number:04d}" if family == "encoder_decoder" else f"{inp}_{family}_T{trial.number:04d}"
    return SimpleNamespace(id=trial.user_attrs.get("resume_candidate_id", default_id),
                           inputs=inp, family=family, **params)


def loss_rows(frame, candidate, inventory):
    error = (pl.col('observed')-pl.col('forecast'))/pl.col('scale')
    if getattr(candidate, "approximation", False):
        e = pl.col("forecast") - pl.col("reference_value")
        group = ["account_id","currency","target","fold","component"]
        return (frame.filter(pl.col("method") != REFERENCE).group_by(group)
                .agg(e.abs().mean().alias("mae"), e.pow(2).mean().sqrt().alias("rmse"),
                     pl.col("scale").first())
                .with_columns(((pl.col("mae")+pl.col("rmse"))/2).alias("score"))
                .join(inventory.select("account_id","budget","cohort"),on="account_id",validate="m:1")
                .with_columns(pl.lit(candidate.id).alias("candidate"),pl.lit(candidate.inputs).alias("input"),
                              pl.lit(candidate.family).alias("family")))
    tau = pl.col('component').replace_strict({'Q2.5':.025,'Q50':.5,'Q97.5':.975})
    frame = frame.filter(pl.col('method') != REFERENCE)
    if getattr(candidate, 'selection_metric', None) == 'scaled_mae':
        frame = frame.filter(pl.col('component') == 'Q50')
        loss = error.abs()
    else:
        loss = pinball_error(error, tau, maximum=pl.max_horizontal)
    return (frame.with_columns(loss.alias('score'))
        .group_by('account_id','currency','target','fold').agg(pl.col('score').mean())
        .join(inventory.select('account_id','budget','cohort'),on='account_id',validate='m:1')
        .with_columns(pl.lit(candidate.id).alias('candidate'),pl.lit(candidate.inputs).alias('input'),
            pl.lit(getattr(candidate,'family','encoder_decoder')).alias('family')))


@timed("history_write")
def persist_history(root, candidate, fold, rows):
    frame = pl.DataFrame([dict(candidate=candidate,fold=fold,**row) for row in rows],
        schema_overrides={name:pl.Float64 for name in ["validation_loss","fixed_train_saldo",
        "fixed_train_variacion","fixed_validation_saldo","fixed_validation_variacion"]})
    write_parquet(frame, root/'loss'/f'{candidate}_{fold}.parquet')


def combine_history(root):
    files = sorted((root/'loss').glob('*.parquet'))
    stems = {p.stem for p in files}
    frames = [pl.read_parquet(path) for path in files]
    frames += [pl.read_csv(path,schema_overrides={k:pl.Float64 for k in
        ['validation_loss','fixed_train_saldo','fixed_train_variacion','fixed_validation_saldo','fixed_validation_variacion']})
        for path in sorted((root/'loss').glob('*.csv')) if path.stem not in stems]
    if not frames:raise ValueError('No se generaron curvas de entrenamiento')
    combined=pl.concat(frames,how='diagonal_relaxed').sort('candidate','fold','epoch')
    path=root/'training_history.parquet'
    write_parquet(combined,path)
    return path


def fit_saved(root, seen, dates, end, spec, candidate, fold, device, calendar, cfg, *, trial=None, fold_index=0):
    definition = model_definitions()[getattr(candidate, "family", "encoder_decoder")]
    device = getattr(definition, "device", device)
    if fold=='FUTURO':spec=replace(spec,epochs=int(cfg.get('final_epochs',spec.epochs)))
    if spec.epochs<1:raise ValueError('Épocas debe ser positivo')
    path = root/'modelos'/f'{candidate.id}_{fold}.pt'
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        saved = torch.load(path,map_location=device,weights_only=False)
        if torch.device(device).type == "cuda":
            tree = getattr(candidate, "family", "") == "lightgbm"
            backend = "lightgbm-opencl" if tree else "pytorch-cuda"
            count = 3 if getattr(candidate, "approximation", False) else 1
            evidence = saved.get("training_backends", [])
            if len(evidence) != count or any(item.get("backend") != backend for item in evidence):
                raise ValueError(f"Checkpoint sin evidencia de entrenamiento en GPU: {path.name}")
        from agentic_forecasting.curve_models import restore_network
        model = restore_network(spec,candidate,cfg['dropout']).to(device)
        if saved.get('upstream_provenance') != getattr(getattr(model, 'external', None), 'provenance', None):
            raise ValueError('Cambió la implementación upstream del checkpoint')
        if cfg.get('calendar_sha256') and (
            saved.get('calendar_sha256') != calendar.source_sha256
            or saved.get('candidate', {}).get('input_features') != getattr(candidate, 'input_features', None)
        ):
            raise ValueError('Checkpoint incompatible con el esquema de calendario del candidato')
        state = saved['state_dict']
        if not getattr(candidate, 'approximation', False) and not hasattr(model, 'external') and state and not next(iter(state)).startswith('network.'):
            state = {'network.' + key: value for key, value in state.items()}
        model.load_state_dict(state)
        history = saved.get('training_history')
        if not history:
            raise ValueError('El checkpoint no contiene curvas de pérdida; usa una corrida de esta entrega')
        if not (root/"loss"/f"{candidate.id}_{fold}.parquet").exists():
            persist_history(root, candidate.id, fold, history)
        return model
    check_space(root, stage=f"ajuste {candidate.id} {fold}")
    known = [Series(s.id,dates,s.values[:end],s.currency,s.budget,s.cohort) for s in seen]
    for src, dst in zip(seen, known):
        dst.mad_labels = getattr(src, "mad_labels", None)
    history = []
    def on_epoch(row):
        history.append(row)
        persist_history(root, candidate.id, fold, history)
        if trial is not None:
            value = float(row['fixed_validation_'+candidate.target]) if getattr(candidate,'target',None) else float(np.mean([row['fixed_validation_saldo'],row['fixed_validation_variacion']]))
            report_epoch(trial,value,epoch=row['epoch'],fold_index=fold_index,
                epochs_per_fold=spec.epochs,fold=fold)
    print(f'Ajustando {candidate.id} · {fold} · {len(known)} cuentas', flush=True)
    from monitor_learning import build_monitor
    monitor=build_monitor(known,seen,end,spec,candidate,device,calendar,fold,cfg,detail_path=root/"loss_entities"/f"{candidate.id}_{fold}")
    model = fit_curves(known,end,spec,candidate,device,calendar,cfg,on_epoch=on_epoch,monitor=monitor)
    heads = model.heads if hasattr(model, "heads") else [model]
    backends = []
    for head in heads:
        if getattr(candidate, "family", "") == "lightgbm":
            backends.append(head.external.training_backend)
        else:
            devices = {p.device.type for p in head.parameters() if p.requires_grad}
            if devices != {torch.device(device).type}:
                raise RuntimeError(f"Dispositivo incorrecto en los parámetros entrenables: {devices}")
            backends.append({"backend": "pytorch-" + torch.device(device).type})
    temp = path.with_suffix('.tmp')
    check_space(root, extra_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values())*2, stage="checkpoint")
    torch.save(dict(training_backends=backends,upstream_provenance=getattr(getattr(model, 'external', None), 'provenance', None),state_dict=model.state_dict(),candidate=vars(candidate),spec=asdict(spec),calendar_sha256=calendar.source_sha256,
                    training_history=history,loss_monitor=monitor.selection,end=end,fold=fold,scaling='asinh(history/scale); forecast*scale',version='0.11.0',training_account_ids=[s.id for s in seen]),temp)
    temp.replace(path)
    return model


def emit(model, series, dates, end, spec, candidate, fold, device, calendar):
    definition = model_definitions()[getattr(candidate, "family", "encoder_decoder")]
    device = getattr(definition, "device", device)
    known = [Series(s.id,dates,s.values[:end],s.currency,s.budget,s.cohort) for s in series]
    forecast, baseline = predict_curves(model,known,end,spec,candidate,device,calendar)
    observed = None if fold == 'FUTURO' else np.stack([s.values[end:end+spec.horizon] for s in series])
    history = np.stack([s.values[end-spec.window:end] for s in series])
    scales = np.maximum(np.maximum(np.median(np.abs(history),axis=1),np.quantile(history,.75,axis=1)-np.quantile(history,.25,axis=1)),1.)
    if getattr(candidate,'target',None):
        index = ('saldo','variacion').index(candidate.target)
        scales = scales[:,index:index+1]
        if observed is not None:observed = observed[...,index:index+1]
    frame = make_frame(forecast,baseline,observed,series,dates[end:end+spec.horizon],candidate,fold,dates[end-1],scales)
    if getattr(candidate, "approximation", False) and observed is not None:
        from model_arena.approximation import series_references
        labels = np.stack([series_references(s,end,spec.horizon,target=candidate.target,
                          window=candidate.interval["window"],multiplier=candidate.interval["multiplier"], method=candidate.interval["method"])
                          for s in series]).ravel()
        frame = frame.with_columns(pl.Series("reference_value", np.tile(labels, 2)))
    return frame


def run_study(run, config_path, device, *, stage="all"):
    config = read(config_path)
    if config["requested_accounts"] != 0:
        raise ValueError("Esta versión entrena el universo elegible completo. Usa requested_accounts=0")
    spec = spec_for(config)
    torch.set_num_threads(spec.cpu_threads)
    device = torch.device(device)
    root = run/'curvas';root.mkdir(exist_ok=True)
    identity = dict(config=config,codigo={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'arena_estudio.py',ROOT/'curvas_modelo.py',*list((ROOT/'libraries').rglob('*.py'))]})
    if (root/'identidad.json').exists() and read(root/'identidad.json')!=identity:
        raise ValueError('Usa una corrida nueva, cambió configuración o código')
    write(root/'identidad.json',identity)
    if not (run/'preparation.json').exists():
        execute(run,config_path,'ingesta',str(device))
    axis, seen, atypical, inventory = population(run,config,spec)
    full_seen = seen
    fraction = config['curvas'].get('hpo_fraction', 1.0)
    if fraction < 1:
        picked = set()
        for budget in sorted({s.budget for s in seen}):
            members = [s for s in seen if s.budget == budget]
            members.sort(key=lambda s: hashlib.sha256(json.dumps([spec.seed, s.id, s.currency]).encode()).digest())
            picked.update(s.id for s in members[:math.ceil(len(members) * fraction)])
        seen = [s for s in seen if s.id in picked]
        spec = replace(spec, samples_per_epoch=max(len(seen), math.ceil(fraction * max(len(full_seen), spec.samples_per_epoch))))
        write_parquet(inventory.filter(pl.col("account_id").is_in(sorted(picked))), root/"hpo_sample.parquet")
        print(f"HPO · {len(seen)} de {len(full_seen)} entrenables · {spec.samples_per_epoch} ventanas por época", flush=True)
    write_parquet(inventory,root/'inventory.parquet')
    calendar = read_calendar(ROOT/'data/calendar_authoritative.csv')
    dates = axis+calendar.after(axis[-1],spec.horizon)
    calendar.take(dates)
    folds = temporal_folds(len(axis), window=spec.window, horizon=spec.horizon, count=3, step=spec.horizon)
    if (config['curvas'].get('run_spec') or {}).get('trials_per_model_input'):
        if stage != 'tune':
            raise ValueError('Use MacProject tune/select/fit for reserved F3')
        folds = folds[:2]
    cfg=config['curvas'];candidates=[];score_frames=[];trials=[];trial_audit=[]
    (root/'predicciones').mkdir(exist_ok=True)
    for task in study_plan(cfg, spec.epochs):
        family, budget, target = (task[k] for k in ('family', 'trials', 'objective'))
        cfg={**config['curvas'],'family':family,'trials':budget,'target':target}
        cfg["model_options"] = cfg.get("model_options", {}).get(family, {})
        pooled_inputs = task.get('inputs')
        fixed_input = task.get('input')
        encoder_kinds = cfg.get('encoder_kinds', []) if model_definitions()[family].encoder_search else []
        mad = cfg.get('approximation', False) or cfg.get('interval', {}).get('method') == 'mad'
        if pooled_inputs:
            study_key = f'pooled_{family}_{target}'
            startup = task['startup_trials_per_input']
            sampler_options = dict(seed=spec.seed, n_startup_trials=startup * len(pooled_inputs))
        else:
            study_key = fixed_input if 'families' not in cfg else f'{fixed_input}_{family}'
            if target:
                study_key += f'_{target}'
            sampler_options = dict(seed=spec.seed+cfg['inputs'].index(fixed_input))
        if 'tpe_startup_trials' in task:
            sampler_options['n_startup_trials'] = task['tpe_startup_trials']
        sampler_path=root/f'{study_key}_sampler.pkl'
        sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(**sampler_options)
        pruner=make_pruner(cfg.get('pruner'),epochs_per_fold=spec.epochs)
        study=optuna.create_study(study_name=study_key,storage='sqlite:///'+str(root/'hpo.sqlite3'),load_if_exists=True,direction='minimize',sampler=sampler,pruner=pruner)
        if pooled_inputs:
            queued_slots = {trial.user_attrs.get('input_startup_slot') for trial in study.get_trials()}
            for round_index in range(startup):
                for input_index, alias in enumerate(pooled_inputs):
                    slot = round_index * len(pooled_inputs) + input_index
                    if slot in queued_slots:
                        continue
                    params = {'input': alias}
                    if encoder_kinds and (not mad or round_index < len(encoder_kinds)):
                        params['encoder_kind'] = encoder_kinds[round_index % len(encoder_kinds)]
                    study.enqueue_trial(params, user_attrs={'input_startup_slot': slot})
        elif encoder_kinds:
            if mad:
                if not study.get_trials():
                    for kind in encoder_kinds:
                        study.enqueue_trial({'encoder_kind': kind})
            else:
                enqueue_encoder_schedule(study, encoder_kinds, budget)

        def objective(trial):
            inp = trial.suggest_categorical('input', pooled_inputs) if pooled_inputs else fixed_input
            trial.set_user_attr('family', family)
            if target:
                trial.set_user_attr('target', target)
            if pooled_inputs:
                prefix = f'{inp}_{family}' + (f'_{target}' if target else '')
                trial.set_user_attr('candidate_id', trial.user_attrs.get('resume_candidate_id', f'{prefix}_T{trial.number:04d}'))
            check_space(root, stage=f'trial {inp} {trial.number}')
            candidate=candidate_for(trial,inp,cfg,window=spec.window)
            if 'input_specs' in cfg:
                candidate.input_features = cfg['input_specs'][inp]
                candidate.transform = cfg['policies']['transform']
                candidate.selection_metric = cfg['policies']['selection_metric']
            if mad:
                candidate.approximation = cfg.get("approximation", False)
                candidate.interval = cfg["interval"]
                candidate.selection_metric = cfg["policies"]["selection_metric"]
            if pooled_inputs:
                candidate.id = trial.user_attrs['candidate_id']
            elif 'families' in cfg and family=='encoder_decoder' and 'resume_candidate_id' not in trial.user_attrs:
                candidate.id=f'{inp}_{family}_T{trial.number:04d}'
            if target:
                candidate.target=target
                candidate.encoder_design='single'
                if not pooled_inputs and 'resume_candidate_id' not in trial.user_attrs:
                    candidate.id=study_key+f'_T{trial.number:04d}'
            trial.set_user_attr('reference_group',f'{inp}/{candidate.encoder_kind}' if pooled_inputs else candidate.encoder_kind)
            trial.set_user_attr('candidate_id',candidate.id)
            write(root/f'{candidate.id}.json',vars(candidate))
            scores=[]
            for fold_index,(fold,end) in enumerate(folds):
                path=root/'predicciones'/f'{candidate.id}_{fold}.parquet'
                if path.exists():
                    frame=pl.read_parquet(path)
                else:
                    model=fit_saved(root,seen,dates,end,spec,candidate,fold,device,calendar,cfg,trial=trial,fold_index=fold_index)
                    frame=emit(model,seen,dates,end,spec,candidate,fold,device,calendar)
                    write_parquet(frame,path)
                scores.append(loss_rows(frame,candidate,inventory))
            table=pl.concat(scores);write_parquet(table,root/f'{candidate.id}_scores.parquet')
            if getattr(candidate, 'approximation', False):
                return (table['score']/table['scale']).mean()
            return table['score'].mean()
        unguarded_objective=objective
        def objective(trial, implementation=unguarded_objective):
            try:
                return implementation(trial)
            except optuna.TrialPruned:
                raise
            except Exception as exc:
                if isinstance(exc, DiskSpaceError) or getattr(exc, "errno", None) == 28:
                    trial.set_user_attr("retry_after_disk", True)
                import traceback
                traceback.print_exc()
                raise
        enqueue_interrupted(study, study_key, pooled=bool(pooled_inputs))
        remaining=cfg['trials']-len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED)))
        def persist_sampler(study, trial):
            temp=sampler_path.with_suffix('.tmp')
            temp.write_bytes(pickle.dumps(study.sampler));temp.replace(sampler_path)
            audit=pl.DataFrame(trial_audit+trial_records(study,fixed_input),schema_overrides={
                'input':pl.String,'objective_value':pl.Float64,'last_intermediate_value':pl.Float64,
                'pruned_fold':pl.String,'pruned_epoch':pl.Int64})
            write_parquet(audit,root/'hpo_trials.parquet')
        if (cfg.get("run_spec") or {}).get("trials_per_model_input"):
            optimize_complete(study, objective, budget, persist_sampler)
        elif remaining>0:study.optimize(objective,n_trials=remaining,callbacks=[persist_sampler])
        trial_audit.extend(trial_records(study,fixed_input))
        if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
            raise ValueError('Sin candidato completo para '+study_key+'; revisa hpo_trials.parquet')
        for trial in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
            candidate_id=trial.user_attrs.get('candidate_id',f'{fixed_input}_T{trial.number:04d}')
            candidate=SimpleNamespace(**read(root/f'{candidate_id}.json'))
            candidates.append(candidate)
            score_frames.append(pl.read_parquet(root/f'{candidate.id}_scores.parquet'))
            trials.append(dict(**vars(candidate),score=trial.value))
        write(run/'estado_curvas.json',dict(estado='HPO',input=fixed_input,study=study_key,trials_completos=len(trials)))
    write_parquet(pl.DataFrame(trial_audit,schema_overrides={
        'input':pl.String,'objective_value':pl.Float64,'last_intermediate_value':pl.Float64,
        'pruned_fold':pl.String,'pruned_epoch':pl.Int64}),root/'hpo_trials.parquet')
    scores=pl.concat(score_frames,how='diagonal_relaxed')
    if 'family' in scores.columns:scores=scores.with_columns(pl.col('family').fill_null('encoder_decoder'))
    if 'component' in scores.columns:
        # Candidates must cover the same evaluation grid within each objective.
        grid = ['account_id','target','component','fold']
        counts = scores.group_by(['candidate', *grid]).len()
        if counts.filter(pl.col('len') != 1).height:
            raise ValueError('Duplicated component score in evaluation grid')
        expected = scores.select(grid).unique().group_by('target').len()
        actual = scores.group_by('target','candidate').len().join(expected,on='target',suffix='_expected')
        if actual.filter(pl.col('len') != pl.col('len_expected')).height:
            raise ValueError('Incomplete evaluation coverage across candidates')
    write_parquet(scores,root/'scores.parquet')
    write(root/'candidatos.json',trials)
    family_dims=(['target'] if config['curvas'].get('objectives') else [])+(['family'] if 'family' in scores.columns else [])
    if 'component' in scores.columns:family_dims.append('component')
    for name, groups in [('finalists_budget.parquet',['budget',*family_dims,'input']),('finalists_total.parquet',[*family_dims,'input'])]:
        finalists=scores.group_by(*groups,'candidate').agg(pl.col('score').mean()).sort(*groups,'score','candidate').unique(groups,keep='first')
        write_parquet(finalists,root/name)
    if fraction < 1:
        ranks = scores.with_columns((pl.col("score") / pl.col("scale")).alias("relative"))
        keys = ["budget", *family_dims, "input"]
        finalists = (ranks.group_by(*keys, "candidate").agg(pl.col("relative").mean())
                     .sort(*keys, "relative", "candidate").unique(keys, keep="first"))
        write_parquet(finalists, root/"finalists_budget.parquet")
        selected_ids = set(finalists["candidate"])
        outside = [s for s in full_seen if s.id not in picked]
        parts = [scores.filter(pl.col("candidate").is_in(sorted(selected_ids)))]
        for member in candidates:
            if member.id not in selected_ids or not outside:
                continue
            for fold, end in folds:
                if not (root/"modelos"/f"{member.id}_{fold}.pt").exists():
                    raise ValueError("Missing finalist checkpoint")
                model = fit_saved(root, seen, dates, end, spec, member, fold, device, calendar, config["curvas"])
                pred = emit(model, outside, dates, end, spec, member, fold, device, calendar)
                name = f"{member.id}_{fold}.parquet"
                sample_pred = pl.read_parquet(root/"predicciones"/name)
                write_parquet(pl.concat([sample_pred, pred]), root/"predicciones_finalistas"/name)
                parts.append(loss_rows(pred, member, inventory))
        write_parquet(pl.concat(parts), root/"selection_scores.parquet")
        print(f"Finalistas · {len(selected_ids)} configuraciones evaluadas sobre {len(full_seen)} entrenables", flush=True)
    if stage == "tune":
        combine_history(root)
        return root
    records=[];prior=[]
    for fold,end in [*folds,('FUTURO',len(axis))]:
        chosen=assignments(scores,inventory,candidates,prior, policy=cfg.get("policies"))
        chosen.write_parquet(root/f'winners_{fold}.parquet')
        pieces=[]
        for candidate in candidates:
            ids=set(chosen.filter(pl.col('candidate')==candidate.id)['account_id'])
            if not ids:continue
            model=fit_saved(root,seen,dates,end,spec,candidate,fold,device,calendar,cfg)
            group=[s for s in [*seen,*atypical] if s.id in ids]
            frame=emit(model,group,dates,end,spec,candidate,fold,device,calendar)
            if 'component' in chosen.columns:
                frame=frame.join(chosen.filter(pl.col('candidate')==candidate.id).select('account_id','target','component'),
                                 on=['account_id','target','component'],how='semi')
            pieces.append(frame.with_columns(pl.col('method').alias('candidate_model'),
                pl.when(pl.col('method')==REFERENCE).then(pl.lit(REFERENCE)).otherwise(pl.lit('Winner')).alias('method')))
        output=root/'predicciones'/f'Winner_{fold}.parquet'
        frame=pl.concat(pieces)
        if "component" in chosen.columns:
            from model_arena.approximation import reconcile_limits
            frame=reconcile_limits(frame)
        frame.write_parquet(output)
        records.append(dict(modelo='Winner',fold=fold,origen=dates[end-1],desde=dates[end],hasta=dates[end+spec.horizon-1],predicciones=str(output.relative_to(root))))
        prior.append(fold)
    training_history=combine_history(root)
    report=dict(version='0.11.0',training_history=str(training_history.relative_to(root)),loss_function=('Aproximación 0.5 MAE + 0.5 RMSE' if config['curvas'].get('approximation') else 'MAE normalizado puntual' if config['curvas'].get('interval', {}).get('method') == 'mad' else 'pinball normalizado; tres cuantiles y dos objetivos'),validation_loss_available=False,corrida=run.name,horizonte=spec.horizon,
        muestra=dict(entrenadas=len(seen),atipicas_zero_shot=len(atypical)),ajustes=records[:-1],futuro=records[-1],
        seleccion=dict(mejor_tft='Winner',referencia_recomendada_en_esta_prueba='Winner'),config=config)
    write(root/RESULT,report)
    write(root/'manifest.json',dict(kind=KIND,run_id=run.name,accounts=inventory.height,horizonte=spec.horizon))
    write(ROOT/'active_curvas.json',dict(run=str(root)))
    write(run/'estado_curvas.json',dict(estado='COMPLETO',reporte=str(root/RESULT)))
    return root/RESULT
