"""Isolated compatibility worker. No network publication except in publish stage."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from .._version import __version__


def execute(project, stage, requested=None):
    project = Path(project).resolve()
    runtime = project / "runtime"
    training = runtime / "entrenamiento"
    sys.path[:0] = [
        str(training),
        str(training / "visor"),
        str(runtime),
        *[str(p) for p in (training / "libraries").glob("*/src")],
    ]
    from model_arena.loss_store import write_parquet
    import polars as pl
    import torch
    import arena_estudio as worker
    from entrenar_curvas import read, write, spec_for
    from observatorio_cuentas.calendar import read_calendar
    from model_arena.winner_selection import assignments
    from model_arena.storage import write_json

    config_path = project / "training.json"
    cfg = read(config_path)
    device = json.loads((project / "project.json").read_text())["device"]
    if stage in ("tune", "fit", "predict", "postprocess") and device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if stage in ("tune", "fit") and device == "cuda":
        from .training_gpu import verify_training_gpu
        if read(project / "project.json").get("gpu_training_protocol") != 1:
            raise ValueError("Crea una corrida nueva para entrenar con verificación de GPU.")
        print("GPU de entrenamiento verificada ·", verify_training_gpu(cfg["curvas"].get("families", {})), flush=True)
    reserved_f3 = (cfg["curvas"].get("run_spec") or {}).get("trials_per_model_input") is not None
    run = project / "run"
    run.mkdir(exist_ok=True)
    if stage == "prepare":
        if requested or (run / "preparation.json").exists():
            from model_arena.prepared import prepare
            prepare(project, cfg, worker, spec_for(cfg), config_path, device, requested or "new")
        else:
            worker.execute(run, config_path, "ingesta", device)
    elif stage == "tune":
        if (run/"attaching.json").exists():
            raise ValueError("Finish attaching the preparation before training")
        worker.run_study(run, config_path, device, stage="tune")
    elif stage == "publish":
        from observatorio_athena.aws import Publisher
        from observatorio_athena.common import Config

        Publisher(Config.read(project / "publication.json")).publish(project / "release")
    else:
        spec = spec_for(cfg)
        if stage == "select" and (run / "preparation.json").exists():
            key = read(run / "preparation.json")["id"]
            inventory = pl.read_parquet(project.parent/"preparations"/key/"inventory.parquet")
        else:
            axis, seen, atypical, inventory = worker.population(run, cfg, spec)
        root = run / "curvas"
        calendar = read_calendar(training / "data/calendar_authoritative.csv")
        if stage != "select":
            dates = axis + calendar.after(axis[-1], spec.horizon)
        candidates = [SimpleNamespace(**item) for item in read(root / "candidatos.json")]
        catalog = {item.id: item for item in candidates}
        if stage == "select":
            chosen = assignments(
                pl.read_parquet(root / ("selection_scores.parquet" if cfg["curvas"].get("hpo_fraction", 1) < 1 else "scores.parquet")), inventory, candidates, ["F1", "F2"] if reserved_f3 else ["F1", "F2", "F3"],
                policy=cfg["curvas"].get("policies")
            )
            write_parquet(chosen, root / "winners_FUTURO.parquet")
        elif stage in ("fit", "predict", "postprocess"):
            chosen = pl.read_parquet(root / "winners_FUTURO.parquet")

            def future():
                from model_arena.storage import digest
                import hashlib
                receipt = root / "future_inputs.json"
                paths = [root / "winners_FUTURO.parquet", config_path, project / "project.json"]
                paths += [root / "modelos" / f"{k}_FUTURO.pt" for k in sorted(set(chosen["candidate"]))]
                identity = {p.name: digest(p) for p in paths}
                identity["source"] = digest(run / "source/engine1.parquet")
                identity["axis"] = hashlib.sha256(json.dumps(dates,default=str).encode()).hexdigest()
                output = root / "predicciones/Winner_FUTURO.parquet"
                if receipt.exists() and output.exists():
                    saved = read(receipt)
                    if saved["inputs"] == identity and digest(output) == saved["output"]:
                        print("FUTURO reutilizado · entradas y pronóstico verificados", flush=True)
                        return saved["record"]
                record = infer("FUTURO", len(axis))
                write_json(receipt, {"inputs":identity, "output":digest(output), "record":record})
                return record

            def infer(fold, end):
                pieces = []
                for candidate_id in sorted(set(chosen["candidate"])):
                    candidate = catalog[candidate_id]
                    checkpoint = root / "modelos" / f"{candidate_id}_{fold}.pt"
                    if not checkpoint.exists():
                        raise ValueError(f"Missing fitted checkpoint {checkpoint}; inference never trains")
                    model = worker.fit_saved(
                        root,
                        seen,
                        dates,
                        end,
                        spec,
                        candidate,
                        fold,
                        torch.device(device),
                        calendar,
                        cfg["curvas"],
                    )
                    ids = set(chosen.filter(pl.col("candidate") == candidate_id)["account_id"])
                    group = [series for series in [*seen, *atypical] if series.id in ids]
                    frame = worker.emit(
                        model, group, dates, end, spec, candidate, fold, torch.device(device), calendar
                    )
                    if getattr(candidate,"target",None):
                        frame=frame.filter(pl.col("target")==candidate.target)
                    if 'component' in chosen.columns:
                        routes = chosen.filter(pl.col('candidate') == candidate_id)
                        frame = frame.join(routes.select('account_id','target','component'),
                                           on=['account_id','target','component'],how='semi')
                    pieces.append(
                        frame.with_columns(
                            pl.col("method").alias("candidate_model"),
                            pl.when(pl.col("method") == "Persistencia")
                            .then(pl.lit("Persistencia"))
                            .otherwise(pl.lit("Winner"))
                            .alias("method"),
                        )
                    )
                output = root / "predicciones" / f"Winner_{fold}.parquet"
                frame = pl.concat(pieces)
                if "component" in chosen.columns:
                    from ..approximation import reconcile_limits
                    frame = reconcile_limits(frame)
                write_parquet(frame, output)
                write_parquet(chosen, root / f"winners_{fold}.parquet")
                return dict(
                    modelo="Winner",
                    fold=fold,
                    origen=dates[end - 1],
                    desde=dates[end],
                    hasta=dates[end + spec.horizon - 1],
                    predicciones=str(output.relative_to(root)),
                )

            if stage == "fit":
                if reserved_f3:
                    for key in sorted(set(chosen["candidate"])):
                        worker.fit_saved(root, seen, dates, len(axis) - spec.horizon, spec,
                                         catalog[key], "F3", torch.device(device), calendar, cfg["curvas"])
                    infer("F3", len(axis) - spec.horizon)
                for key in sorted(set(chosen["candidate"])):
                    worker.fit_saved(
                        root,
                        seen,
                        dates,
                        len(axis),
                        spec,
                        catalog[key],
                        "FUTURO",
                        torch.device(device),
                        calendar,
                        cfg["curvas"],
                    )
            elif stage == "predict":
                future()
            else:
                records = [infer(f"F{i + 1}", len(axis) - (3 - i) * spec.horizon) for i in range(3)]
                future_record = future()
                history = worker.combine_history(root)
                write(
                    root / "resultados_x0.json",
                    dict(
                        version="0.11.0",
                        producer=f"model-arena-sdk {__version__}",
                        corrida=run.name,
                        run_label=project.name if cfg["curvas"].get("run_spec") else run.name,
                        horizonte=spec.horizon,
                        ajustes=records,
                        futuro=future_record,
                        muestra=dict(entrenadas=len(seen), atipicas_zero_shot=len(atypical)),
                        config=cfg,
                        training_history=str(history.relative_to(root)),
                        protocol="F1-F2 selection; F3 holdout" if reserved_f3 else "F1-F3 selection evidence; fixed winner configuration per entity and target; no independent test",
                    ),
                )
                from observatorio_athena.common import Config
                from observatorio_athena.prepare import prepare

                out = project / "release"
                if (out / "publication.json").exists():
                    print("Existing prepared release retained; publication is explicit", flush=True)
                else:
                    prepare(
                        run,
                        out,
                        Config.read(project / "publication.json"),
                        delivery_dirs=[root / "modelos", project / "calendar"],
                        training_path=history,
                    )
        else:
            raise ValueError("Unknown MAC stage: " + stage)
    write_json(project / "status.json", {"status": stage.upper() + "_COMPLETE"})


if __name__ == "__main__":
    import time
    from model_arena.storage import write_json
    started = time.monotonic()
    project = Path(sys.argv[1])
    queries = project / "run/source/queries"
    def scan_stats():
        return {p.name: json.loads(p.read_text()) for p in queries.glob("*_result.json")}
    before = scan_stats() if sys.argv[2] == "prepare" else {}
    execute(*sys.argv[1:])
    seconds = time.monotonic() - started
    from model_arena import timing
    reused = (project/"run/receipts/ingesta.json").exists() and len(sys.argv)>3 and sys.argv[3]!="new"
    results = [v for k,v in scan_stats().items() if v != before.get(k)] if sys.argv[2]=="prepare" and not reused else []
    write_json(project / "run/timings" / (sys.argv[2]+".json"),
               {"seconds": seconds, "host_seconds_inclusive":dict(timing.seconds), "calls":dict(timing.calls),
                "athena_bytes_scanned":sum(r.get("statistics",{}).get("DataScannedInBytes",0) for r in results),
                "local_logical_bytes":sum(p.stat().st_size for p in project.rglob("*") if p.is_file())})
    print(f"{sys.argv[2]} · {seconds:.1f} s", flush=True)
