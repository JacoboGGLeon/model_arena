"""Immutable inputs shared by MAC projects under one runs directory."""

import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .approximation import references
from .disk import check_space
from .storage import digest, read_json, signature, write_json


def protocol(project, cfg):
    curves = cfg["curvas"]
    return dict(
        version=1,
        source={k: v for k, v in cfg.items() if k not in ("model", "curvas", "policy")},
        calendar=read_json(project / "project.json")["calendar_sha"],
        runtime=read_json(project / "project.json")["code_sha"],
        window=cfg["model"]["window"],
        horizon=cfg["model"]["horizon"],
        segmenter=curves.get("policies", {}).get("segmenter"),
        interval=curves.get("interval"),
        reference_protocol="causal_components_v2" if curves.get("approximation") else None,
        approximation=curves.get("approximation", False),
    )


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not os.path.samefile(src, dst) and digest(src) != digest(dst):
            raise ValueError(f"Conflicting preparation at {dst}")
    else:
        os.link(src, dst)


def create(project, cfg, worker, spec, config_path, device, store):
    run = project / "run"
    worker.execute(run, config_path, "ingesta", device)
    axis, seen, atypical, inventory = worker.population(run, cfg, spec)
    store.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for src in (run / "source").rglob("*"):
            if src.is_file():
                link(src, stage / src.relative_to(run))
        link(run / "elegibilidad.json", stage / "elegibilidad.json")
        inventory.write_parquet(stage / "inventory.parquet")
        series = {s.id: s for s in [*seen, *atypical]}
        ordered = [series[k] for k in inventory["account_id"]]
        label_days = (
            len(axis) - cfg["curvas"]["interval"]["window"] if cfg["curvas"].get("approximation") else 0
        )
        required_bytes = 8 * len(ordered) * (2 * len(axis) + 6 * label_days)
        check_space(project, extra_bytes=required_bytes, stage="congelar valores y etiquetas de referencia")
        values = np.lib.format.open_memmap(
            stage / "values.npy", mode="w+", dtype="float64", shape=(len(ordered), 2, len(axis))
        )
        interval = cfg["curvas"]["interval"]
        labels = None
        if cfg["curvas"].get("approximation"):
            w = interval["window"]
            labels = np.lib.format.open_memmap(
                stage / "labels.npy", mode="w+", dtype="float64", shape=(len(ordered), len(axis) - w, 2, 3)
            )
        for i, s in enumerate(ordered):
            values[i] = s.values.T
            if labels is not None:
                for j, target in enumerate(("saldo", "variacion")):
                    labels[i, :, j] = references(
                        s.values, w, len(axis) - w, target=target, window=w, multiplier=interval["multiplier"], method=interval["method"]
                    )
        del values, labels
        h = spec.horizon
        write_json(
            stage / "axis.json",
            {
                "dates": axis,
                "origins": {
                    fold: axis[len(axis) - n * h - 1]
                    for fold, n in zip(("F1", "F2", "F3", "FUTURO"), (3, 2, 1, 0))
                },
            },
        )
        manifest = {
            "protocol": protocol(project, cfg),
            "files": {str(p.relative_to(stage)): digest(p) for p in stage.rglob("*") if p.is_file()},
        }
        key = signature(manifest)
        write_json(stage / "manifest.json", manifest)
        try:
            stage.rename(store / key)
        except OSError:
            if not (store / key / "manifest.json").is_file():
                raise
        return key


def prepare(project, cfg, worker, spec, config_path, device, requested):
    run = project / "run"
    pointer = run / "preparation.json"
    store = project.parent / "preparations"
    existing = read_json(pointer)["id"] if pointer.exists() else None
    if existing and requested not in ("new", existing):
        raise ValueError("Create a new project to change the preparation")
    key = existing or requested
    if key == "new":
        key = create(project, cfg, worker, spec, config_path, device, store)
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid preparation ID")
    folder = store / key
    manifest = read_json(folder / "manifest.json")
    if signature(manifest) != key or manifest["protocol"] != protocol(project, cfg):
        raise ValueError("Incompatible preparation or changed manifest")
    pending = run / "attaching.json"
    if pending.exists() and read_json(pending)["id"] != key:
        raise ValueError("Resume the same preparation")
    if not existing and not pending.exists() and requested != "new" and (run / "source").exists():
        raise ValueError("Attach a preparation to a fresh project")
    for name, expected in manifest["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Changed shared input: {name}")
    write_json(pending, {"id": key})
    for name in manifest["files"]:
        if name.startswith("source/") or name == "elegibilidad.json":
            link(folder / name, run / name)
    if not (run / "receipts/ingesta.json").exists():
        write_json(
            run / "receipts/ingesta.json",
            {
                "status": "PASS",
                "preparation_id": key,
                "outputs": {k: v for k, v in manifest["files"].items() if k.startswith("source/")},
            },
        )
    write_json(pointer, {"id": key})
    pending.unlink(missing_ok=True)
    print("Preparación compartida ·", key, flush=True)


def shared_population(run, series_type):
    folder = run.parent.parent / "preparations" / read_json(run / "preparation.json")["id"]
    axis = read_json(folder / "axis.json")["dates"]
    inventory = pl.read_parquet(folder / "inventory.parquet")
    values = np.load(folder / "values.npy", mmap_mode="r")
    labels_path = folder / "labels.npy"
    labels = np.load(labels_path, mmap_mode="r") if labels_path.exists() else None
    seen, atypical = [], []
    for i, row in enumerate(inventory.iter_rows(named=True)):
        s = series_type(row["account_id"], axis, values[i].T, row["currency"], row["budget"], row["cohort"])
        if labels is not None:
            s.mad_labels = labels[i]
        (seen if s.cohort == "seen" else atypical).append(s)
    return axis, seen, atypical, inventory
