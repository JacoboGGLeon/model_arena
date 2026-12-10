"""Reusable zero-copy window index, bound to the frozen panel and calendar."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .mac_experiment_data import load_contract


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def prepare(frame, calendar, contract, destination):
    from .mac_experiment import Panel, WINDOW, HORIZON

    identity = load_contract(contract,frame,calendar)
    panel = Panel(frame,calendar,torch.device("cpu"))
    root = Path(destination)
    root.mkdir(parents=True,exist_ok=False)
    dates = panel.dates.tolist()
    arrays = dict(values=panel.values, calendar=panel.calendar.numpy().astype("uint8"))
    origins = np.arange(WINDOW,panel.size+1)
    arrays["past"] = (origins[:,None]-WINDOW+np.arange(WINDOW)).astype("uint16")
    arrays["future"] = (origins[:,None]+np.arange(HORIZON)).astype("uint16")
    categories = {}
    for name in ("taxes","signs"):
        raw = getattr(panel,name)
        codes, vocab = pd.factorize(raw.ravel())
        arrays[name] = (codes.reshape(raw.shape)+1).astype("uint8")
        categories[name] = [None,*vocab.tolist()]
    for name,array in arrays.items():
        np.save(root/f"{name}.npy",array,allow_pickle=False)
    meta = dict(format=1,input_sha256=identity["input_sha256"],calendar_sha256=identity["calendar_sha256"],
                window=WINDOW,horizon=HORIZON,ids=panel.ids.tolist(),dates=dates,size=panel.size,
                categories=categories,currencies=panel.currencies.tolist(),gl_ids=panel.gl_ids.tolist(),
                flags=panel.flags,files={name:digest(root/f"{name}.npy") for name in arrays})
    (root/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    return root


def load(destination, contract, calendar, device, limit=None):
    from .mac_experiment import Panel, WINDOW, HORIZON

    root = Path(destination)
    meta = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    expected = json.loads(Path(contract).read_text(encoding="utf-8"))
    if ((meta["format"],meta["window"],meta["horizon"]) != (1,WINDOW,HORIZON)
        or any(meta[k]!=expected[k] for k in ("input_sha256","calendar_sha256"))
        or digest(Path(calendar)) != expected["calendar_sha256"]):
        raise ValueError("Cache incompatible with frozen input, calendar or window contract")
    arrays = {}
    for name,checksum in meta["files"].items():
        path = root/f"{name}.npy"
        if digest(path) != checksum:
            raise ValueError(f"Corrupt window cache file {name}")
        arrays[name] = np.load(path,mmap_mode="r",allow_pickle=False)
    panel = Panel.__new__(Panel)
    panel.device = torch.device(device)
    panel.ids = pd.Index(meta["ids"][:limit])
    panel.dates = pd.Index(meta["dates"])
    panel.size = meta["size"]
    panel.flags = meta["flags"]
    panel.values = arrays["values"][:,:limit]
    panel.calendar = torch.tensor(arrays["calendar"],dtype=torch.float32,device=device)
    panel.past_indices, panel.future_indices = arrays["past"], arrays["future"]
    for name,vocab in meta["categories"].items():
        setattr(panel,name,np.array(vocab,dtype=object)[arrays[name][:limit]])
    panel.currencies = np.array(meta["currencies"][:limit])
    panel.gl_ids = np.array(meta["gl_ids"][:limit])
    return panel
