"""Verify the native GPU selected by each MAC training backend."""

import logging
import os
import re

import numpy as np
import torch


def lightgbm_params(device):
    if torch.device(device).type == "cpu":
        return {"device_type": "cpu", "force_col_wise": True, "verbosity": -1}
    if torch.device(device).type != "cuda":
        raise ValueError(f"Dispositivo de entrenamiento desconocido: {device}")
    params = {"device_type": "gpu", "verbosity": 1}
    for key in ("gpu_platform_id", "gpu_device_id"):
        value = os.environ.get("LIGHTGBM_" + key.upper())
        if value is not None:
            if not value.isdecimal():
                raise ValueError(f"LIGHTGBM_{key.upper()} debe ser un índice entero positivo o cero")
            params[key] = int(value)
    return params


def native_gpu(messages):
    log = "\n".join(messages)
    selected = re.search(r"Using GPU Device: ([^\n]+), Vendor: ([^\n]+)", log)
    dense = re.search(r"\b([1-9]\d*) dense feature groups .*transferred to GPU", log)
    if not selected or "nvidia" not in selected[2].lower() or not dense or "GPU acceleration is disabled" in log:
        detail = selected[0] if selected else "dispositivo no identificado"
        raise RuntimeError(f"LightGBM no confirmó histogramas en GPU NVIDIA ({detail}). "
                           "Revisa OpenCL de NVIDIA y que haya variables densas con variación.")
    return selected[1].strip()


class _Capture:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)

    def warning(self, message):
        self.info(message)
        logging.getLogger(__name__).warning(message)


def make_booster(matrix, labels, params):
    import lightgbm as lgb
    from lightgbm import basic

    dataset = lgb.Dataset(matrix, label=labels, params=params)
    if params["device_type"] == "cpu":
        return lgb.Booster(params=params, train_set=dataset), {"backend": "cpu"}

    # MAC executes each study serially in an isolated worker. Restore its logger
    # even when the driver cannot initialize the dataset.
    previous = basic._LOGGER, basic._INFO_METHOD_NAME, basic._WARNING_METHOD_NAME
    capture = _Capture()
    lgb.register_logger(capture)
    try:
        model = lgb.Booster(params=params, train_set=dataset)
        gpu = native_gpu(capture.messages)
    except lgb.basic.LightGBMError as exc:
        raise RuntimeError(f"LightGBM/OpenCL no pudo inicializar la GPU NVIDIA: {exc}") from exc
    finally:
        lgb.register_logger(*previous)
    return model, {"backend": "lightgbm-opencl", "gpu": gpu}


def verify_training_gpu(families):
    if not torch.cuda.is_available():
        raise RuntimeError("El entrenamiento requiere una GPU NVIDIA visible para PyTorch en ADA.")
    with torch.enable_grad():
        x = torch.tensor([2.0], device="cuda", requires_grad=True)
        x.square().sum().backward()
        if not x.grad.is_cuda or x.grad.item() != 4:
            raise RuntimeError("Falló la prueba de gradiente en CUDA.")
    report = {"pytorch-cuda": torch.cuda.get_device_name()}
    if "lightgbm" in families:
        rng = np.random.default_rng(12)
        features = rng.normal(size=(1024, 8)).astype(np.float32)
        params = dict(lightgbm_params("cuda"), objective="regression_l1",
                      num_threads=1, num_leaves=4, min_data_in_leaf=4)
        booster, info = make_booster(features, features[:, 0].copy(), params)
        booster.update()
        if booster.num_trees() != 1 or booster.get_leaf_output(0, 0) == booster.get_leaf_output(0, 1):
            raise RuntimeError("La prueba LightGBM en GPU no aprendió una división.")
        report[info["backend"]] = info["gpu"]
    return report
