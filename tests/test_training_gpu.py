"""GPU training contract and native LightGBM diagnostics."""

import numpy as np
import pytest
import torch
from model_arena.profiles.training_gpu import lightgbm_params, make_booster, native_gpu, verify_training_gpu


def test_tree_explicit_device(monkeypatch):
    monkeypatch.setenv("LIGHTGBM_GPU_PLATFORM_ID", "1")
    monkeypatch.setenv("LIGHTGBM_GPU_DEVICE_ID", "2")
    assert lightgbm_params("cuda") == {
        "device_type": "gpu", "verbosity": 1, "gpu_platform_id": 1, "gpu_device_id": 2,
    }
    assert lightgbm_params("cpu")["device_type"] == "cpu"
    monkeypatch.setenv("LIGHTGBM_GPU_DEVICE_ID", "-1")
    with pytest.raises(ValueError):
        lightgbm_params("cuda")


def test_fail_before_training_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU NVIDIA"):
        verify_training_gpu(["lightgbm"])


GPU = "Using GPU Device: NVIDIA L4, Vendor: NVIDIA Corporation"
DENSE = "2 dense feature groups (0.05 MB) transferred to GPU in 0.02 secs. 0 sparse feature groups"


@pytest.mark.parametrize("messages", [
    [], [GPU], [GPU, DENSE.replace("2 dense", "0 dense")],
    [GPU, DENSE, "GPU acceleration is disabled because no non-trivial dense features can be found"],
    ["Using GPU Device: Intel CPU, Vendor: Intel", DENSE],
])
def test_reject_cpu_or_inactive_gpu(messages):
    with pytest.raises(RuntimeError, match="histogramas"):
        native_gpu(messages)


def test_checked_booster_uses_gpu_and_restores_logger(monkeypatch):
    import lightgbm
    from lightgbm import basic

    previous = basic._LOGGER
    def factory(*, params, train_set):
        assert train_set.params["device_type"] == params["device_type"] == "gpu"
        basic._log_info(GPU)
        basic._log_info(DENSE)
        return "trained"
    monkeypatch.setattr(lightgbm, "Booster", factory)
    matrix = np.arange(8).reshape(-1, 1)
    booster, evidence = make_booster(matrix, matrix.ravel(), lightgbm_params("cuda"))
    assert booster == "trained" and evidence == {"backend": "lightgbm-opencl", "gpu": "NVIDIA L4"}
    assert basic._LOGGER is previous


def test_native_gpu_in_ada():
    if not torch.cuda.is_available():
        pytest.skip("Requiere un kernel con GPU NVIDIA")
    result = verify_training_gpu(["lightgbm"])
    assert result["lightgbm-opencl"] and result["pytorch-cuda"]
