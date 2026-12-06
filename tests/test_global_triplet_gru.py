import numpy as np
import pandas as pd
import pytest
import torch

from model_arena import GlobalTripletGRU
from model_arena.triplet_global import historical_triplets


@pytest.mark.parametrize("objective", ["historical_mad", "historical_percentiles"])
def test_global_triplet_lifecycle(tmp_path, objective):
    torch.set_num_threads(1)
    dates = pd.date_range("2024-01-01", periods=80)
    train = pd.DataFrame({
        "unique_id": np.repeat(["a", "b"], 60),
        "ds": list(dates[:60]) * 2,
        "saldo": np.arange(120.) + np.sin(np.arange(120.)),
    })
    calendar = pd.DataFrame({"ds": dates, "dow": dates.dayofweek})
    arena = GlobalTripletGRU(dict(objective=objective, width=8, head_width=4, epochs=1,
                                  batch_size=2, calendar_features=["dow"])).fit(train, calendar=calendar)
    result = arena.predict(train, future_dates=dates[60:], calendar=calendar)
    assert result.shape[0] == 120 and np.isfinite(result["value"]).all()
    arena.save(tmp_path)
    restored = GlobalTripletGRU.load(tmp_path)
    single = restored.predict(train[train.unique_id == "b"], future_dates=dates[60:], calendar=calendar)
    np.testing.assert_allclose(single.value, result.loc[result.unique_id == "b", "value"], rtol=1e-5)
    assert tuple(single.component.unique()) == arena.components


def test_labels_exclude_current_close_from_prior_window():
    values = np.arange(21., dtype=float)[None]
    values[0, -1] = 1000
    pct = historical_triplets(values, "historical_percentiles")
    mad = historical_triplets(values, "historical_mad")
    np.testing.assert_allclose(pct[0, 0], [.475, 9.5, 18.525])
    np.testing.assert_array_equal(mad[0, 0], [1000, 1000, 1000])
