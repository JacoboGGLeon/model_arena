"""Historical MAD targets and equally weighted per-trajectory approximation loss."""
import numpy as np


def references(values, origin, horizon, *, target, window, multiplier, method="mad"):
    """Use only balances strictly before each label date to compute its limits."""
    if origin < window or origin + horizon > len(values):
        raise ValueError("Incomplete history or labels for MAD reference")
    index = ("saldo", "variacion").index(target)
    if method == "percentiles":
        prior = np.lib.stride_tricks.sliding_window_view(values[origin-window:origin+horizon-1, index], window)
        low, high = np.quantile(prior, [.025, .975], axis=1)
        return np.column_stack((low, values[origin:origin+horizon, index], high))
    if method != "mad":
        raise ValueError("Unknown approximation reference: " + str(method))
    history = np.lib.stride_tricks.sliding_window_view(
        values[origin-window:origin+horizon-1, 0], window)
    changes = np.diff(history, axis=1)
    median = np.median(changes, axis=1, keepdims=True)
    radius = 1.4826 * multiplier * np.median(np.abs(changes - median), axis=1)
    center = history[:, -1] if target == "saldo" else np.zeros(horizon)
    point = values[origin:origin+horizon, ("saldo", "variacion").index(target)]
    return np.stack((center-radius, point, center+radius), axis=-1)


def series_references(series, origin, horizon, *, target, window, multiplier, method="mad"):
    cache = getattr(series, "mad_labels", None)
    if cache is None:
        return references(series.values, origin, horizon, target=target, window=window, multiplier=multiplier, method=method)
    if origin < window or origin + horizon > len(series.values):
        raise ValueError("Outside fold or MAD window")
    return cache[origin-window:origin-window+horizon, ("saldo", "variacion").index(target)]


def trajectory_loss(error):
    """Reduce horizon before averaging series or components; finite gradient at zero."""
    import torch
    mae = error.abs().mean(dim=1, keepdim=True)
    rmse = torch.linalg.vector_norm(error, dim=1, keepdim=True) / error.shape[1]**0.5
    return 0.5 * (mae + rmse)


def reconcile_limits(frame):
    """Project crossing limits to their midpoint; retain the original outputs for audit."""
    import polars as pl
    keys = ["account_id", "date", "target", "method", "fold"]
    low = pl.col("forecast").filter(pl.col("component") == "Q2.5").first().over(keys)
    high = pl.col("forecast").filter(pl.col("component") == "Q97.5").first().over(keys)
    return (frame.with_columns(low.alias("_low"), high.alias("_high"))
            .with_columns((pl.col("_low") > pl.col("_high")).alias("limits_crossed"))
            .with_columns(pl.col("forecast").alias("raw_forecast"),
                          pl.when(pl.col("limits_crossed") & (pl.col("component") != "Q50"))
                          .then((pl.col("_low")+pl.col("_high"))/2).otherwise(pl.col("forecast"))
                          .alias("forecast")).drop("_low","_high"))
