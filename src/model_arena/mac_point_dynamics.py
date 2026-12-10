"""Diagnose whether a forecast moves within its 20-close horizon."""
import numpy as np
import pandas as pd


def horizon_dynamics(forecasts):
    """One row per model, account, fold and target on dates with actual closes."""
    observed = forecasts[forecasts.observed.notna()].copy()
    observed["ae"] = (observed.forecast-observed.observed).abs()
    keys = ["model","fold","target","currency","account_id"]
    out = observed.groupby(keys,as_index=False).agg(
        forecast_sd=("forecast","std"), observed_sd=("observed","std"),
        mae=("ae","mean"), n=("ae","size"))
    out["movement_ratio"] = out.forecast_sd / out.observed_sd.where(out.observed_sd>0)
    out["flat_below_5pct"] = np.where(out.movement_ratio.notna(),out.movement_ratio<.05,np.nan)
    return out
