"""Causal rolling empirical error percentiles around each current forecast point."""
import numpy as np
import pandas as pd
from ._mac_runtime.observatorio_athena.historical_bands import observed_bands


def forecast_bands(history,daily,window=20):
    result=[]
    histories={aid:g for aid,g in history.groupby('account_id',sort=False)}
    for aid,rows in daily.groupby('account_id',sort=False):
        h=histories[aid]
        for (source,target),g in rows.groupby(['model','target'],sort=False):
            g=g.sort_values('date').copy()
            observed=h[h.target.eq(target)].sort_values('date')
            s=pd.Series(observed.observed.to_numpy(),index=pd.to_datetime(observed.date))
            innovation=s-s.shift(1).rolling(window,min_periods=5).median()
            dates=pd.to_datetime(g.date)
            for origin,block in g.groupby('origin',sort=False):
                cutoff=pd.Timestamp(origin)
                prior=g[dates.le(cutoff)&g.observed.notna()]
                errors=(prior.observed-prior.q50).dropna().tail(window)
                provenance='errores previos de pronóstico; percentiles móviles'
                if len(errors)<5:
                    errors=innovation.loc[innovation.index<=cutoff].dropna().tail(window)
                    provenance='proxy histórico: errores de mediana móvil; no calibrado al Winner'
                low,high=errors.quantile([.025,.975]).to_numpy() if len(errors)>=5 else (np.nan,np.nan)
                g.loc[block.index,'q025']=block.q50+low
                g.loc[block.index,'q975']=block.q50+high
                g.loc[block.index,'percentile_width_source']=provenance
            result.append(g)
    return pd.concat(result,ignore_index=True)


def history_bands(history,window=20):
    return observed_bands(history,method='percentiles',window=window)
