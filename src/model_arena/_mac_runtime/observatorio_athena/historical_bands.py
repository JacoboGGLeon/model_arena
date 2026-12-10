"""Descriptive observed bands; never learned or predictive intervals.

MAD uses the current observed balance as center (zero for variation) and
strictly prior balance changes for its radius. Percentiles use strictly prior
observations of the selected target. Keep this separate from Winner envelopes.
"""
import numpy as np
import pandas as pd

from .observed_quantiles import trailing_quantiles

MAD_SCALE = 1.4826


def observed_bands(history, *, method, window=20, multiplier=2.0):
    if method not in ('mad', 'percentiles'):
        raise ValueError('Unknown historical band method')
    if type(window) is not int or window < 3:
        raise ValueError('Historical window must be an integer >= 3')
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('MAD multiplier must be finite and positive')
    frame = history.copy()
    frame['date'] = pd.to_datetime(frame['date'], errors='raise').dt.normalize()
    # A chart represents exactly one account. Never mix histories silently.
    if 'account_id' in frame and frame.account_id.nunique() > 1:
        raise ValueError('Select one account before calculating historical bands')
    if frame.duplicated(['target', 'date']).any():
        raise ValueError('Duplicate observed date/target')
    frame = frame.sort_values(['target', 'date']).reset_index(drop=True)
    frame['hist_lower'] = np.nan
    frame['hist_upper'] = np.nan
    balances = frame.loc[frame.target.eq('saldo'), ['date', 'observed']].set_index('date')['observed']
    for target, group in frame.groupby('target', sort=False):
        values = pd.to_numeric(group.observed, errors='coerce').to_numpy(dtype=float)
        if method == 'percentiles':
            quantiles = trailing_quantiles(values, window)
            low, high = quantiles[:, 0], quantiles[:, 2]
        else:
            prior = pd.to_numeric(balances.reindex(group.date), errors='coerce').to_numpy(dtype=float)
            radius = np.full(len(group), np.nan)
            for i in range(window, len(group)):
                changes = np.diff(prior[i-window:i])
                if np.isfinite(changes).all():
                    radius[i] = multiplier * MAD_SCALE * np.median(np.abs(changes - np.median(changes)))
            if target not in ('saldo', 'variacion'):
                raise ValueError('MAD historical bands support saldo/variacion only')
            center = values if target == 'saldo' else np.zeros(len(group))
            low, high = center - radius, center + radius
        frame.loc[group.index, 'hist_lower'] = low
        frame.loc[group.index, 'hist_upper'] = high
    return frame
