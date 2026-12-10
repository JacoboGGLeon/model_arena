"""Paired point-forecast diagnostics for the MAC 0.1.10 long prediction layout."""
import numpy as np
import pandas as pd


def point_diagnostics(predictions, *, winner='Winner', baseline='Persistencia'):
    """Return per-account/horizon evidence on F1-F3, never an independent test.

    Accept a pandas frame. Select operational Winner_F1/F2/F3 predictions only,
    not the overlapping files for every HPO candidate. No future labels are used.
    """
    keys = ['account_id', 'currency', 'target', 'fold', 'origin', 'date', 'h']
    required = set(keys + ['method', 'component', 'observed', 'forecast'])
    if not required <= set(predictions.columns):
        raise ValueError('Missing prediction columns: ' + str(sorted(required-set(predictions.columns))))
    frame = predictions.loc[predictions.component.eq('Q50') & predictions.fold.isin(['F1','F2','F3'])].copy()
    frame = frame[frame.method.isin([winner, baseline])]
    if frame.empty or frame.duplicated(keys + ['method']).any():
        raise ValueError('Empty or duplicate operational point predictions')
    for name in ['observed', 'forecast']:
        if not np.isfinite(pd.to_numeric(frame[name], errors='coerce')).all():
            raise ValueError('Non-finite historical point evidence')
    left = frame[frame.method.eq(winner)]
    right = frame[frame.method.eq(baseline)]
    paired = left.merge(right[keys + ['observed', 'forecast']], on=keys, how='outer',
                        suffixes=('', '_baseline'), validate='one_to_one', indicator=True)
    if not paired['_merge'].eq('both').all() or not paired.observed.eq(paired.observed_baseline).all():
        raise ValueError('Winner and baseline must share exactly the same observations')
    if paired.empty:
        raise ValueError('Missing Winner or baseline')
    paired['error'] = paired.forecast - paired.observed
    paired['baseline_error'] = paired.forecast_baseline - paired.observed
    paired['ae'] = paired.error.abs()
    paired['se'] = paired.error**2
    paired['baseline_ae'] = paired.baseline_error.abs()
    paired['baseline_se'] = paired.baseline_error**2
    group = ['account_id', 'currency', 'target', 'h']
    result = paired.groupby(group, as_index=False).agg(
        n=('error','size'), bias=('error','mean'), mae=('ae','mean'), mse=('se','mean'),
        baseline_mae=('baseline_ae','mean'), baseline_mse=('baseline_se','mean'))
    result['rmse'] = np.sqrt(result.pop('mse'))
    result['baseline_rmse'] = np.sqrt(result.pop('baseline_mse'))
    result['mae_gain'] = 1 - result.mae / result.baseline_mae.replace(0, np.nan)
    result['evidence'] = 'F1-F3 selection; not independent test'
    return result
