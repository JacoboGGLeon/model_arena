import numpy as np
import pandas as pd
import pytest

from model_arena._mac_runtime.observatorio_athena.historical_bands import observed_bands
from model_arena._mac_runtime.observatorio_athena.history_bands import intervals
from model_arena._mac_runtime.observatorio_athena.alerts_view import alert_figure, visible_frames
from model_arena.point_diagnostics import point_diagnostics


def history():
    rows = []
    balances = np.array([100., 103., 99., 110., 108., 105., 200., 160.])
    for target, values in [('saldo', balances), ('variacion', np.diff(balances, prepend=100.))]:
        rows += [dict(account_id='A', date=date, target=target, observed=value,
                      hist_q025=-999., hist_q50=-999., hist_q975=-999.)
                 for date, value in zip(pd.date_range('2026-01-01', periods=8), values)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize('method', ['mad', 'percentiles'])
def test_two_charts_share_observed_limits_even_with_context_hidden(method):
    h = history()
    reference = observed_bands(h, method=method, window=3, multiplier=3.)
    last = h.date.max()
    daily = pd.DataFrame([dict(target=t, date=last, fold='F1') for t in ['saldo','variacion']])
    events = pd.DataFrame(columns=['target','date','fold'])
    shown, d, e = visible_frames(reference, daily, events, 'F1', 0)
    fig = alert_figure(shown, d, e, ['Observado'], True, detail=True,
                       mad=method=='mad', scale='Lineal')
    actual = next(t for t in fig.data if t.name=='Observado · Inferior' and t.yaxis=='y')
    expected = reference[(reference.target=='saldo') & (reference.date==last)].hist_lower.iloc[0]
    assert actual.y[0] == expected
    descriptive = intervals(h, 3, multiplier=3.)
    prefix = 'mad' if method=='mad' else 'pct'
    assert descriptive.loc[last, prefix+'_low'] == expected
    assert expected != -999.  # stale published percentiles must not override MAD


def test_mad_historical_is_current_observed_and_variation_uses_balance_changes():
    h = history()
    result = observed_bands(h, method='mad', window=3)
    last = result[result.date==h.date.max()].set_index('target')
    changes = np.diff([108., 105., 200.])
    radius = 2 * 1.4826 * np.median(abs(changes - np.median(changes)))
    assert last.loc['saldo','hist_lower'] == pytest.approx(160-radius)
    assert last.loc['variacion','hist_lower'] == pytest.approx(-radius)
    changed = h.copy()
    changed.loc[changed.date==h.date.max(), 'observed'] += 1000
    new = observed_bands(changed, method='mad', window=3)
    np.testing.assert_allclose(new[new.target=='saldo'].hist_upper.to_numpy()[:-1],
                               result[result.target=='saldo'].hist_upper.to_numpy()[:-1], equal_nan=True)


def test_percentile_bounds_exclude_current_observation_and_can_exclude_point():
    h = history()
    last = h.date.max()
    a = observed_bands(h, method='percentiles', window=3)
    h.loc[h.date==last, 'observed'] = 100000.
    b = observed_bands(h, method='percentiles', window=3)
    np.testing.assert_allclose(a.hist_upper, b.hist_upper, equal_nan=True)
    assert (b[b.date==last].observed > b[b.date==last].hist_upper).all()


def predictions():
    rows=[]
    for fold in ['F1','F2','F3']:
        for method, forecast in [('Winner', 11.), ('Persistencia', 8.)]:
            rows.append(dict(account_id='A',currency='MXP',target='saldo',fold=fold,
                             origin=fold,date=fold,h=1,method=method,component='Q50',
                             observed=10.,forecast=forecast))
    return pd.DataFrame(rows)


def test_point_diagnostics_pairs_identical_evidence_and_ignores_future():
    frame=predictions()
    future=frame.iloc[:1].assign(fold='FUTURO', observed=np.nan)
    result=point_diagnostics(pd.concat([frame,future])).iloc[0]
    assert (result.n,result.mae,result.rmse,result.bias,result.baseline_mae,result.mae_gain)==(3,1,1,1,2,.5)
    with pytest.raises(ValueError, match='exactly'):
        point_diagnostics(frame.iloc[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        point_diagnostics(pd.concat([frame,frame.iloc[:1]]))
