import numpy as np
import pandas as pd

from model_arena.backtest_x3 import training_windows
from model_arena._mac_runtime.observatorio_athena.experimental_ewma import apply_ewma
from model_arena._mac_runtime.observatorio_athena.alerts_view import alert_figure, visible_frames


def test_cutoff_isolates_training_labels_and_affine_floor():
    values = np.stack([np.arange(140,dtype=float),np.sin(np.arange(140)/4)])
    values[1,25] = np.nan
    refs, floor = training_windows(values,100)
    changed = values.copy()
    changed[:,100:] = 1e30
    changed_refs, changed_floor = training_windows(changed,100)
    np.testing.assert_array_equal(refs,changed_refs)
    assert floor == changed_floor
    assert np.all(refs[:,1]+20 <= 100)
    assert not any(i==1 and o-20 <= 25 < o+20 for i,o in refs)
    _, constant_floor = training_windows(np.ones((1,100)),100)
    assert constant_floor > 0


def test_ewma_is_causal_and_keeps_current_point_as_center():
    dates = pd.bdate_range('2025-01-01',periods=100)
    h = pd.DataFrame(dict(date=dates,observed=np.sin(np.arange(100)/3)*20+100,
                          target='saldo',account_id='a'))
    blocks = []
    for fold,end in [('F1',60),('F2',80)]:
        blocks.append(pd.DataFrame(dict(account_id='a',target='saldo',fold=fold,
            date=dates[end:end+20],origin=dates[end-1],observed=h.observed.iloc[end:end+20].to_numpy(),
            model_q50=np.linspace(105,120,20))))
    daily = pd.concat(blocks,ignore_index=True)
    _, original, _ = apply_ewma(h,daily)
    changed = daily.copy()
    changed.loc[changed.fold.eq('F2'),'observed'] = -1e20
    _, after, _ = apply_ewma(h,changed)
    np.testing.assert_allclose(original[['model_q025','model_q975']],after[['model_q025','model_q975']])
    np.testing.assert_allclose((original.model_q025+original.model_q975)/2,daily.model_q50)
    assert original.loc[original.fold.eq('F1'),'ewma_width_source'].str.startswith('proxy').all()
    assert original.loc[original.fold.eq('F2'),'ewma_width_source'].str.startswith('errores previos').all()


def test_four_native_views_keep_three_panels_folds_and_timeline():
    dates = pd.bdate_range('2025-01-01',periods=100)
    history = pd.DataFrame([dict(date=day,target=t,observed=float(i+1),hist_lower=float(i),hist_upper=float(i+2))
                            for t in ['saldo','variacion'] for i,day in enumerate(dates[:80])])
    daily = pd.DataFrame([dict(date=day,target=t,fold=['F1','F2','F3','FUTURO'][(i-20)//20],
                    model_q025=i-2.,model_q50=i+0.,model_q975=i+2.,
                    baseline_q025=i-3.,baseline_q50=i+1.,baseline_q975=i+5.)
                    for t in ['saldo','variacion'] for i,day in enumerate(dates) if i>=20])
    events = pd.DataFrame([dict(date=dates[30],target=t,fold='F1',observed=30.,
                               has_alert=True,overdraft=False,severity='BAJO',reasons='INFERIOR')
                           for t in ['saldo','variacion']])
    h,d,e = visible_frames(history,daily,events,'Todos',20)
    for families in [['Observado','Modelo'],['Baseline'],['Observado'],['Modelo']]:
        fig = alert_figure(h,d,e,families,families,detail=True,mad=True)
        names = {a.text for a in fig.layout.annotations}
        assert {'Saldo','Variación','Timeline','F1','F2','F3','FUTURO'} <= names
        assert fig.layout.height == 720
        assert fig.layout.xaxis3.type == 'date'
        assert sum(t.name=='Timeline · saldo' for t in fig.data) == 1
        assert sum(t.name=='Timeline · variacion' for t in fig.data) == 1
        for family in families:
            for bound in ['Inferior','Superior']:
                traces = [t for t in fig.data if t.name == family+' · '+bound]
                assert traces and all(t.line.dash=='dot' for t in traces)
