import numpy as np
import pandas as pd

from model_arena.approximation import references
from model_arena._mac_runtime.observatorio_athena.alerts_view import alert_figure


def test_jump_compares_with_training_label_instead_of_percentiles():
    # Flat history followed by a jump. The causal bounds meet at yesterday's 100.
    values = np.array([[100., 0.]] * 20 + [[140., 40.]])
    labels = {t: references(values, 20, 1, target=t, window=20, multiplier=2)[0]
              for t in ('saldo', 'variacion')}
    assert labels['saldo'].tolist() == [100., 140., 100.]
    assert labels['variacion'].tolist() == [0., 40., 0.]
    day = pd.Timestamp('2026-11-20')
    hist = pd.DataFrame([dict(date=day, target=t, observed=y, hist_q025=-123,
                              hist_q50=-124, hist_q975=-125) for t, (_,y,_) in labels.items()])
    daily = pd.DataFrame([dict(target=t, date=d, fold=fold, ref_lower=lo, ref_upper=hi)
                          for t,(lo,_,hi) in labels.items()
                          for fold,d in [('F1',day),('FUTURO',day+pd.Timedelta(days=1))]])
    fig = alert_figure(hist,daily,pd.DataFrame(columns=['target']),['Observado'],True,
                       detail=True,mad=True,scale='Lineal')
    series = {(tr.yaxis,tr.name): list(tr.y) for tr in fig.data if tr.name}
    assert series['y','Observado · Inferior'] == [100.]
    assert series['y','Observado · Real'] == [140.]
    assert series['y2','Observado · Superior'] == [0.]
    assert not any('Q50' in name for _, name in series)
