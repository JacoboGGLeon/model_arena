import numpy as np
import pytest
from model_arena.approximation import references
from model_arena.mad import point_forecast
from types import SimpleNamespace

@pytest.mark.parametrize('method',['mad','percentiles'])
@pytest.mark.parametrize('target,idx',[('saldo',0),('variacion',1)])
def test_jump_and_no_future_leakage(method,target,idx):
    values=np.array([[10.,-1.],[12.,2.],[11.,-1.],[100.,89.],[9.,-91.]])
    opts=dict(target=target,window=3,multiplier=2,method=method)
    label=references(values,3,2,**opts)
    np.testing.assert_array_equal(label[:,1],values[3:,idx])
    changed=values.copy()
    changed[3:]+=10000
    np.testing.assert_array_equal(references(changed,3,2,**opts)[0,[0,2]],label[0,[0,2]])
    if method=='percentiles':
        np.testing.assert_array_equal(label[0,[0,2]],np.quantile(values[:3,idx],[.025,.975]))
    assert point_forecast(SimpleNamespace(approximation=True,interval={'method':method}))
