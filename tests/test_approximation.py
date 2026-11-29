import numpy as np
import polars as pl
import pytest
import torch

from model_arena.approximation import references, trajectory_loss, reconcile_limits
from model_arena.day_cache import prepare_days


def test_score_sees_spike_and_has_finite_gradient_at_zero():
    errors = torch.tensor([[5.,5.,5.,5.],[0.,0.,0.,20.],[0.,0.,0.,0.]],requires_grad=True)
    loss = trajectory_loss(errors)
    torch.testing.assert_close(loss.flatten(),torch.tensor([5.,7.5,0.]))
    loss.sum().backward()
    assert torch.isfinite(errors.grad).all()


def test_historical_limits_ignore_current_balance_and_roll_forward():
    v = np.array([[10,0],[13,3],[14,1],[20,6],[18,-2]],dtype=float)
    args = dict(origin=3,horizon=2,window=3,multiplier=2)
    saldo = references(v,target='saldo',**args)
    var = references(v,target='variacion',**args)
    np.testing.assert_allclose(saldo[:,1],[20,18])
    np.testing.assert_allclose((saldo[:,0]+saldo[:,2])/2,[14,20])
    np.testing.assert_allclose(var[:,0],-var[:,2])
    np.testing.assert_allclose(var[:,1],[6,-2])
    v[3,0] = 1000
    np.testing.assert_equal(references(v,target='saldo',**args)[0,[0,2]],saldo[0,[0,2]])


def test_operational_projection_keeps_point_and_raw():
    frame=pl.DataFrame(dict(account_id=['a']*3,date=['d']*3,target=['saldo']*3,
                            method=['Winner']*3,fold=['F1']*3,component=['Q2.5','Q50','Q97.5'],
                            forecast=[4.,9.,2.]))
    result=reconcile_limits(frame)
    assert result['forecast'].to_list()==[3.,9.,3.]
    assert result['raw_forecast'].to_list()==[4.,9.,2.]


def test_incremental_equals_full_and_aborts_changed_snapshot(tmp_path):
    def execute(data, verify=True):
        signatures=[dict(day=k,rows_count=1,signature=str(v)) for k,v in sorted(data.items())]
        calls=[]
        def fetch(days):
            calls.extend(days)
            return pl.DataFrame(dict(date=days,balance=[data[d] for d in days],load_date=['load']*len(days)))
        result=prepare_days(tmp_path,signatures,fetch,lambda: signatures if verify else [])
        assert dict(result.rows())==data
        return calls
    a,b='2026-01-01','2026-01-02'
    assert execute({a:1})==[a]
    assert execute({a:1})==[]
    assert execute({a:1,b:2})==[b]
    with pytest.raises(ValueError,match="Source changed"):
        execute({a:3,b:2},False)
    assert execute({a:3,b:2})==[a]
