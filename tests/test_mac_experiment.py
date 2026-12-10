import io

import numpy as np
import pandas as pd
import torch

from model_arena.mac_experiment_data import COLUMNS, canonical, fingerprint, import_sqlite, read_sqlite
from model_arena.mac_experiment_model import DirectGRU, encode, triplete


def test_parquet_sqlite_and_athena_csv_canonical_parity(tmp_path):
    raw = pd.DataFrame([
        ("0001MXP","2026-01-05","MXP",1,"cuentas_entrenamiento","positiva",123.456789123456,-.00003),
        ("0001MXP","2026-01-02","MXP",1,"cuentas_entrenamiento","positiva",120.3456789123,0),
    ],columns=COLUMNS)
    original = canonical(raw)
    parquet = tmp_path/"input.parquet"
    raw.to_parquet(parquet,index=False)
    sqlite = tmp_path/"input.sqlite"
    import_sqlite(parquet,sqlite)
    athena_result = io.StringIO(raw.to_csv(index=False))
    athena = canonical(pd.read_csv(athena_result,dtype={c:str for c in COLUMNS[:-2]},float_precision="round_trip"))
    assert fingerprint(read_sqlite(sqlite)) == fingerprint(athena) == fingerprint(original)


def test_affine_round_trip_and_triplete_gradients():
    history = torch.tensor([[100.,102.,100.,104.],[20,20,20,20]],dtype=torch.float64)
    scale = torch.ones(2,dtype=torch.float64)
    threshold = scale * .1
    for signal in ("saldo","variacion"):
        z, center, local = encode(history,scale,signal,"triplete")
        torch.testing.assert_close(center[:,None]+local[:,None]*z,history)
        assert bool((local>0).all())
        truth = history.flip((1,))
        perfect = truth.detach().requires_grad_()
        zero = triplete(perfect,truth,history[:,-1],center,local,scale,threshold,signal)
        assert zero.max() == 0
        zero.sum().backward()
        assert torch.isfinite(perfect.grad).all()
        wrong = truth + 2
        assert (triplete(wrong,truth,history[:,-1],center,local,scale,threshold,signal) > 0).all()


def test_future_calendar_does_not_feed_previous_forecasts():
    torch.manual_seed(42)
    model = DirectGRU(3,8,1,20,0).eval()
    history = torch.randn(2,20,1)
    past = torch.zeros(2,20,3)
    future = torch.zeros_like(past)
    original = model(history,past,future)
    future[:,4,0] = 1
    changed = model(history,past,future)
    assert not torch.equal(original[:,4],changed[:,4])
    torch.testing.assert_close(original[:,:4],changed[:,:4])
    torch.testing.assert_close(original[:,5:],changed[:,5:])

def test_affine_centers_at_mean_instead_of_last_value():
    history = torch.tensor([[100., 102., 103., 107.]], dtype=torch.float64)
    normalized, center, scale = encode(history, torch.tensor([10.]), "saldo", "affine")
    torch.testing.assert_close(center, history.mean(dim=1))
    torch.testing.assert_close(center[:, None] + scale[:, None] * normalized, history)
    torch.testing.assert_close(normalized.mean(1), torch.zeros_like(center), atol=1e-12, rtol=0)

def test_original_0110_x3_cache_matches_library_batch_at_multiple_origins():
    from types import SimpleNamespace
    from model_arena.mac_native_gru import NativeFit, runtime
    from model_arena.mac_experiment import Fold, Settings

    rng = np.random.default_rng(7)
    days = pd.date_range("2026-01-01", periods=100, freq="B").strftime("%Y-%m-%d").tolist()
    panel = SimpleNamespace(ids=pd.Index(["A","B"]),dates=pd.Index(days),size=80,
        values=rng.normal(size=(2,2,80))*1e4,calendar=torch.tensor(rng.integers(0,2,size=(100,3))).float(),
        flags=["a","b","c"],currencies=["MXP","MXP"],device=torch.device("cpu"),
        cohort=lambda _: (np.array([0,1]),np.array([0,1])))
    for signal in ("saldo","variacion"):
        fold = Fold(panel,signal,80,Settings())
        model = NativeFit(fold,"post2",64,.001,1)
        for observed,refs in [(True,[(0,20),(1,51),(0,60)]),(False,[(0,80),(1,80)])]:
            args = (model.series,refs,model.spec,model.candidate,panel.device,model.calendar,observed)
            a,_,actual = model.batch(*args)
            b,_,expected = runtime().make_batch(*args)
            for key in a:
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            if observed:
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
