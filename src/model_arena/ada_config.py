"""The fixed, explicitly bounded set of implementations validated on the 0110 line."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re

MODELS=('dlinear','tide','tft_gru')
TRAINABLE='cuentas_entrenamiento'
ELIGIBLE=(TRAINABLE,'cuentas_atipicos')


@dataclass(frozen=True)
class ADAConfig:
    source: dict
    models: tuple=MODELS
    targets: tuple=('saldo','variacion')
    folds: tuple=('F1','F2','F3','FUTURO')
    epochs: int=75
    window: int=20
    horizon: int=20
    lr: float=.001
    weight_decay: float=0.
    gradient_clip: float=1.
    batch_size: int=128
    samples_per_epoch: int=4096
    seed: int=42
    device: str='cuda'
    cpu_threads: int=4
    bands: tuple=('Percentiles','EWMA')
    ewma_span: int=20
    ewma_multiplier: float=2.
    publication: dict=field(default_factory=dict)
    mode: str='fixed'
    hpo_trials: int=15
    hpo_epochs: int=15

    def __post_init__(self):
        if tuple(self.models)!=MODELS or tuple(self.targets)!=('saldo','variacion'):
            raise ValueError('This release runs only DLinear, TiDE and TFT-GRU, separately for saldo and variacion')
        if tuple(self.folds)!=('F1','F2','F3','FUTURO') or self.window!=20 or self.horizon!=20:
            raise ValueError('The validated protocol is L20/H20 with F1/F2/F3 and a final fit')
        if self.epochs<1 or self.batch_size<1 or self.samples_per_epoch<1 or self.cpu_threads<1:
            raise ValueError('Positive training dimensions required')
        if self.lr!=.001 or self.weight_decay!=0 or self.gradient_clip!=1:
            raise ValueError('Preserve the tested LR=.001, WD=0 and clipping norm=1')
        if self.device not in ('cuda','cpu') or tuple(self.bands)!=('Percentiles','EWMA'):
            raise ValueError('Unsupported device or band methods')
        if self.mode not in ('fixed','hpo') or self.hpo_trials<1 or self.hpo_epochs<1:
            raise ValueError('mode must be fixed or hpo with positive budgets')
        if self.ewma_span<2 or self.ewma_multiplier<=0:
            raise ValueError('Invalid EWMA settings')
        kind=self.source.get('kind')
        if kind not in ('athena','parquet'):
            raise ValueError('source.kind must be athena or parquet')
        if self.source.get('account_limit',0)!=0 or self.source.get('observations_limit',0)!=0:
            raise ValueError('ADA Run All does not allow account or history sampling limits')
        if kind=='athena':
            for key in ('catalog','database','table','fx_database','fx_table'):
                if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',self.source.get(key,'')):
                    raise ValueError('Configure a safe Athena identifier: '+key)
            for key in ('region','workgroup','query_output','unload_s3'):
                if not self.source.get(key) or '<' in self.source[key]:
                    raise ValueError('Configure source.'+key)
        elif not self.source.get('path'):
            raise ValueError('Configure source.path')

    @classmethod
    def read(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))

    def as_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def default_band_method(self):return 'EWMA'

    def plan(self):
        return dict(models=list(self.models),input='X3',training_taxonomy=TRAINABLE,
                    forecast_taxonomies=list(ELIGIBLE),account_limit=0,history_limit=0,
                    historical_fits=18,final_fits=6,epochs_per_fit=self.epochs,
                    loss='RMSE in reversible window-affine space',hpo=self.mode=='hpo',
                    hpo_candidates=6*self.hpo_trials if self.mode=='hpo' else 0,
                    hpo_fold_fits=18*self.hpo_trials if self.mode=='hpo' else 0,
                    hpo_epochs=self.hpo_epochs if self.mode=='hpo' else 0,
                    bands=list(self.bands),default_band_method=self.default_band_method,architecture=dict(
                        dlinear='Darts native DLinear, kernel=5, with historical/future covariates',
                        tide='NeuralForecast TiDE, encoder/head 1x32, GELU, no LayerNorm',
                        tft_gru='TFT compact, GRU 1x32, head 1x32, GELU, LayerNorm, 4 attention heads'))
