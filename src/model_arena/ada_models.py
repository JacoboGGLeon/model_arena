"""The three tested networks; HPO changes parameters, never the model registry."""
from torch import nn
from .final_x3 import ProviderNetwork,GRUState


def network(kind,flags,parameters=None):
    if not parameters or not parameters.get('architecture'):
        return ProviderNetwork(kind,flags)
    a=parameters['architecture']
    model=ProviderNetwork.__new__(ProviderNetwork);nn.Module.__init__(model);model.kind=kind
    if kind=='dlinear':
        from darts.models.forecasting.dlinear import _DLinearModule
        model.core=_DLinearModule(input_dim=1+flags,output_dim=1,future_cov_dim=flags,static_cov_dim=0,
            nr_params=1,shared_weights=False,kernel_size=a['kernel_size'],const_init=True,input_chunk_length=20,output_chunk_length=20)
    elif kind=='tide':
        from .models.complete import CompleteNetwork,CompleteParameters
        model.core=CompleteNetwork(family='tide',targets=1,window=20,h=20,historical=flags,future=flags,
            parameters=CompleteParameters(architecture=dict(hidden_size=a['width'],num_encoder_layers=a['encoder_depth'],
                num_decoder_layers=a['head_depth'],decoder_output_dim=8,temporal_decoder_dim=32,dropout=a['dropout'],
                layernorm=False,activation='GELU')),point=True)
    elif kind=='tft_gru':
        from .models.tft import Network,TFTParameters
        model.core=Network(1,20,flags,flags,TFTParameters(encoder_kind='tft_compact',encoder_design='shared',
            width=a['width'],depth=a['encoder_depth'],decoder_depth=a['head_depth'],activation='GELU',dropout=a['dropout']),window=20,point=True)
        model.core.encoders[0].encoder=GRUState(a['width'],a['width'],a['encoder_depth'],batch_first=True,
                                              dropout=a['dropout'] if a['encoder_depth']>1 else 0.)
    else:raise ValueError('Unregistered ADA model: '+kind)
    return model


def suggest(trial,kind):
    parameters=dict(lr=trial.suggest_float('lr',1e-4,3e-3,log=True))
    if kind=='dlinear':parameters['architecture']=dict(kernel_size=trial.suggest_categorical('kernel_size',[3,5,7,11]))
    else:
        parameters['architecture']=dict(width=trial.suggest_categorical('width',[32,64]),
            encoder_depth=trial.suggest_categorical('encoder_depth',[1,2]),head_depth=trial.suggest_categorical('head_depth',[1,2]),
            dropout=trial.suggest_categorical('dropout',[0.,.1,.2]))
    return parameters
