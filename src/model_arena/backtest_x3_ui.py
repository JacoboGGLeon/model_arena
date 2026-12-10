"""Narrative monitor for historical X3 evaluation and native Fast publication."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from .experiment_console import is_running


@st.fragment(run_every='5s')
def render(base, root):
    root = Path(root)
    plan = json.loads((root/'plan.json').read_text())
    status = json.loads((root/'status.json').read_text())
    st.title('¿Cómo pronostican los modelos desde cada corte?')
    st.write('DLinear con covariables, TiDE y TFT-GRU · X3 · Saldo y variación por separado. Recuperamos F1–F3 para contrastar el pronóstico con lo que ocurrió después.')
    st.caption('1,000 series · RMSE con normalización afín · 75 épocas por ajuste · Configuración fija, sin HPO. El Horizonte del ajuste final anterior se conserva.')
    st.subheader('1. Dónde estamos')
    rows = []
    total = 0
    for fold in plan['folds']:
        for model in plan['models']:
            for target in plan['targets']:
                path = root/fold['fold']/(model+'_'+target)
                try:
                    epochs = int(pd.read_parquet(path/'learning.parquet').epoch.max())
                except (OSError,ValueError):
                    epochs = 0
                total += epochs
                participation_file=path/'participation.parquet'
                participation=pd.read_parquet(participation_file) if participation_file.exists() else None
                rows.append(dict(Corte=fold['fold'],Origen=fold['origin'],Modelo=model,Objetivo=target,
                    Entrenan=int(participation.training_windows.gt(0).sum()) if participation is not None else None,
                    Pronóstico=int(participation.forecast_eligible.sum()) if participation is not None else None,
                    Épocas=f'{epochs}/75',Estado='Completado' if (path/'COMPLETE.json').exists() else
                    ('Entrenando' if status.get('fold')==fold['fold'] and status.get('task')==path.name and is_running(root) else 'Pendiente')))
    st.progress(total/1350, text=f'{total}/1,350 épocas · 18 ajustes históricos independientes')
    st.write('Estado registrado:',status.get('state'))
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.caption('Las 1,000 cuentas siguen en el universo. Cada corte usa únicamente las ventanas completas disponibles entonces. Una cuenta sin 20 cierres de contexto no recibe un pronóstico histórico ficticio; puede participar en cortes posteriores.')
    if status.get('state')=='FAILED':
        st.error(status.get('message'))
    st.subheader('2. Qué está aprendiendo')
    model = st.selectbox('Modelo que quieres revisar',plan['models'])
    fold = st.selectbox('Ajuste histórico',['F1','F2','F3'])
    st.write('La pérdida de entrenamiento muestra el ajuste de la red. La calidad del pronóstico se comprueba por separado, en las fechas posteriores al corte.')
    for col,target in zip(st.columns(2),plan['targets']):
        with col:
            st.markdown('**'+('Saldo' if target=='saldo' else 'Variación')+'**')
            path = root/fold/(model+'_'+target)/'learning.parquet'
            if path.exists():
                trace = pd.read_parquet(path)
                first,last = trace.fixed_train.iloc[0],trace.fixed_train.iloc[-1]
                st.metric('RMSE · ventanas fijas de train',f'{last:.3e}',f'{100*(last/first-1):+.1f} % frente a la primera época' if first else None,delta_color='inverse')
                fig = go.Figure(go.Scatter(x=trace.epoch,y=trace.fixed_train,mode='lines',name=target))
                fig.update_layout(height=280,xaxis_title='Época',yaxis_title='RMSE normalizado',yaxis_tickformat='.2e')
                st.plotly_chart(fig,width='stretch')
            else:
                st.info('Todavía no hay épocas guardadas para este ajuste.')
    st.subheader('3. ¿Realmente mejora el pronóstico?')
    metrics = root/'fast'/(model+'-metrics.csv')
    if metrics.exists():
        st.dataframe(pd.read_csv(metrics),hide_index=True,width='stretch')
        st.caption('Métricas en moneda nativa, separadas por divisa, objetivo y corte. Baseline es solo una referencia. F1–F3 ya se han inspeccionado en el desarrollo; no constituyen una prueba final independiente.')
    else:
        st.info('Se calculará con los observados de F1–F3 al terminar los ajustes. Una pérdida menor en train no se presenta como mejora predictiva.')
    st.subheader('4. Revisar las cuentas y sus alertamientos')
    st.link_button('Abrir Fast · cuatro vistas nativas con EWMA','http://127.0.0.1:8510')
    st.caption('La publicación incluye historia, F1, F2, F3 y Horizonte. EWMA y los alertamientos se guardan en postproceso; Fast los lee para conteos, miniaturas, detalle y Timeline.')
    with st.expander('Configuración y errores'):
        st.json(plan)
        if (root/'stderr.log').exists():
            st.code((root/'stderr.log').read_text(errors='replace')[-5000:])
