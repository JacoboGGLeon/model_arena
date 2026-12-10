"""Narrative read-only view of the six final-only fits."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from .experiment_console import is_running


@st.fragment(run_every='5s')
def render(base,root):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text())
    status=json.loads((root/'status.json').read_text())
    st.title('¿Cómo aprenden los modelos con toda la historia?')
    st.write('DLinear con covariables, TiDE y TFT con GRU. X3: historia numérica y calendario pasado y futuro. Saldo y variación entrenados por separado.')
    st.caption('1000 series de origen · RMSE con normalización afín · 75 épocas por ajuste · Sin F1/F2/F3 ni HPO. Las cuentas participan según sus ventanas completas; no se rellenan saldos faltantes.')
    st.subheader('1. Dónde estamos')
    rows=[];total=0
    for model in plan['models']:
        for target in plan['targets']:
            p=root/(model+'_'+target)
            completed=(p/'COMPLETE.json').exists()
            try:trace=pd.read_parquet(p/'learning.parquet')
            except (OSError,ValueError):trace=pd.DataFrame()
            epochs=int(trace.epoch.max()) if not trace.empty else 0;total+=epochs
            rows.append(dict(Modelo=model,Objetivo=target,Épocas=f'{epochs}/75',Estado='Completado' if completed else ('Entrenando' if status.get('task')==p.name and is_running(root) else 'Pendiente'),Checkpoint=(p/'checkpoint.pt').exists()))
    st.progress(total/450,text=f'{total}/450 épocas · seis ajustes independientes')
    st.write('Estado registrado:',status.get('state'),'· Tarea:',status.get('task','—'))
    if status.get('state')=='FAILED':st.error(status.get('message','Error de entrenamiento'))
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.subheader('2. Qué está aprendiendo')
    model=st.selectbox('Modelo que quieres revisar',plan['models'])
    st.write('Comparamos cada objetivo consigo mismo. Una pérdida menor en entrenamiento no demuestra todavía una mejora al pronosticar fechas posteriores.')
    traces={}
    for col,target in zip(st.columns(2),plan['targets']):
        with col:
            st.markdown('**'+('Saldo' if target=='saldo' else 'Variación')+'**')
            try:
                trace=pd.read_parquet(root/(model+'_'+target)/'learning.parquet')
                traces[target]=trace
                first,last=trace.fixed_train.iloc[0],trace.fixed_train.iloc[-1]
                st.metric('RMSE actual · ventanas fijas',f'{last:.3e}',f'{100*(last/first-1):+.1f} % frente a la primera época' if first else None,delta_color='inverse')
                st.caption(f'Inicial: {first:.3e}. Mismas 512 ventanas de entrenamiento en cada época; sin observados futuros.')
                fig=go.Figure(go.Scatter(x=trace.epoch,y=trace.fixed_train,mode='lines',name='RMSE de entrenamiento fijo'))
                fig.update_layout(title='Aprendizaje de '+target,height=280,xaxis_title='Época',yaxis_title='RMSE normalizado',yaxis_tickformat='.2e',margin=dict(t=45,b=40))
                st.plotly_chart(fig,width='stretch')
            except (OSError,ValueError):st.info('Todavía no hay épocas guardadas para este objetivo.')
    st.caption('Saldo y variación tienen modelos, optimizadores y schedulers independientes. Sus pérdidas no se suman; ningún objetivo domina la actualización del otro.')
    with st.expander('Detalles del entrenamiento: ventanas sorteadas y learning rate'):
        for target,trace in traces.items():
            st.write(target)
            st.line_chart(trace.set_index('epoch')[['train','fixed_train']])
            st.line_chart(trace.set_index('epoch')[['lr']])
            st.dataframe(trace.tail(),hide_index=True)
    target=st.selectbox('Objetivo para revisar participación y horizonte',plan['targets'])
    path=root/(model+'_'+target)
    if (path/'participation.parquet').exists():
        participation=pd.read_parquet(path/'participation.parquet')
        st.write(f'Cuentas con ventanas de entrenamiento: {int(participation.training_windows.gt(0).sum())}/1000. Cuentas elegibles para pronóstico: {int(participation.forecast_eligible.sum())}/1000.')
        with st.expander('Participación por cuenta'):st.dataframe(participation,hide_index=True)
    st.subheader('3. ¿Realmente mejora el pronóstico?')
    st.info('Pendiente de comprobar: entrenamos con toda la historia y solo pronosticamos fechas futuras. No hay un bloque reservado con observados. No mostramos una falsa comparación de precisión.')
    st.subheader('4. Revisar el horizonte')
    st.link_button('Abrir Fast · elegir DLinear, TiDE o TFT-GRU','http://127.0.0.1:8510')
    if (path/'point_forecasts.parquet').exists():
        forecasts=pd.read_parquet(path/'point_forecasts.parquet')
        account=st.selectbox('Cuenta del horizonte',sorted(forecasts.account_id.unique()))
        st.line_chart(forecasts[forecasts.account_id.eq(account)].set_index('date')[['forecast']])
        st.caption('Pronóstico de 20 cierres, sin observado futuro. Las bandas se evaluarán después; aquí se revisa el puntual.')
    else:st.caption('El horizonte estará disponible cuando termine el ajuste seleccionado.')
    with st.expander('Configuración y errores'):
        st.json(plan)
        if (root/'stderr.log').exists():st.code((root/'stderr.log').read_text(errors='replace')[-5000:])
