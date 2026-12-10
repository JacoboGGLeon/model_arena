"""Read-only narrative for either complete-data protocol."""
import json,os
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

@st.fragment(run_every='5s')
def render(root_path=None):
    root=Path(root_path or os.environ['MODEL_ARENA_ADA_RUN'])
    plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text())
    hpo=plan['mode']=='hpo'
    st.title('¿Qué está aprendiendo el modelo en ADA?')
    st.write('DLinear, TiDE y TFT-GRU · X3 · Saldo y variación independientes · '+('Con HPO' if hpo else 'Configuración fija'))
    st.subheader('1. Dónde estamos')
    states={'CREATED':'Configuración lista','PREPARE':'Preparando el dataset',
            'FIT':'Entrenando las redes','TRAINING':'Entrenando las redes',
            'PREDICT':'Generando pronósticos','POSTPROCESS':'Calculando bandas y alertamientos',
            'PUBLISH':'Publicando resultados','COMPLETE':'Proceso completado',
            'FAILED':'Proceso detenido por un error','INTERRUPTED':'Interrumpido; se puede reanudar'}
    st.write('Estado:',states.get(status['state'],status['state']))
    if status.get('model'):
        phase='Búsqueda de hiperparámetros' if status.get('phase')=='HPO' else 'Ajuste de la red'
        detail=f"{phase} · {status['model']} · {status.get('target','')} · {status.get('fold','')}"
        if 'trial' in status:detail+=f" · candidato {status['trial']+1}"
        if 'epoch' in status:detail+=f" · época {status['epoch']}"
        st.caption(detail)
    if status['state']=='FAILED':st.error(status.get('error','Consulta los archivos de la corrida'))
    st.json(plan.get('participants',{}),expanded=False)
    publication=json.loads((root/'config.json').read_text()).get('publication',{}).get('enabled',False)
    stages=[dict(Etapa=label,Estado='Completado' if (root/(name+'-receipt.json')).exists() else
        ('No solicitada' if name=='publish' and not publication else 'Pendiente')) for name,label in
        [('fit','Entrenamiento'),('predict','Pronósticos F1–F3 y Horizonte'),('postprocess','Bandas y alertamientos'),('publish','Publicación en Athena/S3')]]
    st.dataframe(pd.DataFrame(stages),hide_index=True,width='stretch')
    if hpo:
        st.caption(f"HPO compara hiperparámetros en F1–F3 sobre entrenables. Después se ajusta la configuración seleccionada durante {plan['epochs_per_fit']} épocas por corte y en Final. F1–F3 forman parte de la selección; no son un test independiente.")
    st.subheader('2. Qué está aprendiendo')
    model=st.selectbox('Modelo',plan['models']);fold=st.selectbox('Ajuste',['F1','F2','F3','FUTURO'])
    for col,target in zip(st.columns(2),['saldo','variacion']):
        with col:
            st.markdown('**'+target.capitalize()+'**')
            path=root/fold/(model+'_'+target)/'learning.parquet'
            if path.exists():
                d=pd.read_parquet(path);first,last=d.fixed_train.iloc[0],d.fixed_train.iloc[-1]
                st.metric('RMSE normalizado · train fijo',f'{last:.3e}',f'{100*(last/first-1):+.1f} %' if first else None,delta_color='inverse')
                fig=go.Figure(go.Scatter(x=d.epoch,y=d.fixed_train,mode='lines',name=target))
                fig.update_layout(height=280,xaxis_title='Época',yaxis_title='RMSE normalizado',yaxis_tickformat='.2e')
                st.plotly_chart(fig,width='stretch')
            else:st.info('Este ajuste aún no tiene épocas guardadas.')
    st.caption('Una pérdida de entrenamiento menor no demuestra por sí sola una mejora predictiva. Cada objetivo tiene su propia red y su propio optimizador.')
    st.subheader('3. ¿Realmente mejora el pronóstico?')
    metric=root/'fast'/(model+'-metrics.csv')
    if metric.exists():
        metrics=pd.read_csv(metric)
        metrics['model']=metrics['model'].replace({'original50':model})
        st.dataframe(metrics,hide_index=True,width='stretch')
    else:st.info('Pendiente de comparar contra los observados posteriores a cada corte.')
    st.subheader('4. Verlo en las cuentas')
    st.write('Fast conserva las cuatro vistas de Saldo, Variación y Timeline. EWMA es el método inicial; Percentiles permite comparar. Ambos se leen del postproceso guardado; no entrenan redes adicionales.')
    with st.expander('Selección y configuración'):
        if (root/'selection.json').exists():st.json(json.loads((root/'selection.json').read_text()))
        st.json(plan)
if __name__=='__main__':
    st.set_page_config(page_title='Model Arena · ADA',layout='wide')
    render()
