"""Read-only adapter for earlier artifacts without resumable state."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st


def render(root,plan):
    root=Path(root)
    st.title('Revisión de la corrida · '+root.name)
    st.subheader('1. Estado y alcance')
    status=root/'status.json'
    if not status.exists():status=root/'project/status.json'
    st.json(json.loads(status.read_text()) if status.exists() else {'estado':'Sin estado normalizado; consultar artefactos'})
    st.caption('Adaptador de lectura: conserva la corrida y permite revisar sus artefactos. No convierte pesos antiguos en checkpoints completos de reanudación.')
    st.subheader('2. Evidencia de entrenamiento')
    paths=[root/'learning.parquet',root/'project/run/curvas/training_history.parquet']
    existing=next((p for p in paths if p.exists()),None)
    if existing:
        table=pd.read_parquet(existing)
        st.dataframe(table.tail(100),hide_index=True,width='stretch')
    else:st.caption('Esta corrida no conserva una tabla de aprendizaje compatible.')
    st.subheader('3. Evaluación disponible')
    p=root/'mac2_metrics_by_account.parquet'
    if not p.exists():p=root/'project/run/curvas/scores.parquet'
    if p.exists():st.dataframe(pd.read_parquet(p).head(100),hide_index=True,width='stretch')
    else:st.caption('No hay métricas fuera de muestra guardadas en el formato de este adaptador.')
    st.subheader('4. Revisar las curvas')
    st.link_button('Abrir Fast · elegir experimento / modelo','http://127.0.0.1:8510')
    with st.expander('Configuración y artefactos'):
        st.json(plan)
        st.write([str(p.relative_to(root)) for p in root.glob('*.parquet')])
