"""The unchanged native Fast layout, backed by a completed ADA snapshot."""
import json
import os
from pathlib import Path
from contextlib import closing
import sqlite3
import streamlit as st
from model_arena.fast_local_ui import LocalConfig,LocalQueries
from model_arena._mac_runtime.observatorio_athena.ui import render_app

root=Path(os.environ['MODEL_ARENA_ADA_RUN'])
plan=json.loads((root/'plan.json').read_text())
if not (root/'postprocess-receipt.json').exists():
    st.info('El postproceso todavía no ha terminado. Consulta el monitor de avance.');st.stop()
models={json.loads(p.read_text())['name']:p for p in sorted((root/'fast').glob('*.json')) if p.with_suffix('.sqlite').exists()}
choice=st.sidebar.selectbox('Corrida publicada',list(models))
manifest=models[choice];meta=json.loads(manifest.read_text());path=manifest.with_suffix('.sqlite')
method=st.sidebar.radio('Método de bandas y alertamientos',['Percentiles publicados','EWMA experimental'],index=1,
                       format_func=lambda x:'EWMA' if x=='EWMA experimental' else 'Percentiles')
with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as conn:
    render_app(LocalConfig(str(path)+'|'+method,path.stat().st_mtime_ns,initial_publication_id='original50',
               initial_page='Alertamientos',external_publication_selector=True),LocalQueries(conn,True,meta,method))
