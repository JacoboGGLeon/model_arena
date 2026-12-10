from dataclasses import asdict
import hashlib,json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .repository import Repository,Filters
from model_arena.presentation import publication_view, winner_rows
from .layout_export import write_published_csv
from .theme import CSS
from .analysis import comparisons,score
from .history_bands import CONTEXT, MAD_MULTIPLIER, MAD_SCALE, VIEWS, WINDOW, fold_points, history_bands_figure, intervals, connected_history_figure


def render_app(config,athena):
 st.set_page_config(page_title='Observatorio de Cuentas Contables',layout='wide')
 st.markdown(CSS,unsafe_allow_html=True)
 storage_label=getattr(config,'storage_label','Athena')
 st.sidebar.markdown('<div class="obs-brand">Observatorio</div><div class="obs-brand-sub">CUENTAS CONTABLES · STREAMLIT + '+storage_label.upper()+' · 0.13.1</div>',unsafe_allow_html=True)
 tag=hashlib.sha256(json.dumps(asdict(config),sort_keys=True).encode()).hexdigest()
 @st.cache_data(ttl=300,max_entries=128,show_spinner=False)
 def fetch(sql,cache_tag,_client):return _client.all(sql)[0]
 @st.cache_data(ttl=300,max_entries=128,show_spinner=False)
 def result_page(handle,token,cache_tag,_client):return _client.page(handle,token)
 def data(sql):
  with st.spinner('Consultando resultados…'):return fetch(sql,tag,athena)
 def paged(sql,key,decorate=None):
  statekey='query_'+key
  if statekey not in st.session_state or st.session_state[statekey]['sql']!=sql:
   with st.spinner('Preparando consulta…'):handle=athena.execute(sql)
   st.session_state[statekey]=dict(sql=sql,handle=handle,tokens=[None],page=0)
  state=st.session_state[statekey];index=state['page']
  frame,next_token=result_page(state['handle'],state['tokens'][index],tag,athena)
  displayed=decorate(frame.copy()) if decorate is not None and not frame.empty else frame
  display=displayed.rename(columns={'account_id':'Cuenta','currency':'Divisa','taxonomy':'Taxonomía','budget':'Budget','cohort':'Población','observations':'Observaciones','candidate':'Modelo asignado','selection_source':'Origen de selección','has_alert':'Alertamiento','overdraft':'Sobregiro'})
  image_columns={name:st.column_config.ImageColumn(name,width='medium') for name in ('Saldo','Variación') if name in display}
  if image_columns:
   selection=st.dataframe(display,hide_index=True,use_container_width=True,column_config=image_columns,row_height=52,selection_mode='single-row',on_select='rerun',key=key+'_rows_'+str(index)+'_'+hashlib.sha256(sql.encode()).hexdigest()[:12])
   if selection.selection.rows:st.session_state['history_account' if key=='history' else 'alerts_account']=frame.account_id.iloc[selection.selection.rows[0]]
  else:st.dataframe(display,hide_index=True,use_container_width=True)
  left,middle,right=st.columns([1,3,1]);middle.caption(f'Página {index+1} · {len(frame)} filas · Lectura {storage_label}: {state["handle"].get("bytes_scanned",0)/1024**2:.2f} MB')
  if left.button('Anterior',disabled=index==0,key=key+'_prev'):state['page']-=1;st.rerun()
  if right.button('Siguiente',disabled=not next_token,key=key+'_next'):
   if len(state['tokens'])<=index+1:state['tokens'].append(next_token)
   state['page']+=1;st.rerun()
  return frame
 try:pubs=data(f'SELECT * FROM {config.table("publications")} ORDER BY published_at DESC,publication_id DESC')
 except Exception as exc:st.error('No se pudo consultar el registro de publicaciones. '+str(exc));return
 if pubs.empty:st.info('Publica primero una corrida con 10_Slow_System.ipynb.');return
 options=pubs.publication_id.tolist()
 initial=options.index(config.initial_publication_id) if config.initial_publication_id in options else 0
 if getattr(config,'external_publication_selector',False):
  pub=options[initial]
 else:
  pub=st.sidebar.selectbox('Corrida publicada',options,index=initial,format_func=lambda p:pubs.loc[pubs.publication_id==p,'run_id'].iloc[0]+' · '+pd.to_datetime(pubs.loc[pubs.publication_id==p,'published_at'].iloc[0],utc=True).tz_convert(config.display_timezone).strftime('%Y-%m-%d %H:%M'))
 selected=pubs[pubs.publication_id==pub].iloc[0]
 @st.cache_data(ttl=300,max_entries=32,show_spinner=False)
 def read_view(uri,cache_tag,_client):
  manifest=_client.publication_manifest(uri)
  if not manifest.get('view'):return None
  return manifest['view'] | {'reference_interval':manifest.get('interval',{})}
 view=publication_view(['saldo','variacion'],[.025,.5,.975],labels={'saldo':'Saldo','variacion':'Variación'},
                       metrics=['SMAPE','MAE','RMSE','Coverage'],routing=['account_id','target'])
 try:
  view=read_view(selected.manifest_uri,tag,athena) or view
 except Exception:
  st.sidebar.caption('Se usan las etiquetas MAC de compatibilidad para esta publicación.')
 repo=Repository(config,selected.run_id,pub,int(selected.shards),mac2_events=view.get('mac2_events',view.get('interval_method')=='mad'))
 if view.get('display_folds'):repo.display_folds=view['display_folds']
 repo.reference_interval=view.get('reference_interval') or {'method':view.get('interval_method','percentiles'),'window':20,'multiplier':2.0}
 repo.alert_method=view.get('alert_method','MAD publicado')
 repo.persisted_alert_methods=view.get('persisted_alert_methods',False)
 repo.ewma_scope=view.get('ewma_scope',{})
 repo.history_views=view.get('history_views')
 repo.history_default=view.get('history_default')
 targets={item['id']:item for item in view['targets']}
 pages=['Historia y budgets','Model Arena','Alertamientos']
 page=st.sidebar.radio('Monitor',pages,index=pages.index(getattr(config,'initial_page','Historia y budgets')))
 if st.sidebar.button('Actualizar resultados'):
  fetch.clear();result_page.clear();read_view.clear()
  for k in list(st.session_state):
   if k.startswith('query_'):del st.session_state[k]
  st.rerun()
 with st.sidebar.expander('Procedencia'):
  st.caption('Publicación: '+pub);st.caption(selected.protocol);st.caption('Versión del monitor: Model Arena 0.1.9')
  if st.button('Ver calendario de esta publicación',key='calendar_provenance'):
   try:
    calendar_info=data(f'SELECT * FROM {repo.table("calendar_provenance")} WHERE {repo.where()}')
    if calendar_info.empty:st.caption('La publicación no incluye procedencia del calendario.')
    else:
     details=calendar_info.iloc[0]
     st.caption('Generador: '+str(details.generator)+' · '+str(details.generator_version))
     st.caption('Perfil: '+str(details.profile)+' · '+str(details.feature_count)+' variables')
     st.caption(str(details.start_date)+' → '+str(details.end_date))
     st.caption('SHA-256: '+str(details.calendar_sha256))
     st.json(json.loads(details.metadata_json))
   except Exception as exc:
    if 'TABLE_NOT_FOUND' in str(exc):st.caption('Esta publicación anterior no incluye procedencia del calendario.')
    else:st.warning('No se pudo consultar la procedencia del calendario: '+str(exc))
 dimensions=data(f'SELECT currency,taxonomy,budget,cohort,count(*) AS accounts FROM {repo.table("inventory")} WHERE {repo.where()} GROUP BY currency,taxonomy,budget,cohort')
 currencies=sorted(dimensions.currency.dropna().unique());taxonomies=sorted(dimensions.taxonomy.dropna().unique());budgets=sorted(int(x) for x in dimensions.budget.dropna().unique())
 with st.expander('Descargar salidas MAC publicadas'):
  st.caption('Engine 2: proyecciones y métricas. Engine 3: validación y alertamiento. Layout original publicado, con sus asignaciones históricas; descarga independiente de los filtros de pantalla.')
  engine=st.selectbox('Salida',['engine2','engine3'])
  delivery_fold=st.selectbox('Tramo de la salida',getattr(repo,'display_folds',['F1','F2','F3','FUTURO']))
  if st.button('Preparar descarga MAC'):
   try:
    with st.spinner('Preparando el CSV completo…'), TemporaryDirectory(prefix='mac-export-') as directory:
     path=Path(directory)/(engine+'_'+delivery_fold+'.csv')
     with path.open('w',encoding='utf-8',newline='') as stream:
      count=write_published_csv(athena,repo,engine,delivery_fold,stream)
     if not count:st.info('Esta salida no tiene filas para el tramo seleccionado.')
     else:st.caption(f'{count:,} filas disponibles para descargar.')
     with path.open('rb') as stream:
      st.download_button('Descargar salida MAC CSV',stream,file_name=path.name,mime='text/csv',on_click='ignore')
   except Exception as exc:
    st.error('No se pudo preparar la descarga MAC: '+str(exc))
 st.title(page)
 if getattr(repo,'display_folds',None)==['FUTURO']:
  st.info('Ajuste final: historia observada y Horizonte de 20 cierres. No hay F1–F3 ni observados futuros para evaluar alertas. Las bandas sirven para visualizar el rango; los alertamientos del Horizonte quedan pendientes hasta disponer del observado.')
 with st.form('filters_'+page):
  a,b,c=st.columns(3)
  currency=a.selectbox('Divisa',['Todas']+currencies,index=(['Todas']+currencies).index('MXP') if 'MXP' in currencies else 0)
  taxonomy=b.selectbox('Taxonomía',['Todas']+taxonomies)
  budget=c.selectbox('Budget',['Todos']+budgets)
  search=st.text_input('Buscar cuenta') if page!='Model Arena' else ''
  st.form_submit_button('Aplicar filtros')
 filters=Filters(currency=None if currency=='Todas' else currency,taxonomy=None if taxonomy=='Todas' else taxonomy,budget=None if budget=='Todos' else budget,search=search)
 if page=='Historia y budgets':
  summary=data(repo.summary(filters));total=int(summary.accounts.sum()) if not summary.empty else 0
  st.metric('Cuentas contables',f'{total:,}')
  summary_view=st.radio('Vista del resumen',['Gráfico','Tabla'],horizontal=True,key='history_summary_view')
  tax=summary.groupby('taxonomy',dropna=False).accounts.sum().reset_index()
  matrix=summary.assign(budget=summary.budget.map(lambda v:'Sin budget' if pd.isna(v) else 'B'+str(int(v)))).pivot_table(index='taxonomy',columns='budget',values='accounts',aggfunc='sum',fill_value=0)
  matrix=matrix.reindex(columns=[f'B{i}' for i in range(1,11)]+(['Sin budget'] if 'Sin budget' in matrix.columns else []),fill_value=0)
  a,b=st.columns(2)
  with a:
   st.subheader('Cuentas por taxonomía')
   if summary_view=='Tabla':st.dataframe(tax,hide_index=True,use_container_width=True)
   else:
    fig=go.Figure(go.Bar(y=tax.taxonomy,x=tax.accounts,orientation='h',text=tax.accounts,textposition='auto',marker_color='#1464a5'))
    fig.update_layout(template='plotly_white',height=350,xaxis_title='Cuentas',margin={'t':15,'b':45,'l':10,'r':20})
    st.plotly_chart(fig,use_container_width=True)
  with b:
   st.subheader('Taxonomía × budget')
   if summary_view=='Tabla':st.dataframe(matrix,use_container_width=True)
   else:
    fig=go.Figure(go.Heatmap(x=matrix.columns,y=matrix.index,z=matrix.to_numpy(),colorscale='Blues',texttemplate='%{z:,.0f}',hovertemplate='%{y} · %{x}<br>%{z:,.0f} cuentas<extra></extra>'))
    fig.update_layout(template='plotly_white',height=350,xaxis_title='Budget',margin={'t':15,'b':45,'l':10,'r':20})
    st.plotly_chart(fig,use_container_width=True)
  a,b=st.columns(2);sort=a.selectbox('Ordenar cuentas',['Cuenta','Budget','Divisa','Taxonomía']);desc=b.checkbox('Descendente')
  def decorate_history(frame):
   import base64
   from .account_previews import spark
   from .common import literal
   ids=','.join(literal(x) for x in frame.account_id)
   previews=data('SELECT account_id,date,target,observed FROM '+repo.table('history')+' WHERE '+repo.where()+' AND account_id IN ('+ids+') ORDER BY account_id,date,target')
   for target,label,color in [('saldo','Saldo','#1464a5'),('variacion','Variación','#02a5a5')]:
    pictures={}
    for account_id in frame.account_id:
     g=previews[(previews.account_id==account_id)&(previews.target==target)].drop_duplicates('date').sort_values('date')
     pictures[account_id]='data:image/png;base64,'+base64.b64encode(spark(g.date.tolist(),g.observed.to_numpy(),set(),color,target)).decode()
    frame[label]=frame.account_id.map(pictures)
   return frame
  accounts=paged(repo.inventory(filters,sort,desc),'history',decorate=decorate_history)
  st.caption('Selecciona una fila para observar la cuenta. Las miniaturas muestran la historia completa de saldo y variación, sin marcadores de alertamientos.')
  if accounts.empty:return
  if st.session_state.get('history_account') not in accounts.account_id.tolist():st.session_state['history_account']=accounts.account_id.iloc[0]
  account=st.selectbox('Serie de la página',accounts.account_id.tolist(),key='history_account')
  history=data(repo.history(account))
  if history.empty or not history['target'].eq('saldo').any():
   st.info('Sin historia de saldo publicada para esta cuenta.')
   return
  st.subheader('Historia de la cuenta · '+account)
  restricted=bool(repo.history_views)
  if restricted:
   st.caption('Referencias históricas de EWMA y Percentiles. En Alertamientos, las bandas de Winner acompañan el puntual de cada paso. Esta comparación descriptiva no cambia el entrenamiento ni las alertas guardadas.')
  else:
   st.caption('Bandas históricas descriptivas. En MAD el centro es el saldo observado de la fecha; Winner usa el protocolo separado del paso anterior. Cambiar esta vista no cambia el entrenamiento ni las alertas publicadas.')
  choices=tuple(repo.history_views) if restricted else ('Percentiles','MAD','Z-score dinámico','EWMA causal','Superposición')
  default=repo.history_default if restricted else 'Superposición'
  key='history_interval_view_'+repo.alert_method if restricted else 'history_interval_view'
  view=st.radio('Vista de intervalos',choices,index=choices.index(default),horizontal=True,key=key)
  window_col, history_col=st.columns(2)
  window=int(window_col.number_input('Cierres previos para calcular intervalos',min_value=3,value=repo.reference_interval.get('window',WINDOW),step=1))
  full_history=history_col.checkbox('Ver historia completa')
  show_estimates=False
  reference=intervals(history,window,multiplier=repo.reference_interval.get('multiplier',MAD_MULTIPLIER))
  try:
   daily=data(repo.daily(account))
  except Exception as exc:
   st.warning('No se pudieron consultar los cortes publicados de la cuenta. '+str(exc))
   daily=pd.DataFrame()
  points=fold_points(daily)
  if view=='Superposición':
   from .history_bands import all_history_envelopes
   methods_available=[x for x in choices if x!='Superposición']
   methods=st.multiselect('Envolventes visibles',methods_available,default=methods_available)
   a,b=st.columns(2)
   span=int(a.number_input('Span EWMA · memoria exponencial',min_value=2,value=20,step=1))
   width=float(b.number_input('Ancho EWMA · múltiplo de σ' if restricted else 'Ancho z-score y EWMA · múltiplo de σ',min_value=.1,value=2.,step=.1))
   st.plotly_chart(all_history_envelopes(history,daily,methods,window=window,span=span,multiplier=width,full_history=full_history),use_container_width=True)
   st.caption('Morado: Percentiles; verde: EWMA. Puedes superponer ambos u ocultarlos con la leyenda. Son referencias descriptivas, no intervalos predictivos calibrados.' if restricted else 'Morado: Percentiles; azul: MAD; ámbar: z-score acumulado; verde: EWMA. Usa el selector o pulsa la leyenda para ocultar un método en ambos paneles. Z-score y EWMA se comparan con el mismo múltiplo de σ. Son referencias descriptivas, no intervalos predictivos calibrados.')
  elif view=='EWMA causal':
   from .history_bands import ewma_history_figure
   ewma_span=int(st.number_input('Span EWMA · memoria exponencial',min_value=2,value=20,step=1))
   ewma_k=float(st.number_input('Ancho de la envolvente EWMA · múltiplo de σ',min_value=.1,value=2.,step=.1))
   st.plotly_chart(ewma_history_figure(history,daily,span=ewma_span,multiplier=ewma_k,full_history=full_history),use_container_width=True)
   st.caption(f'EWMA causal: media y dispersión exponenciales calculadas solo con cierres anteriores. Span {ewma_span}, α = {2/(ewma_span+1):.3f}; mínimo 5 observaciones previas. Límites = media anterior ± {ewma_k:g}σ anterior. Responde después de los saltos: no garantiza envolverlos ni representa cobertura predictiva calibrada. La ventana móvil corresponde a las otras vistas. No modifica entrenamiento ni Alertamientos.')
  elif view=='Z-score dinámico':
   from .historical_sigma import history_figure as sigma_history_figure
   wide=history.pivot(index='date',columns='target',values='observed').sort_index().rename(columns={'saldo':'balance','variacion':'variation'}).reset_index()
   fig,_=sigma_history_figure(wide)
   fig.layout.annotations[0].text='Historia de saldo'
   fig.layout.annotations[1].text='Historia de variación'
   if not full_history and not points.empty:
    dates=pd.to_datetime(wide.date)
    first=points.index.min()
    start=dates.iloc[max(0,dates.searchsorted(first)-CONTEXT)]
    fig.update_xaxes(range=[start,dates.max()])
   for date,fold in points['fold'].items() if not points.empty else []:
    fig.add_vline(x=date.isoformat(),line_dash='dot',line_color='#526b83',row='all',col=1)
   st.plotly_chart(fig,use_container_width=True)
   st.caption('Z-score dinámico original: (observado − media anterior) / σ anterior. Referencia acumulada con datos estrictamente anteriores, σ poblacional y mínimo 5 observaciones. Verde: ±1σ; amarillo: 1–2σ; rojo: 2–3σ; valores mayores quedan fuera del sombreado. No es un intervalo predictivo calibrado. Los controles de ventana y puntual publicado corresponden a las otras vistas.')
  else:
   st.plotly_chart(connected_history_figure(history,daily,view,window=window,
                                       multiplier=repo.reference_interval.get('multiplier',MAD_MULTIPLIER),
                                       full_history=full_history,show_estimates=show_estimates),use_container_width=True)
  if view=='Percentiles':
   st.caption(f'Percentiles móviles Q2.5, Q50 y Q97.5 de los {window} saldos anteriores.')
  if view=='MAD':
   st.caption(f"Envolvente descriptiva: saldo observado ± {repo.reference_interval.get('multiplier',MAD_MULTIPLIER)} × {MAD_SCALE} × MAD de los {window-1} cambios entre los {window} saldos anteriores.")
   widths=(reference.mad_high-reference.mad_low).dropna()
   if len(widths):
    zero=int(widths.eq(0).sum())
    st.info(f'MAD sí se calcula. Ancho mediano: {widths.median():,.2f} en moneda de la cuenta. {zero} de {len(widths)} cierres tienen ancho cero ({zero/len(widths):.1%}). Una banda estrecha puede quedar oculta por la línea a esta escala. Si predominan cambios iguales, MAD puede llegar a cero aunque haya saltos aislados; entonces la banda colapsa sobre el saldo observado o sobre cero en variación.')
  if not full_history and not points.empty:
   st.caption(f'La vista abre hasta {CONTEXT} cierres antes del primer fold. Puedes ver toda la historia publicada con el control superior.')
  if show_estimates and (points.empty or points['model_q50'].isna().all()):
   st.info('Esta cuenta no tiene estimaciones puntuales publicadas al inicio de F1–F3.')
  available = 'mad_low' if view=='MAD' else 'pct_low'
  if view in ('MAD','Percentiles') and reference[available].isna().all():
   st.info('La historia disponible no completa la ventana de referencia seleccionada.')
  st.download_button('Descargar historia y z-score de la cuenta',history.to_csv(index=False),file_name='historia_'+account+'.csv')
 elif page=='Model Arena':
  a,b,c=st.columns(3)
  options=list(targets)+(['Ambos'] if len(targets)>1 else [])
  target=a.selectbox('Objetivo',options,format_func=lambda name:targets.get(name,{}).get('label',name))
  metric=b.selectbox('Métrica',view['metrics'])
  fold=c.selectbox('Evaluación',['F1–F3','F1','F2','F3']+(['TEST'] if storage_label=='SQLite' else []))
  mode=st.radio('Resultado mostrado',['Mejor por input','Winner operativo'],horizontal=True)
  st.caption('Configuración fija; TEST es el bloque reservado.' if storage_label=='SQLite' else 'F1–F3 participaron en selección. Los filtros consultan las asignaciones operativas publicadas.')
  raw=data(repo.metrics(filters,None if fold=='F1–F3' else fold))
  if raw.empty:st.info('No hay métricas evaluadas para esta población. Las asignaciones zero-shot no implican evaluación individual de todos los candidatos.');return
  if currency=='Todas':
   st.info('Cada divisa se mantiene en su propio panel.');panel=st.selectbox('Divisa del panel',sorted(raw.currency.unique()));raw=raw[raw.currency==panel]
  ranking=st.radio('Elegir la configuración por',['Universo filtrado','Cada budget'],horizontal=True) if mode=='Mejor por input' else 'Cada budget'
  presentation=st.radio('Vista de resultados',['Gráfico','Tabla'],horizontal=True,key='arena_presentation')
  objectives=list(targets) if target=='Ambos' else [target]
  panels=st.columns(len(objectives))
  for objective,panel in zip(objectives,panels):
   with panel:
    definition=targets[objective]
    st.subheader(definition['label'])
    if definition.get('unit'):st.caption(definition['unit'])
    table=comparisons(raw,metric,objective,mode,ranking)
    if table.empty:
     st.info('Sin comparación pareada disponible para este objetivo.')
     continue
    tabs=st.tabs(['Baseline','Modelo','Baseline vs Modelo'])
    for tab,column in zip(tabs,['baseline_value','value','improvement']):
     with tab:
      if presentation=='Gráfico':
       matrix=table.pivot_table(index='budget',columns='input',values=column,aggfunc='mean')
       color='RdBu' if column=='improvement' else 'Blues'
       fig=go.Figure(go.Heatmap(x=matrix.columns,y=matrix.index,z=matrix.to_numpy(),
                               colorscale=color,zmid=0 if column=='improvement' else None,
                               texttemplate='%{z:.3f}'))
       fig.update_layout(template='plotly_white',xaxis_title='Input',yaxis_title='Budget')
       st.plotly_chart(fig,use_container_width=True,key=f'arena_{objective}_{column}')
      else:
       columns=['budget','input','candidate','accounts','n',column]
       if column=='improvement':columns+=['baseline_value','value','difference','better']
       st.dataframe(table[columns],hide_index=True,use_container_width=True)
    st.download_button('Descargar comparación filtrada',table.to_csv(index=False),
                       file_name=f'baseline_winner_{objective}.csv',key=f'arena_download_{objective}')
  if mode=='Winner operativo' and st.checkbox('Explorar asignaciones operativas por cuenta'):
   accounts=paged(repo.inventory(filters),'routing')
   if not accounts.empty:
    account=st.selectbox('Cuenta para ver sus ganadores',accounts.account_id.tolist())
    row=accounts.loc[accounts.account_id==account].iloc[0]
    routes=pd.DataFrame(winner_rows(account,row.candidate,row.selection_source,objectives))
    st.dataframe(routes,hide_index=True,use_container_width=True)
    if st.checkbox('Ver pronósticos de esta cuenta'):
     daily=data(repo.daily(account))
     st.dataframe(daily[daily.target.isin(objectives)],hide_index=True,use_container_width=True)
  st.subheader('Modelo y entrenamiento')
  st.caption('Curvas reales por época: entrenamiento fijo y validación temporal. Total, budget y cuenta usan las evaluaciones registradas; F1–F3 participaron en selección, no son Test independiente.')
  scope=st.radio('Ámbito de las loss',['Total','Budget','Cuenta'],horizontal=True)
  if scope=='Budget':
   selected_budget=st.selectbox('Budget de las loss',list(range(1,11)))
   curve_filters=Filters(currency=filters.currency,budget=int(selected_budget))
   try:curves=data(repo.learning_entities(curve_filters))
   except Exception:curves=pd.DataFrame()
  elif scope=='Cuenta':
   selected_account=st.text_input('Cuenta de las loss')
   try:curves=data(repo.learning_entities(account=selected_account)) if selected_account else pd.DataFrame()
   except Exception:curves=pd.DataFrame()
  else:
   try:curves=data(repo.learning_entities(Filters(currency=filters.currency)))
   except Exception:
    try:curves=data(repo.learning_curves())
    except Exception:curves=pd.DataFrame()
  if curves.empty:st.info('Esta publicación no guardó entrenamiento fijo y validación por época. Disponible al ejecutar una nueva corrida instrumentada; no puede reconstruirse desde los pesos finales.')
  else:
   options=sorted(curves.candidate.str.split('_').str[0].unique())
   inp=st.radio('Input de las curvas',options,horizontal=True)
   curves=curves[curves.candidate.str.startswith(inp+'_')]
   fold=st.radio('Fold de las curvas',['F1','F2','F3','Todos','FUTURO'],horizontal=True)
   curves=curves[curves.fold.isin(['F1','F2','F3'])] if fold=='Todos' else curves[curves.fold==fold]
   names=sorted(curves.candidate.unique())
   chosen=st.multiselect('Modelos a comparar',names,default=names[:1])
   curves=curves[curves.candidate.isin(chosen)]
   display=st.radio('Vista de las curvas',['Gráfico','Tabla'],horizontal=True)
   if display=='Tabla':st.dataframe(curves,hide_index=True,use_container_width=True)
   else:
    from .classic_charts import figure
    st.plotly_chart(figure(curves),use_container_width=True)
   if fold=='FUTURO':st.caption('FUTURO usa toda la historia para entrenar: sólo hay curva de entrenamiento; no se inventa validación sin observado.')
  with st.expander('Configuraciones de todos los candidatos'):
   configs=data(repo.candidates());st.dataframe(configs,hide_index=True,use_container_width=True)
  with st.expander('Intentos HPO · completados y podados'):
   if st.button('Ver estados de todos los trials'):
    try:
     audit=data(repo.hpo_trials())
     if audit.empty:st.info('Esta publicación no incluye el registro de estados de HPO.')
     else:
      import plotly.express as px
      audit['encoder_kind']=audit.parameters_json.map(lambda value:json.loads(value).get('encoder_kind',json.loads(value).get('family','tft_compact')))
      counts=audit.groupby(['input','encoder_kind','state']).size().reset_index(name='trials')
      st.plotly_chart(px.bar(counts,x='input',y='trials',color='state',barmode='stack',labels={'input':'Input','trials':'Intentos','state':'Estado'}),use_container_width=True)
      st.dataframe(audit,hide_index=True,use_container_width=True)
      st.caption('PRUNED conserva las loss parciales y parámetros; sólo COMPLETE compite por ganador con F1–F3 completos. La última loss intermedia no es el score final.')
    except Exception as exc:st.warning('No se pudo leer el registro de HPO de esta publicación: '+str(exc))

 else:
  if storage_label=='SQLite':st.caption('Engine 3 oficial donde hay FX (MXP en este snapshot).')
  from .alerts_view import render_alerts
  render_alerts(repo,data,paged,filters)
