"""Vista C2.1 de alertamientos sobre consultas publicadas en Athena."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from .alert_taxonomy import SEVERITY_COLORS
from .common import literal
from .historical_bands import observed_bands

FOLDS = ['F1', 'F2', 'F3', 'FUTURO']
GRADES = ['MUY BAJO', 'BAJO', 'MEDIO', 'ALTO']
COLORS = {'Observado': '#235a97', 'Modelo': '#007a71', 'Baseline': '#ba650f'}


def visible_frames(history, daily, events, stage, context, full_history=False):
    history, daily, events = history.copy(), daily.copy(), events.copy()
    for frame in (history, daily, events):
        frame['date'] = pd.to_datetime(frame['date'])
    if stage == 'Historia previa':
        limit = daily.date.min()
        prior=history[history.date < limit]
        return (prior if full_history else prior.groupby('target', group_keys=False).tail(context)), daily.iloc[:0], events.iloc[:0]
    if stage == 'Tres folds':
        daily = daily[daily.fold.isin(FOLDS[:3])]
    elif stage != 'Todos':
        daily = daily[daily.fold == stage]
    if daily.empty:
        return history.iloc[:0], daily, events.iloc[:0]
    first, last = daily.date.min(), daily.date.max()
    prior = history[history.date < first].groupby('target', group_keys=False).tail(context)
    start = history.date.min() if full_history else (prior.date.min() if len(prior) else first)
    history = history[history.date.between(start, last)]
    events = events[events.date.between(first, last) & events.fold.isin(daily.fold.unique())]
    return history, daily, events


def alert_figure(history, daily, events, families, bands, *, scale='Comprimida · admite negativos', detail=False, mad=False, window=20, multiplier=2.0):
    if 'hist_lower' not in history or 'hist_upper' not in history:
        history = observed_bands(history, method='mad' if mad else 'percentiles',
                                 window=window, multiplier=multiplier)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.43, .43, .14],
                        vertical_spacing=.065, subplot_titles=['Saldo', 'Variación', 'Timeline'])
    for row, target in [(1, 'saldo'), (2, 'variacion')]:
        h = history[history.target == target].sort_values('date')
        d = daily[daily.target == target].sort_values('date')
        observed = pd.to_numeric(h.observed, errors='coerce').dropna().to_numpy()
        amplitude = max(float(np.quantile(np.abs(observed), .75)), 1.) if len(observed) else 1.
        def transform(values):
            values = np.asarray(values, dtype=float)
            return np.arcsinh(values / amplitude) if scale.startswith('Comprimida') else values
        sources = [('Observado', 'hist', h)] + [(family, prefix, g) for family, prefix in [('Modelo','model'),('Baseline','baseline')] for _,g in d.groupby('fold',sort=False)]
        legends = set()
        for family, prefix, frame in sources:
            if family not in families or frame.empty:
                continue
            color = COLORS[family]
            if isinstance(bands, bool):
                show_band = bands
            else:
                show_band = family in bands
            lower, upper = ('hist_lower', 'hist_upper') if family == 'Observado' else (prefix+'_q025', prefix+'_q975')
            if show_band and lower in frame and upper in frame:
                fill = 'rgba('+','.join(str(int(color[i:i+2],16)) for i in (1,3,5))+',.12)'
                fig.add_trace(go.Scatter(x=frame.date,y=transform(frame[lower]),line={'width':0},showlegend=False,hoverinfo='skip',connectgaps=False),row=row,col=1)
                fig.add_trace(go.Scatter(x=frame.date,y=transform(frame[upper]),line={'width':0},fill='tonexty',fillcolor=fill,showlegend=False,hoverinfo='skip',connectgaps=False),row=row,col=1)
            curves = [(prefix+'_q50','Puntual' if mad and family!='Observado' else 'Q50')]
            if detail:
                curves = [(lower,'Inferior' if mad and family!='Observado' else 'Q2.5'),
                          (prefix+'_q50','Puntual' if mad and family!='Observado' else 'Q50'),
                          (upper,'Superior' if mad and family!='Observado' else 'Q97.5')]
            if family == 'Observado':
                curves = ([(lower, 'Inferior'), (upper, 'Superior')] if detail else [])
                curves.append(('observed','Real'))
            for column, label in curves:
                if column not in frame or (family == 'Observado' and label != 'Real' and not detail):
                    continue
                name = family+' · '+label
                fig.add_trace(go.Scatter(x=frame.date,y=transform(frame[column]),customdata=pd.to_numeric(frame[column],errors='coerce'),
                    name=name,legendgroup=name,showlegend=row==1 and name not in legends,
                    line={'color':color,'width':2 if label=='Real' else 1.3,'dash':'solid' if label=='Real' else {'Q2.5':'dot','Q50':'dash','Q97.5':'dot','Inferior':'dot','Puntual':'dash','Superior':'dot'}[label]},
                    connectgaps=False,hovertemplate='%{x}<br>'+name+' %{customdata:,.2f}<extra></extra>'),row=row,col=1)
                legends.add(name)
        e = events[events.target == target]
        if len(e):
            alerts = e[e.has_alert == True]
            for direction, symbol in [('INFERIOR','triangle-down'),('SUPERIOR','triangle-up'),('OTRA','square')]:
                reasons = alerts.reasons.fillna('')
                mask = ~reasons.str.contains('INFERIOR|SUPERIOR') if direction=='OTRA' else reasons.str.contains(direction)
                selected = alerts[mask]
                if selected.empty:
                    continue
                labels = selected.reasons.fillna('')+' · '+selected.severity.fillna('')
                fig.add_trace(go.Scatter(x=selected.date,y=transform(selected.observed),customdata=selected.observed,
                    text=labels,mode='markers',name='Alertas · '+target,showlegend=False,
                    marker={'symbol':symbol,'size':9,'color':[SEVERITY_COLORS.get(v,'#607d8b') for v in selected.severity]},
                    hovertemplate='%{x}<br>%{text}<br>Real %{customdata:,.2f}<extra></extra>'),row=row,col=1)
            if target=='saldo':
                overdraft=e[e.overdraft == True]
                fig.add_trace(go.Scatter(x=overdraft.date,y=transform(overdraft.observed),customdata=overdraft.observed,
                    mode='markers',name='◆ Sobregiro',marker={'color':'#8739b5','symbol':'diamond-open','size':14},
                    hovertemplate='%{x}<br>Sobregiro %{customdata:,.2f}<extra></extra>'),row=row,col=1)
            points=e[(e.has_alert == True) | (e.overdraft == True)]
            labels=points.reasons.fillna('')+' · '+points.severity.fillna('')
            fig.add_trace(go.Scatter(x=points.date,y=[0]*len(points),mode='markers',name='Timeline · '+target,
                text=labels,marker={'color':[SEVERITY_COLORS.get(v,'#607d8b') if target=='saldo' else '#15202b' for v in points.severity],
                'symbol':'circle' if target=='saldo' else 'circle-open','size':9 if target=='saldo' else 17},
                hovertemplate='%{x}<br>'+target+' · %{text}<extra></extra>'),row=3,col=1)
        if scale=='Acercar al observado' and len(observed):
            low, high = float(observed.min()), float(observed.max())
            margin=max((high-low)*.15, abs(high)*.02, 1.)
            fig.update_yaxes(range=[low-margin, high+margin],row=row,col=1)
        fig.update_yaxes(title_text='Importe ($)', tickprefix='$ ', row=row,col=1)
        if scale.startswith('Comprimida'):
            ys=np.concatenate([np.asarray(t.y,dtype=float) for t in fig.data if t.yaxis==('y' if row==1 else 'y2') and t.y is not None]) if fig.data else np.array([0.])
            ys=ys[np.isfinite(ys)]
            if len(ys):
                ticks=np.linspace(min(ys.min(),0.),max(ys.max(),0.),7)
                fig.update_yaxes(tickmode='array',tickvals=ticks,ticktext=['$ '+format(v,',.0f') for v in np.sinh(ticks)*amplitude],row=row,col=1)
    for fold, group in daily.groupby('fold'):
        first=pd.to_datetime(group.date).min()
        fig.add_vline(x=first,line_dash='dot',line_color='#b4c4d3',row='all',col=1)
        fig.add_annotation(x=first,y=1.09 if daily.fold.nunique()==1 else 1.04,xref='x',yref='paper',text=fold,showarrow=False,yanchor='bottom')
    fig.update_yaxes(range=[-1,1],showticklabels=False,showgrid=False,zeroline=True,row=3,col=1)
    fig.update_xaxes(title_text='Fecha',row=3,col=1)
    # The timeline may have no events. Its empty numeric autorange must never
    # determine the shared date range of the observed and forecast panels.
    dates=pd.concat([history['date'],daily['date']],ignore_index=True)
    dates=pd.to_datetime(dates,errors='coerce').dropna()
    bounds=[dates.min(),dates.max()] if len(dates) else None
    fig.update_xaxes(type='date',range=bounds,matches='x3',showspikes=True,spikemode='across',spikesnap='cursor',gridcolor='#eef2f6')
    fig.update_layout(template='plotly_white',height=720,hovermode='x unified',margin={'t':60,'l':80,'r':20,'b':95},
                      legend={'orientation':'h','y':-.14},uirevision='c21-'+scale)
    return fig


def render_alerts(repo, data, paged, filters):
    folds = getattr(repo, 'display_folds', FOLDS)
    band_method=getattr(repo,'alert_method','MAD publicado')
    ewma=band_method=='EWMA experimental'
    percentiles=band_method=='Percentiles publicados'
    method_label='EWMA' if ewma else ('Percentiles' if percentiles else 'MAD')
    scope=getattr(repo,'ewma_scope',{})
    mac_ewma=ewma and bool(scope.get('mac_rules'))
    st.caption('Método activo: '+method_label+' · Motor de alertamientos MAC 2.')
    if mac_ewma:
        with st.expander('Procedencia de bandas y alertamientos EWMA'):
            st.caption('Reglas MAC 2 sobre bandas guardadas: severidades, confirmación saldo/variación y sobregiros. El ancho conserva su procedencia experimental; no implica cobertura predictiva validada.')
            st.caption(f'Filas evaluadas con observado y FX: {int(scope.get("evaluated_rows",0)):,}. Pendientes por falta de FX oficial: {int(scope.get("missing_fx_rows",0)):,}. Pendientes de observado futuro: {int(scope.get("pending_future_rows",0)):,}. Alcance total de la publicación, antes de filtros.')
    elif ewma:st.caption('Cruces EWMA SIN_GRADUAR; evaluación MAC aún pendiente para esta publicación.')
    a,b,c = st.columns(3)
    origin=a.selectbox('Origen del pronóstico',['Winner','Baseline'])
    if repo.mac2_events and not ewma:
        st.caption('Motor de reglas: MAC 2 / Engine 3 · Intervalo: '+method_label+'.')
    block=b.selectbox('Tramo del conteo',['Todos']+(['Tres folds'] if all(x in folds for x in ['F1','F2','F3']) else [])+folds)
    objective=c.selectbox('Objetivo de la alerta',['Cualquiera de los dos','saldo','variacion','Ambos el mismo día'])
    a,b = st.columns(2)
    severity=a.selectbox('Severidad',['Todas','SIN_GRADUAR'] if ewma and not mac_ewma else ['Todas',*GRADES,'SIN_GRADUAR'])
    cause=b.selectbox('Causa',['Todas','Alertamiento'] if ewma and not mac_ewma else ['Todas','Alertamiento','Sobregiro'])
    args=dict(filters=filters,source=origin,include_rules=True,fold=block if block in folds else None,
              target=None if objective=='Cualquiera de los dos' else objective,
              severity=None if severity=='Todas' else severity,cause=None if cause=='Todas' else cause)
    sql=repo.events(**args)
    if block=='Tres folds':
        sql='SELECT * FROM ('+sql+") e WHERE fold IN ('F1','F2','F3')"
    dates=data('SELECT DISTINCT date FROM ('+sql+') e ORDER BY date')
    date=st.selectbox('Fecha del conteo',['Todas',*dates.date.astype(str).tolist()])
    if date!='Todas':
        sql='SELECT * FROM ('+sql+') e WHERE date=DATE '+literal(date)
    condition='has_alert' if ewma and not mac_ewma else "has_alert AND severity IN ('MUY BAJO','BAJO','MEDIO','ALTO')"
    counts=data("SELECT count(DISTINCT CASE WHEN "+condition+" THEN account_id END) AS alert_accounts,count(DISTINCT CASE WHEN overdraft THEN account_id END) AS overdraft_accounts,count(observed) AS observed_rows,count(*) AS total_rows FROM ("+sql+') e').iloc[0]
    a,b=st.columns(2)
    pending=bool(counts.total_rows and not counts.observed_rows)
    a.metric('Cuentas con cruce EWMA' if ewma and not mac_ewma else 'Cuentas con alerta por severidad','Pendiente de observado' if pending else int(counts.alert_accounts))
    b.metric('◆ Cuentas con sobregiro','Pendiente de observado' if pending else ('No evaluado' if ewma and not mac_ewma else int(counts.overdraft_accounts)))
    st.caption('Conteos de cruces EWMA guardados; sin severidad MAC.' if ewma and not mac_ewma else 'Conteos de decisiones MAC guardadas para el método seleccionado. Los cierres sin observado o sin FX oficial no se consideran evaluados.')
    ranks="CASE WHEN has_alert THEN CASE severity WHEN 'MUY BAJO' THEN 1 WHEN 'BAJO' THEN 2 WHEN 'MEDIO' THEN 3 WHEN 'ALTO' THEN 4 ELSE 0 END ELSE 0 END"
    if ewma and not mac_ewma:ranks='CASE WHEN has_alert THEN 1 ELSE 0 END'
    grades=data('SELECT severity_rank,count(*) AS accounts FROM (SELECT account_id,max('+ranks+') AS severity_rank FROM ('+sql+') e GROUP BY account_id) g WHERE severity_rank>0 GROUP BY severity_rank ORDER BY severity_rank')
    names=['SIN_GRADUAR' if ewma and not mac_ewma else GRADES[int(value)-1] for value in grades.severity_rank]
    fig=go.Figure(go.Bar(x=names,y=grades.accounts,marker_color=[SEVERITY_COLORS.get(v,'#607d8b') for v in names],text=grades.accounts,textposition='outside'))
    fig.update_layout(template='plotly_white',height=230,margin={'t':20,'b':35},yaxis_title='Cuentas contables')
    st.plotly_chart(fig,use_container_width=True)
    only=st.checkbox('Explorar sólo cuentas con alertas en estos filtros',False)
    accounts_sql='SELECT account_id,currency,budget,taxonomy,max(CASE WHEN has_alert THEN 1 ELSE 0 END) AS has_alert,max(CASE WHEN overdraft THEN 1 ELSE 0 END) AS overdraft FROM ('+sql+') e'+(' WHERE has_alert OR overdraft' if only else '')+' GROUP BY account_id,currency,budget,taxonomy ORDER BY account_id'
    def decorate_accounts(frame):
        import base64
        from .account_previews import spark
        ids=','.join(literal(x) for x in frame.account_id)
        history_preview=data('SELECT account_id,date,target,observed FROM '+repo.table('history')+' WHERE '+repo.where()+' AND account_id IN ('+ids+') ORDER BY account_id,date,target')
        marked=data('SELECT account_id,date,target,has_alert,overdraft FROM ('+sql+') e WHERE account_id IN ('+ids+')')
        for target,label,color in [('saldo','Saldo','#1464a5'),('variacion','Variación','#02a5a5')]:
            pictures={}
            for account_id in frame.account_id:
                g=history_preview[(history_preview.account_id==account_id)&(history_preview.target==target)].drop_duplicates('date').sort_values('date')
                e=marked[(marked.account_id==account_id)&(marked.target==target)&(marked.has_alert|marked.overdraft)]
                pic=spark(g.date.tolist(),g.observed.to_numpy(),set(e.date),color,target)
                pictures[account_id]='data:image/png;base64,'+base64.b64encode(pic).decode()
            frame[label]=frame.account_id.map(pictures)
        return frame
    with st.expander('Cuentas del universo filtrado',expanded=True):
        accounts=paged(accounts_sql,'alerts',decorate=decorate_accounts)
        st.caption('Filas y miniaturas · historia completa. Azul: saldo; turquesa: variación. Punto rojo: evento de saldo; aro negro: evento de variación. Los marcadores responden al origen, tramo, objetivo, severidad, causa y fecha del conteo.')
    if accounts.empty:
        st.info('Sin cuentas para los filtros seleccionados.')
        return
    if st.session_state.get('alerts_account') not in accounts.account_id.tolist():st.session_state['alerts_account']=accounts.account_id.iloc[0]
    account=st.selectbox('Cuenta de la página',accounts.account_id.tolist(),key='alerts_account')
    history=data(repo.history(account))
    daily=data(repo.daily(account))
    # El tramo del gráfico es independiente del tramo utilizado por los conteos.
    event_args={**args,'fold':None,'account':account}
    events=data(repo.events(**event_args))
    st.subheader('Detalle de la cuenta · '+account)
    routing=daily[['target','fold','candidate','input']].drop_duplicates()
    final=routing[routing.fold=='FUTURO']
    if repo.mac2_events:
        st.caption(('EWMA guardado · límites centrados en el puntual actual.' if ewma else 'MAC 2 · cada tramo muestra sus bandas '+method_label+' publicadas. Los marcadores del saldo y la variación confirmados comparten la severidad del saldo que emite Engine 3.'))
    elif final.empty:
        st.warning('No se publicó la asignación final de esta serie. No se mostrará una composición como ganador.')
        daily=daily.iloc[:0]
    else:
        winners=final.drop_duplicates('target').set_index('target')['candidate'].to_dict()
        missing=routing.loc[routing.candidate!=routing.target.map(winners),'fold'].unique().tolist()
        st.success(' · '.join(str(t)+': '+str(c) for t,c in winners.items()))
        daily=daily.copy()
        daily.loc[daily.candidate!=daily.target.map(winners),['model_q025','model_q50','model_q975']]=np.nan
        if missing:st.info('Sin curva histórica publicada del ganador en '+', '.join(missing)+'. Se conserva Baseline y Observado; no se reconstruye el pasado con pesos finales.')
    with st.expander('Modelo asignado y procedencia'):
        if not final.empty:
            st.dataframe(final[['target','candidate','input']].drop_duplicates().rename(columns={'candidate':'Winner de la serie','input':'Input'}),hide_index=True,use_container_width=True)
            st.caption('Asignación final usada para esta serie. Los tramos históricos disponibles se indican arriba.')
        else:st.info('Sin ganador final publicado.')
    a,b=st.columns(2)
    stage=a.selectbox('Tramo visible en la gráfica',['Todos']+(['Tres folds'] if all(x in folds for x in ['F1','F2','F3']) else [])+['Historia previa',*folds])
    final_only=folds==['FUTURO']
    context=int(b.number_input('Cierres en train',min_value=0,max_value=501,value=90 if final_only else 20,step=5,
        key='train_context_final_native' if final_only else 'train_context_backtest_native',disabled=st.session_state.get('alerts_full_history_v2',False)))
    full_history=st.checkbox('Ver toda la historia observada',value=False,key='alerts_full_history_v2')
    if full_history:st.caption('Historia completa activa: desmarca esta opción para aplicar Cierres en train.')
    st.caption('Cierres en train controla cuánta historia de entrenamiento se muestra antes del tramo seleccionado. F1, F2, F3 y Horizonte conservan sus cierres publicados. Con historia completa se muestra todo el train disponible. Este control no modifica el entrenamiento.')
    a,b=st.columns(2)
    preset=a.radio('Detalle',['Lectura rápida','Detalle 3 × 3'],index=1,horizontal=True)
    scale=b.radio('Escala',['Lineal','Comprimida · admite negativos','Acercar al observado'],index=1)
    if 'alerts_native_layout_restored' not in st.session_state:
        st.session_state['c21_family_buttons']=['Observado','Winner']
        st.session_state['c21_band_buttons']=['Observado','Winner']
        st.session_state['alerts_native_layout_restored']=True
    families=st.pills('Familias visibles',['Baseline','Winner','Observado'],selection_mode='multi',default=['Observado','Winner'],key='c21_family_buttons')
    families=['Modelo' if v=='Winner' else v for v in families]
    bands=st.pills('Bandas de referencia' if repo.mac2_events else 'Bandas Q2.5–Q97.5',['Baseline','Winner','Observado'],selection_mode='multi',default=['Observado','Winner'],key='c21_band_buttons')
    bands=['Modelo' if v=='Winner' else v for v in bands]
    interval = getattr(repo, 'reference_interval', {})
    if not ewma:
        history = observed_bands(history, method='percentiles' if percentiles else ('mad' if repo.mac2_events else 'percentiles'),
                                 window=interval.get('window',20), multiplier=interval.get('multiplier',2.0))
    else:
        st.caption('EWMA leído del postproceso: límites del observado y de ambos pronósticos, cruces y procedencia. No se recalcula al navegar.')
    h,d,e=visible_frames(history,daily,events,stage,context,full_history=full_history)
    if not h.empty:
        st.caption(f'Historia visible: {pd.to_datetime(h.date).min():%d/%m/%Y} a {pd.to_datetime(h.date).max():%d/%m/%Y}. '+('Corrida final: observado en train y Winner en Horizonte; sin evaluación histórica F1–F3.' if final_only else 'Winner se muestra únicamente en las fechas con pronósticos guardados.'))
    if band_method!='EWMA experimental':
        st.caption('Alertamientos · '+origin+' · Observado muestra la banda histórica del método de la publicación; coincide con Historia y budgets usando la misma ventana. Winner y Baseline conservan sus bandas publicadas. Estas bandas no acreditan cobertura predictiva. Ambos ejes monetarios muestran $; la compresión cambia el espaciado, no los montos.' + ('' if repo.mac2_events else ' Winner usa sólo el candidato final por serie.'))
    if h.empty and d.empty:
        st.info('Sin observaciones para el tramo seleccionado.')
        return
    st.plotly_chart(alert_figure(h,d,e,families,bands,scale=scale,detail=preset=='Detalle 3 × 3',mad=repo.mac2_events),use_container_width=True,
                    config={'toImageButtonOptions':{'height':720,'scale':1}})
    st.caption('Timeline · Punto para saldo, aro para variación y ambos superpuestos cuando coinciden. El rombo morado marca sobregiro. Los marcadores se anclan al importe observado de su fecha.')
    a,b=st.columns(2)
    for target,column in [('saldo',a),('variacion',b)]:
        observed=d[(d.target==target) & d.observed.notna()].sort_values('date')
        active=set(pd.to_datetime(e[(e.target==target) & e.has_alert & (e.severity.isin(GRADES) if band_method!='EWMA experimental' else True)].date))
        streak=0
        for current in reversed(pd.to_datetime(observed.date).tolist()):
            if current not in active:break
            streak+=1
        column.metric('Racha actual · '+target,str(streak)+' cierres')
    with st.expander('Fechas y motivos'):
        st.dataframe(e,hide_index=True,use_container_width=True)
    with st.expander('Valores de las curvas'):
        st.dataframe(d,hide_index=True,use_container_width=True)
    st.download_button('Descargar eventos de la cuenta',e.to_csv(index=False),file_name='eventos_'+account+'.csv')

    with st.expander('Salidas MAC · descarga por cuenta'):
        st.caption('Engine 2: proyecciones y métricas en layout MAC. Engine 3: validación y alertamiento en layout MAC. La descarga conserva las columnas publicadas y su procedencia; los archivos publicados pueden contener asignaciones históricas por fold.')
        for engine in ['engine2','engine3']:
            if st.button('Preparar '+engine.upper()+' de esta cuenta',key='prepare_'+engine):
                from .schemas import ENGINE2_COLUMNS
                from .mac_rules_reference import OFFICIAL_COLUMNS
                names=ENGINE2_COLUMNS if engine=='engine2' else OFFICIAL_COLUMNS
                export=data('SELECT '+','.join(names)+' FROM '+repo.table(engine)+' WHERE '+repo.where(['cross_key_id='+literal(account)]))
                st.download_button('Descargar '+engine.upper()+' CSV',export.to_csv(index=False),file_name=engine+'_'+account+'.csv',key='download_'+engine)
