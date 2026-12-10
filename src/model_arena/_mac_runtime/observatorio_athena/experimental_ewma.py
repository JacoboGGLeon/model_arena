"""Read-only causal EWMA bands and exploratory crossing events."""
import numpy as np
import pandas as pd
from .history_bands import ewma_reference


def apply_ewma(history,daily,span=20,multiplier=2.,prefix='model'):
    h,d=history.copy(),daily.copy()
    h['date']=pd.to_datetime(h.date)
    d['date']=pd.to_datetime(d.date)
    d['origin']=pd.to_datetime(d.origin)
    d['observed']=pd.to_numeric(d.observed,errors='coerce').astype(float)
    d['ewma_width_source']='sin referencia suficiente'
    for target in ('saldo','variacion'):
        g=h[h.target.eq(target)].sort_values('date')
        ref=ewma_reference(g.observed.to_numpy(),span)
        h.loc[g.index,'hist_lower']=ref.center.to_numpy()-multiplier*ref.sigma.to_numpy()
        h.loc[g.index,'hist_upper']=ref.center.to_numpy()+multiplier*ref.sigma.to_numpy()
        # Reference errors of a causal EWMA mean, only as an explicit fallback.
        innovations=pd.Series(g.observed.to_numpy()-ref.center.to_numpy(),index=g.date)
        group=d[d.target.eq(target)].sort_values('date')
        for origin,block in group.groupby('origin'):
            earlier=group[group.date.le(origin)&group.observed.notna()]
            errors=(earlier.observed-earlier[prefix+'_q50']).dropna()
            source='errores previos de pronóstico; horizontes agrupados'
            if len(errors)<5:
                errors=innovations.loc[innovations.index<=origin].dropna()
                source='proxy histórico: errores de media EWMA; no calibrado al Winner'
            spread=errors.ewm(span=span,adjust=False,min_periods=5).std(bias=True).iloc[-1] if len(errors)>=5 else np.nan
            d.loc[block.index,prefix+'_q025']=block[prefix+'_q50']-multiplier*spread
            d.loc[block.index,prefix+'_q975']=block[prefix+'_q50']+multiplier*spread
            d.loc[block.index,'ewma_width_source']=source if np.isfinite(spread) else 'sin referencia suficiente'
    rows=[]
    for r in d.itertuples():
        observed=r.observed
        lower=getattr(r,prefix+'_q025');upper=getattr(r,prefix+'_q975')
        if not np.isfinite([observed,lower,upper]).all():continue
        low=observed<lower;high=observed>upper
        rows.append(dict(account_id=r.account_id,date=r.date,target=r.target,fold=r.fold,
                         observed=observed,lower=lower,upper=upper,has_alert=bool(low or high),
                         severity='SIN_GRADUAR' if low or high else 'OK',
                         reasons='EWMA · INFERIOR' if low else ('EWMA · SUPERIOR' if high else ''),
                         overdraft=False,source='EWMA experimental'))
    events=pd.DataFrame(rows,columns=['account_id','date','target','fold','observed','lower','upper','has_alert','severity','reasons','overdraft','source'])
    return h,d,events


def universe_events(history,daily,inventory,span=20,multiplier=2.):
    rows=[]
    identity=inventory.drop_duplicates('account_id').set_index('account_id')
    histories={account:group for account,group in history.groupby('account_id',sort=False)}
    for account,group in daily.groupby('account_id',sort=False):
        observed=histories[account]
        for source,prefix in [('Winner','model'),('Baseline','baseline')]:
            _,banded,events=apply_ewma(observed,group,span,multiplier,prefix)
            neutral=banded[['account_id','date','target','fold','observed']].copy()
            neutral=neutral.assign(lower=banded[prefix+'_q025'],upper=banded[prefix+'_q975'],has_alert=False,severity='NO_EVALUADO',reasons='Sin observado futuro',overdraft=False,source=source)
            events=pd.concat([events,neutral],ignore_index=True).drop_duplicates(['account_id','date','target','fold'])
            events['source']=source
            for name in ['currency','taxonomy','budget','cohort']:
                events[name]=identity.loc[account,name] if name in identity else None
            rows.append(events)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def render_universe(repo,data,filters):
    import base64
    import streamlit as st
    from .repository import predicates
    from .account_previews import spark
    from .alerts_view import visible_frames,alert_figure
    a,b=st.columns(2)
    span=int(a.number_input('Span EWMA para Alertamientos',min_value=2,value=20))
    width=float(b.number_input('Ancho EWMA · múltiplo de σ',min_value=.1,value=2.,step=.1))
    @st.cache_data(ttl=300,max_entries=8,show_spinner='Calculando universo EWMA…')
    def compute(run,pub,span,width,_data):
        h=_data('SELECT * FROM '+repo.table('history')+' WHERE '+repo.where())
        d=_data('SELECT * FROM '+repo.table('daily')+' WHERE '+repo.where())
        i=_data('SELECT * FROM '+repo.table('inventory')+' WHERE '+repo.where())
        return h,d,i,universe_events(h,d,i,span,width)
    history,daily,inventory,events=compute(repo.run_id,repo.publication_id,span,width,data)
    if events.empty:
        st.info('No hay cruces EWMA evaluables con esta publicación.')
        return
    events=events.copy()
    for field in ['currency','taxonomy','budget','cohort']:
        value=getattr(filters,field)
        if value is not None:events=events[events[field].eq(value)]
    if filters.search:events=events[events.account_id.str.contains(filters.search,case=False,regex=False)]
    st.warning('EWMA experimental: conteos, filtros, miniaturas y detalle usan un único universo de cruces. No son severidades MAC ni se evalúan sobregiros. El ancho usa errores previos del pronóstico o un proxy histórico identificado cuando faltan esos errores. Los entrenamientos y archivos publicados permanecen intactos.')
    a,b,c=st.columns(3)
    origin=a.selectbox('Origen del pronóstico',['Winner','Baseline'],key='ewma_origin')
    available=getattr(repo,'display_folds',['F1','F2','F3','FUTURO'])
    stage=b.selectbox('Tramo del conteo',['Todos']+(['Tres folds'] if all(x in available for x in ['F1','F2','F3']) else [])+available,key='ewma_count_stage')
    objective=c.selectbox('Objetivo de la alerta',['Cualquiera de los dos','saldo','variacion','Ambos el mismo día'],key='ewma_objective')
    a,b=st.columns(2)
    severity=a.selectbox('Severidad',['Todas','SIN_GRADUAR'],key='ewma_severity')
    cause=b.selectbox('Causa',['Todas','Alertamiento'],key='ewma_cause')
    universe=events[events.source.eq(origin)].copy()
    if not universe.observed.notna().any():
        st.info('Solo Horizonte: todavía no hay observados futuros para evaluar cruces. Se muestran las cuentas y sus bandas; el cero del conteo significa que aún no se evaluaron alertas.')
    selected=universe.copy()
    if stage in available:selected=selected[selected.fold.eq(stage)]
    if objective in ['saldo','variacion']:selected=selected[selected.target.eq(objective)]
    if severity=='SIN_GRADUAR' or cause=='Alertamiento':selected=selected[selected.has_alert]
    if objective=='Ambos el mismo día':
        both=selected[selected.has_alert].groupby(['account_id','date']).target.nunique()
        both=both[both.eq(2)].reset_index()[['account_id','date']]
        selected=selected.merge(both,on=['account_id','date'])
    date=st.selectbox('Fecha del conteo',['Todas',*sorted(pd.to_datetime(selected.date).dt.strftime('%Y-%m-%d').unique())],key='ewma_date')
    if date!='Todas':selected=selected[pd.to_datetime(selected.date).dt.strftime('%Y-%m-%d').eq(date)]
    a,b=st.columns(2)
    a.metric('Cuentas con cruce EWMA',selected.loc[selected.has_alert,'account_id'].nunique())
    b.metric('◆ Cuentas con sobregiro','No evaluado')
    st.bar_chart(pd.DataFrame({'Cuentas':[selected.loc[selected.has_alert,'account_id'].nunique()]},index=['SIN_GRADUAR']))
    only=st.checkbox('Explorar sólo cuentas con alertas en estos filtros',key='ewma_only')
    account_ids=selected.loc[selected.has_alert,'account_id'].unique() if only else selected.account_id.unique()
    accounts=inventory[inventory.account_id.isin(account_ids)].drop_duplicates('account_id').sort_values('account_id').copy()
    if accounts.empty:
        st.info('Sin cuentas para los filtros seleccionados.')
        return
    page=int(st.number_input('Página de cuentas EWMA',min_value=1,max_value=max(1,(len(accounts)+24)//25),value=1))
    accounts=accounts.iloc[(page-1)*25:page*25]
    for target,label,color in [('saldo','Saldo','#1464a5'),('variacion','Variación','#02a5a5')]:
        pics=[]
        for account in accounts.account_id:
            g=history[history.account_id.eq(account)&history.target.eq(target)].sort_values('date')
            markers=selected[selected.account_id.eq(account)&selected.target.eq(target)&selected.has_alert]
            pics.append('data:image/png;base64,'+base64.b64encode(spark(g.date.tolist(),g.observed.to_numpy(),set(markers.date),color,target)).decode())
        accounts[label]=pics
    grid=st.dataframe(accounts,hide_index=True,use_container_width=True,
        column_config={name:st.column_config.ImageColumn(name,width='medium') for name in ['Saldo','Variación']},
        row_height=52,selection_mode='single-row',on_select='rerun',key=f'ewma_accounts_{page}_{span}_{width}_{origin}_{stage}_{objective}_{severity}_{cause}_{date}_{only}')
    if grid.selection.rows:st.session_state['ewma_account']=accounts.account_id.iloc[grid.selection.rows[0]]
    if st.session_state.get('ewma_account') not in accounts.account_id.tolist():st.session_state['ewma_account']=accounts.account_id.iloc[0]
    account=st.selectbox('Cuenta de la página',accounts.account_id.tolist(),key='ewma_account')
    st.subheader('Detalle de la cuenta · '+account)
    st.caption('Los puntos de las miniaturas corresponden a los filtros del conteo. El tramo de la gráfica se elige por separado; sus eventos conservan objetivo, causa, severidad y fecha del conteo.')
    a,b=st.columns(2)
    visible=a.selectbox('Tramo visible en la gráfica',['Todos']+(['Tres folds'] if all(x in available for x in ['F1','F2','F3']) else [])+['Historia previa']+available,key='ewma_visible')
    context=int(b.number_input('Cierres en train',min_value=0,max_value=5000,value=90,key='ewma_context',disabled=st.session_state.get('ewma_full',False)))
    full=st.checkbox('Ver toda la historia observada',value=False,key='ewma_full')
    if full:st.caption('Historia completa activa: se muestran todos los cierres; desmarca para aplicar Cierres en train.')
    a,b=st.columns(2)
    detail=a.radio('Detalle',['Lectura rápida','Detalle 3 × 3'],horizontal=True,key='ewma_detail')
    scale=b.radio('Escala',['Lineal','Comprimida · admite negativos','Acercar al observado'],key='ewma_scale')
    families=st.pills('Familias visibles',['Observado','Winner','Baseline'],selection_mode='multi',default=['Observado','Winner'],key='ewma_families')
    bands=st.pills('Bandas visibles',['Observado','Winner','Baseline'],selection_mode='multi',default=['Observado','Winner'],key='ewma_bands')
    h=history[history.account_id.eq(account)]
    d=daily[daily.account_id.eq(account)]
    h,d,_=apply_ewma(h,d,span,width,'model')
    _,d,_=apply_ewma(history[history.account_id.eq(account)],d,span,width,'baseline')
    detail_events=universe[universe.account_id.eq(account)]
    if objective in ['saldo','variacion']:detail_events=detail_events[detail_events.target.eq(objective)]
    if severity=='SIN_GRADUAR' or cause=='Alertamiento':detail_events=detail_events[detail_events.has_alert]
    if objective=='Ambos el mismo día':
        pairs=detail_events[detail_events.has_alert].groupby('date').target.nunique()
        detail_events=detail_events[detail_events.date.isin(pairs[pairs.eq(2)].index)]
    if date!='Todas':detail_events=detail_events[pd.to_datetime(detail_events.date).dt.strftime('%Y-%m-%d').eq(date)]
    h,d,e=visible_frames(h,d,detail_events,visible,context,full)
    translate=lambda items:['Modelo' if x=='Winner' else x for x in items]
    st.plotly_chart(alert_figure(h,d,e,translate(families),translate(bands),scale=scale,detail=detail=='Detalle 3 × 3',mad=True),use_container_width=True)
    st.caption(f'Observados visibles: {len(h[h.target.eq("saldo")])} cierres de saldo. Cierres en train controla únicamente la historia previa al tramo seleccionado; no modifica el entrenamiento. Winner y Baseline se centran en su puntual actual.')
    with st.expander('Fechas, cruces y procedencia de las bandas'):
        st.dataframe(e,hide_index=True,use_container_width=True)
        st.dataframe(d,hide_index=True,use_container_width=True)
    st.download_button('Descargar cruces EWMA de los filtros',selected.to_csv(index=False),file_name='cruces_ewma.csv')
