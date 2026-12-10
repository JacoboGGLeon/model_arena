"""Descriptive bands for the observed account history in Athena."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .observed_quantiles import trailing_quantiles
from .historical_bands import MAD_SCALE, observed_bands

VIEWS = ('Percentiles', 'MAD', 'Superposición')
WINDOW = 20
CONTEXT = 60
MAD_MULTIPLIER = 2
FOLDS = ('F1', 'F2', 'F3')
OBSERVED_COLOR = '#16395a'
METHODS = {
    'pct': ('Percentiles Q2.5–Q97.5', '#8b579e', 'rgba(139,87,158,.22)'),
    'mad': ('Envolvente MAD', '#5495bc', 'rgba(84,149,188,.24)'),
}


def intervals(history, window=WINDOW, *, multiplier=MAD_MULTIPLIER, target='saldo'):
    frame = history.loc[history['target'].eq(target), ['date', 'observed']].copy()
    frame['date'] = pd.to_datetime(frame['date'], errors='coerce').dt.normalize()
    frame['observed'] = pd.to_numeric(frame['observed'], errors='coerce').replace(
        [np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=['date']).sort_values('date').drop_duplicates('date')
    observed = frame['observed'].to_numpy(dtype=float)
    frame[['pct_low', 'pct_mid', 'pct_high']] = trailing_quantiles(observed, window)
    shared = observed_bands(history, method='mad', window=window, multiplier=multiplier)
    shared = shared[shared.target.eq(target)].set_index('date')
    frame['mad_low'] = frame['date'].map(shared.hist_lower)
    frame['mad_high'] = frame['date'].map(shared.hist_upper)
    frame['overlap_low'] = frame[['pct_low', 'mad_low']].max(axis=1, skipna=False)
    frame['overlap_high'] = frame[['pct_high', 'mad_high']].min(axis=1, skipna=False)
    frame.loc[frame['overlap_low'] > frame['overlap_high'], ['overlap_low', 'overlap_high']] = np.nan
    return frame.set_index('date')


def fold_points(daily, target='saldo'):
    """Read the first published date and saldo Q50 of each available fold."""
    if daily.empty:
        return pd.DataFrame()
    points = daily.loc[daily['fold'].isin(FOLDS) & daily['target'].eq(target)].copy()
    points['date'] = pd.to_datetime(points['date'], errors='coerce').dt.normalize()
    points = points.dropna(subset=['date']).sort_values(['date', 'origin', 'candidate'])
    points = points.drop_duplicates('fold').set_index('date')
    points['model_q50'] = pd.to_numeric(points['model_q50'], errors='coerce').replace(
        [np.inf, -np.inf], np.nan)
    return points


def _area(fig, x, lower, upper, name, color, outline):
    lower, upper = np.asarray(lower), np.asarray(upper)
    valid = np.isfinite(lower) & np.isfinite(upper)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    dates, bounds = [], []
    for start, end in zip(edges[::2], edges[1::2]):
        dates.extend([*x[start:end], *x[start:end][::-1], None])
        bounds.extend([*upper[start:end], *lower[start:end][::-1], None])
    if dates:
        fig.add_scatter(x=dates, y=bounds, mode='lines', fill='toself',
                        fillcolor=color, line=dict(color=outline, width=1),
                        name=name, hoverinfo='skip')


def history_bands_figure(frame, points, view, *, full_history=False, show_estimates=False):
    if view not in VIEWS:
        raise ValueError(f'Vista de historia no reconocida: {view}')
    fig = go.Figure()
    x = frame.index
    methods = ('pct', 'mad') if view == 'Superposición' else (('pct',) if view == 'Percentiles' else ('mad',))
    for prefix in methods:
        label, outline, color = METHODS[prefix]
        _area(fig, x, frame[f'{prefix}_low'], frame[f'{prefix}_high'], label, color, outline)
    if view == 'Superposición':
        _area(fig, x, frame['overlap_low'], frame['overlap_high'], 'Intersección',
              'rgba(9,120,111,.74)', '#087a78')
    if view == 'Percentiles':
        fig.add_scatter(x=x, y=frame['pct_mid'], name='Q50 móvil histórico', mode='lines',
                        line=dict(color=METHODS['pct'][1], dash='dash', width=2),
                        connectgaps=False,
                        hovertemplate='%{y:,.2f}<extra>Q50 móvil histórico</extra>')
    fig.add_scatter(x=x, y=frame['observed'], name='Saldo observado', mode='lines',
                    line=dict(color=OBSERVED_COLOR, width=3), connectgaps=False,
                    hovertemplate='%{x|%d/%m/%Y}<br>%{y:,.2f}<extra>Saldo observado</extra>')
    shown_start = x.min()
    estimates = pd.DataFrame()
    if not points.empty:
        for date, fold in points['fold'].items():
            fig.add_vline(x=date.isoformat(), line_dash='dot', line_color='#526b83')
            fig.add_annotation(x=date.isoformat(), y=1, yref='paper', yanchor='bottom',
                               text=f'{fold} · {date:%d/%m}', showarrow=False)
        if show_estimates:
            estimates = points.dropna(subset=['model_q50'])
        if not estimates.empty:
            fig.add_scatter(x=estimates.index, y=estimates['model_q50'], mode='markers',
                            name='Puntual publicado por fold',
                            customdata=estimates[['fold', 'candidate']].to_numpy(),
                            marker=dict(symbol='diamond', size=11, color='#334e68',
                                        line=dict(color='white', width=1)),
                            hovertemplate=('%{x|%d/%m/%Y} · %{customdata[0]}<br>Puntual: %{y:,.2f}'
                                           '<br>Modelo: %{customdata[1]}<extra></extra>'))
        if len(x) and not full_history:
            f1 = points.loc[points['fold'].eq('F1')]
            first_fold = f1.index.min() if not f1.empty else points.index.min()
            shown_start = x[max(0, x.searchsorted(first_fold) - CONTEXT)]
            fig.update_xaxes(range=[shown_start, max(x.max(), points.index.max())])
    values = frame.loc[shown_start:, ['observed', 'pct_low', 'pct_high', 'mad_low', 'mad_high']].to_numpy()
    if not estimates.empty:
        values = np.r_[values.ravel(), estimates['model_q50'].to_numpy()]
    finite = values[np.isfinite(values)]
    if finite.size:
        low, high = finite.min(), finite.max()
        pad = (high - low) * .06 or max(abs(low) * .04, 1.)
        fig.update_yaxes(range=[low - pad, high + pad])
    fig.update_layout(template='plotly_white', height=530, hovermode='closest',
                      margin=dict(l=65, r=30, t=42, b=70),
                      legend=dict(orientation='h', y=-.17),
                      xaxis_title='Corte contable', yaxis_title='Saldo en moneda de la cuenta')
    return fig


def connected_history_figure(history, daily, view, *, window=WINDOW, multiplier=MAD_MULTIPLIER,
                             full_history=False, show_estimates=False):
    """Share date navigation while retaining independent monetary axes."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12,
                        subplot_titles=['Historia de saldo', 'Historia de variación'])
    for row, target in enumerate(('saldo', 'variacion'), 1):
        frame = intervals(history, window, multiplier=multiplier, target=target)
        panel = history_bands_figure(frame, fold_points(daily, target), view,
                                    full_history=full_history, show_estimates=show_estimates)
        label = 'Saldo observado' if target == 'saldo' else 'Variación observada'
        for trace in panel.data:
            if trace.name == 'Saldo observado':
                trace.name = label
                trace.hovertemplate = '%{x|%d/%m/%Y}<br>%{y:,.2f}<extra>'+label+'</extra>'
            trace.legendgroup = trace.name if trace.name != label else 'Observado'
            trace.showlegend = row == 1
            fig.add_trace(trace, row=row, col=1)
        for shape in panel.layout.shapes:
            fig.add_vline(x=shape.x0, line_dash='dot', line_color='#526b83', row=row, col=1)
        for date, fold in fold_points(daily, target)['fold'].items() if not daily.empty else []:
            fig.add_annotation(x=date.isoformat(), y=1, xref='x' if row==1 else 'x2',
                               yref='y domain' if row==1 else 'y2 domain', text=fold,
                               showarrow=False, yanchor='bottom')
        fig.update_yaxes(range=panel.layout.yaxis.range, title_text='Importe ($)', row=row, col=1)
        fig.update_xaxes(range=panel.layout.xaxis.range, row=row, col=1)
    fig.update_layout(template='plotly_white', height=850, hovermode='x unified',
                      margin=dict(l=65,r=30,t=45,b=100),legend=dict(orientation='h',y=-.13))
    fig.update_xaxes(title_text='Corte contable', row=2, col=1)
    return fig


def ewma_reference(values, span=20, minimum=5):
    """Prior-only exponentially weighted mean and population dispersion."""
    if span<2 or minimum<2:
        raise ValueError('EWMA span and minimum must be at least two')
    series=pd.Series(np.asarray(values,dtype=float)).replace([np.inf,-np.inf],np.nan)
    weighted=series.ewm(span=span,adjust=False,min_periods=minimum,ignore_na=True)
    return pd.DataFrame(dict(center=weighted.mean().shift(1),
                             sigma=weighted.std(bias=True).shift(1)))


def ewma_history_figure(history,daily,span=20,multiplier=2.,full_history=False):
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.12,
                      subplot_titles=['Historia de saldo','Historia de variación'])
    all_dates=[]
    for row,target in enumerate(('saldo','variacion'),1):
        g=history[history.target.eq(target)].copy()
        g['date']=pd.to_datetime(g.date)
        g=g.sort_values('date').drop_duplicates('date')
        ref=ewma_reference(g.observed.to_numpy(),span)
        lo=ref.center-multiplier*ref.sigma
        hi=ref.center+multiplier*ref.sigma
        fig.add_trace(go.Scatter(x=g.date,y=lo,line=dict(width=0),showlegend=False,hoverinfo='skip',legendgroup='ewma'),row=row,col=1)
        fig.add_trace(go.Scatter(x=g.date,y=hi,line=dict(width=0),fill='tonexty',fillcolor='rgba(84,149,188,.24)',name=f'EWMA ±{multiplier:g}σ',legendgroup='ewma',showlegend=row==1),row=row,col=1)
        fig.add_trace(go.Scatter(x=g.date,y=ref.center,name='Media EWMA anterior',line=dict(color='#5495bc',dash='dash'),legendgroup='center',showlegend=row==1),row=row,col=1)
        fig.add_trace(go.Scatter(x=g.date,y=g.observed,name='Observado',line=dict(color=OBSERVED_COLOR,width=2),legendgroup='observed',showlegend=row==1),row=row,col=1)
        points=fold_points(daily,target)
        for date,fold in points['fold'].items() if not points.empty else []:
            fig.add_vline(x=date.isoformat(),line_dash='dot',line_color='#526b83',row=row,col=1)
            fig.add_annotation(x=date.isoformat(),y=1,xref='x' if row==1 else 'x2',
                yref='y domain' if row==1 else 'y2 domain',text=fold,showarrow=False,yanchor='bottom')
        shown_start=g.date.min()
        if not full_history and not points.empty and not g.empty:
            shown_start=g.date.iloc[max(0,g.date.searchsorted(points.index.min())-CONTEXT)]
        all_dates.extend(g.loc[g.date>=shown_start,'date'].tolist())
        fig.update_yaxes(title_text='Importe ($)',row=row,col=1)
    if all_dates:fig.update_xaxes(type='date',range=[min(all_dates),max(all_dates)])
    fig.update_xaxes(title_text='Corte contable',row=2,col=1)
    fig.update_layout(template='plotly_white',height=850,hovermode='x unified',legend=dict(orientation='h',y=-.13))
    return fig


def exponential_quantiles(values,span=20,minimum=5):
    """Prior-only weighted empirical inverse CDF; newest prior close has weight 1."""
    if span<2 or minimum<2:raise ValueError('Invalid exponential quantile parameters')
    values=np.asarray(values,dtype=float)
    out=np.full((len(values),3),np.nan)
    decay=1.-2./(span+1.)
    for i in range(minimum,len(values)):
        past=values[:i]
        finite=np.isfinite(past)
        if finite.sum()<minimum:continue
        weights=decay**np.arange(i-1,-1,-1,dtype=float)
        order=np.argsort(past[finite],kind='stable')
        ordered=past[finite][order]
        cdf=np.cumsum(weights[finite][order])
        cdf/=cdf[-1]
        out[i]=ordered[np.minimum(np.searchsorted(cdf,[.025,.5,.975]),len(ordered)-1)]
    return out


def all_history_envelopes(history,daily,methods,window=20,span=20,multiplier=2.,full_history=False,mad_multiplier=2.):
    """Overlay prior-reference methods with one observed trace per target."""
    from plotly.subplots import make_subplots
    from .historical_sigma import expanding_sigma
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.12,
                      subplot_titles=['Historia de saldo','Historia de variación'])
    colors={'Percentiles':('#8b579e','rgba(139,87,158,.14)'),
            'MAD':('#5495bc','rgba(84,149,188,.14)'),
            'Z-score dinámico':('#d18a20','rgba(209,138,32,.12)'),
            'EWMA causal':('#008579','rgba(0,133,121,.16)'),
            'Percentiles exponenciales':('#c44d7a','rgba(196,77,122,.16)')}
    dates=[]
    for row,target in enumerate(('saldo','variacion'),1):
        ref=intervals(history,window,multiplier=mad_multiplier,target=target)
        ewma=ewma_reference(ref.observed.to_numpy(),span)
        sigma=expanding_sigma(ref.observed.to_numpy())
        weighted=exponential_quantiles(ref.observed.to_numpy(),span) if 'Percentiles exponenciales' in methods else None
        for method in methods:
            color,fill=colors[method]
            if method in ('MAD','Percentiles'):
                prefix='mad' if method=='MAD' else 'pct'
                lower,upper=ref[prefix+'_low'],ref[prefix+'_high']
            elif method=='EWMA causal':
                lower,upper=ewma.center-multiplier*ewma.sigma,ewma.center+multiplier*ewma.sigma
            elif method=='Percentiles exponenciales':
                lower,upper=weighted[:,0],weighted[:,2]
            else:
                lower=sigma['sigma_center']-multiplier*sigma['sigma_std']
                upper=sigma['sigma_center']+multiplier*sigma['sigma_std']
            fig.add_trace(go.Scatter(x=ref.index,y=lower,name=method,legendgroup=method,line=dict(color=color,width=1),showlegend=False,hoverinfo='skip'),row=row,col=1)
            fig.add_trace(go.Scatter(x=ref.index,y=upper,name=method,legendgroup=method,line=dict(color=color,width=1),fill='tonexty',fillcolor=fill,showlegend=row==1),row=row,col=1)
            if method=='Percentiles exponenciales' and len(methods)==1:
                fig.add_trace(go.Scatter(x=ref.index,y=weighted[:,1],name='Q50 exponencial anterior',legendgroup=method,line=dict(color=color,dash='dash'),showlegend=row==1),row=row,col=1)
        fig.add_trace(go.Scatter(x=ref.index,y=ref.observed,name='Observado',legendgroup='observed',line=dict(color=OBSERVED_COLOR,width=2),showlegend=row==1),row=row,col=1)
        points=fold_points(daily,target)
        for date,fold in points['fold'].items() if not points.empty else []:
            fig.add_vline(x=date.isoformat(),line_dash='dot',line_color='#526b83',row=row,col=1)
            fig.add_annotation(x=date.isoformat(),y=1,xref='x' if row==1 else 'x2',yref='y domain' if row==1 else 'y2 domain',text=fold,showarrow=False,yanchor='bottom')
        start=ref.index.min()
        if not full_history and not points.empty and len(ref):start=ref.index[max(0,ref.index.searchsorted(points.index.min())-CONTEXT)]
        dates.extend(ref.index[ref.index>=start].tolist())
        fig.update_yaxes(title_text='Importe ($)',row=row,col=1)
    if dates:fig.update_xaxes(type='date',range=[min(dates),max(dates)])
    fig.update_xaxes(title_text='Corte contable',row=2,col=1)
    fig.update_layout(template='plotly_white',height=850,hovermode='x unified',legend=dict(orientation='h',y=-.13,groupclick='togglegroup'))
    return fig
