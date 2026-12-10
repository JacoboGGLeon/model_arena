"""Read-only narrative dashboard; never changes the running experiment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="Model Arena · Evidencia del entrenamiento",layout="wide")
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/tft-x2-triplete-100"
from .experiment_console import ExperimentConfig, create_experiment, discover, launch, is_running
REFERENCE=ROOT/"runs/ada-0110-original-50/fast/point_forecasts.parquet"
STAGES=["F1","F2","F3","FUTURO"]
LABELS={"saldo":"Saldo","variacion":"Variación"}


def read_parquet(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except (OSError,ValueError):
        return pd.DataFrame()


def chart(frame,columns,title):
    fig=go.Figure()
    for col,label in columns.items():
        fig.add_scatter(x=frame.epoch,y=frame[col],name=label,mode="lines")
    fig.update_layout(title=title,height=260,template="plotly_white",margin=dict(t=45,b=30),
                      xaxis_title="Época",yaxis=dict(title="Pérdida",tickformat=".2e"))
    st.plotly_chart(fig,width="stretch")


def measures(d):
    d=d.sort_values(["account_id","fold","date"]).copy()
    if not d.empty and d.target.iloc[0]=="saldo":
        groups=d.groupby(["account_id","fold"])
        # Both adapters retain the first movement from the observed origin.
        # Recompute later steps identically instead of comparing adapter conventions.
        first=groups.cumcount().eq(0)
        for value,movement in [("forecast","predicted_movement"),("observed","observed_movement")]:
            step=groups[value].diff()
            d[movement]=step.where(~first,d[movement])
    error=d.forecast-d.observed
    keys=["account_id","fold"]
    sd=d.groupby(keys).agg(p=("forecast","std"),y=("observed","std"))
    ratio=sd.p/sd.y.where(sd.y>0)
    return dict(MAE=error.abs().mean(),Sesgo=error.mean(),
        Magnitud=(d.predicted_movement.abs()-d.observed_movement.abs()).abs().mean(),
        Dirección=(np.sign(d.predicted_movement)==np.sign(d.observed_movement)).mean(),
        Planos=(ratio.dropna()<.05).mean(),Dispersión=ratio.median())


@st.fragment(run_every="3s")
def live(run_path):
    RUN=Path(run_path)
    st.title("¿El TFT anticipa los movimientos de saldo y variación?")
    st.write("Probamos un modelo global con 100 cuentas, 20 cierres de contexto y calendario futuro. Buscamos que el puntual anticipe dirección y magnitud, sin aplanarse.")
    st.caption("Corrida actual: X2 · TFT compartido con dos salidas · Triplete · 75 épocas por ajuste. Este frontal solo lee resultados; no modifica el entrenamiento.")
    try:
        status=json.loads((RUN/"status.json").read_text())
        plan=json.loads((RUN/"plan.json").read_text())
    except (OSError,ValueError):
        st.info("Esperando una actualización del proceso…")
        return
    epochs_per_fit=int(plan.get('epochs',75))
    series=plan.get('series',len(plan.get('ids',[])))
    st.caption(f"{plan.get('input','X2')} · TFT compartido · {series} cuentas · Triplete · {epochs_per_fit} épocas por ajuste · Encoder {plan.get('encoder_depth',2)} × {plan.get('width',32)} · Head {plan.get('decoder_depth',2)} × {plan.get('width',32)}")
    learning=read_parquet(RUN/"learning.parquet")
    forecasts=read_parquet(RUN/"point_forecasts.parquet")
    if learning.empty:
        st.info("Preparando las primeras ventanas de entrenamiento…")
        return
    stderr=RUN/"stderr.log" if (RUN/"stderr.log").exists() else ROOT/"runs"/(RUN.name+".stderr.log")
    log=stderr.read_text(errors="replace") if stderr.exists() else ""
    failed=status.get('state')=='FAILED'
    interrupted=plan.get('trainer')=='joint_tft' and status.get('state') in ('TRAINING','STARTING','EVALUATING','INTERRUPTED') and not is_running(RUN)
    finished=status.get("state")=="COMPLETE"
    trained=(RUN/"model_FUTURO.pt").exists()
    stage=status.get("fold","F1")
    stage_name="Generación de resultados" if trained and not finished else ("Evaluación disponible" if finished else stage.replace("FUTURO","Ajuste final"))
    st.subheader("1. Dónde estamos")
    cols=st.columns(4)
    cols[0].metric("Proceso","Error detectado" if failed else ("Interrumpido" if interrupted else ("Completado" if finished else "En ejecución")))
    cols[1].metric("Etapa actual",stage_name)
    cols[2].metric("Época del ajuste",f"{status.get('epoch',0)} / {epochs_per_fit}")
    elapsed=status.get("elapsed_seconds",0)
    cols[3].metric("Tiempo registrado",f"{elapsed//60:.0f} min {elapsed%60:.0f} s")
    completed=sum(min(int(g.epoch.max()),epochs_per_fit) for _,g in learning.groupby("fold"))
    st.progress(completed/300,text=f"Entrenamiento: {completed} / 300 épocas")
    st.caption("El porcentaje cuenta épocas. Después se generan métricas y alertas; la conexión de esta nueva corrida a Fast es una etapa adicional.")
    rows=[dict(Etapa="Datos y calendario",Estado="Completado",Evidencia=f"{series} cuentas congeladas")]
    for s in STAGES:
        n=int(learning.loc[learning.fold.eq(s),"epoch"].max()) if learning.fold.eq(s).any() else 0
        saved=(RUN/f"model_{s}.pt").exists()
        rows.append(dict(Etapa=s.replace("FUTURO","Ajuste final"),Estado="Completado" if saved else ("En ejecución" if s==stage and not failed else "Pendiente"),Evidencia=f"{n}/75 épocas; "+("modelo guardado" if saved else "sin modelo final guardado")))
    for label,file in [("Métricas","mac2_metrics_by_account.parquet"),("Alertamientos MAC","engine3_mac2.parquet")]:
        exists=(RUN/file).exists()
        rows.append(dict(Etapa=label,Estado="Disponible" if exists else "Pendiente",Evidencia="Archivo guardado" if exists else "Se genera después del ajuste final"))
    rows.append(dict(Etapa="Revisión en Fast",Estado="Pendiente",Evidencia="Fast todavía muestra la corrida original de 50 cuentas"))
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    if failed:st.error("El registro contiene un error. Los últimos archivos guardados siguen disponibles; consulta los detalles al final.")
    if interrupted:st.info('El proceso ya no está activo. Actualiza la lista de corridas para reanudar desde el último checkpoint completo.')

    st.subheader("2. Qué está aprendiendo")
    selected=st.selectbox("Ajuste que quieres revisar",learning.fold.unique().tolist(),index=len(learning.fold.unique())-1)
    trace=learning[learning.fold.eq(selected)]
    st.write("Comparamos cada objetivo consigo mismo. Una pérdida menor en entrenamiento no demuestra todavía una mejora al pronosticar fechas posteriores.")
    for col,target in zip(st.columns(2),["saldo","variacion"]):
        with col:
            name=("fixed_" if "fixed_"+target in trace.columns else "train_")+target
            first,last=trace[name].iloc[0],trace[name].iloc[-1]
            change=100*(last/first-1) if first else np.nan
            st.markdown("**"+LABELS[target]+"**")
            st.metric("Pérdida actual",f"{last:.3e}",f"{change:+.1f} % frente a la primera época",delta_color="inverse")
            st.caption(f"Inicial: {first:.3e}. Ventanas sorteadas por época; las oscilaciones también reflejan cambios en la muestra.")
            chart(trace,{name:"Triplete de "+target},"Aprendizaje de "+target)
    ratio=trace.train_saldo.iloc[-1]/max(trace.train_variacion.iloc[-1],1e-30)
    st.warning(f"Equilibrio entre objetivos: la pérdida de saldo es {ratio:,.0f} veces la de variación en la última época mostrada. La señal conjunta del scheduler puede quedar dominada por saldo. Esta corrida conserva ese cálculo; no se ha corregido durante el entrenamiento.")
    st.caption("La corrida no guardó pérdidas separadas por objetivo sobre ventanas fijas. Por eso aquí mostramos las pérdidas sorteadas, sin presentarlas como validación.")
    with st.expander("Detalles del entrenamiento: ventanas fijas y learning rate"):
        st.write("La pérdida conjunta se mide sobre las mismas 512 ventanas de entrenamiento. El scheduler reduce la LR cuando esa señal deja de mejorar. No usa resultados futuros.")
        chart(trace,{"fixed_train":"Triplete conjunta"},"Referencia fija de entrenamiento")
        fig=go.Figure(go.Scatter(x=trace.epoch,y=trace.lr,mode="lines",name="Learning rate"))
        fig.update_layout(height=230,xaxis_title="Época",yaxis_title="Learning rate",yaxis_tickformat=".2e")
        st.plotly_chart(fig,width="stretch")

    st.subheader("3. ¿Realmente mejora el pronóstico?")
    if forecasts.empty:
        st.info("Pendiente de comprobar: todavía no hay un fold con pronósticos guardados.")
    else:
        evaluated=forecasts[forecasts.fold.ne("FUTURO") & forecasts.observed.notna() & forecasts.model.ne("persistencia")].copy()
        if evaluated.empty:
            st.info("Pendiente de comprobar: no hay observados disponibles para evaluar.")
        else:
            folds=sorted(evaluated.fold.unique())
            st.write("Ya podemos revisar "+", ".join(folds)+". Cada pronóstico se emitió desde el corte anterior a sus observados. Estos cortes forman parte del desarrollo; no constituyen una prueba final independiente.")
            reference=read_parquet(REFERENCE)
            comparison=st.selectbox("Qué quieres evaluar",["Comparar con 0.1.10 original · cuentas comunes","Describir la corrida actual · 100 cuentas"])
            now=evaluated
            old=pd.DataFrame()
            if comparison.startswith("Comparar") and not reference.empty:
                reference=reference[reference.model.eq("original50")]
                keys=["account_id","date","target","fold"]
                shared=now[keys].merge(reference[keys],on=keys,validate="one_to_one")
                now=now.merge(shared,on=keys,validate="one_to_one")
                old=reference.merge(shared,on=keys,validate="one_to_one")
                st.caption(f"Comparación emparejada: {now.account_id.nunique()} cuentas, mismas fechas y folds. Cambiaron arquitectura, población y loss; no permite atribuir el resultado solo a Triplete.")
            currency=st.selectbox("Divisa de la evaluación",sorted(now.currency.unique()),index=sorted(now.currency.unique()).index("MXP") if "MXP" in now.currency.unique() else 0)
            now=now[now.currency.eq(currency)]
            old=old[old.currency.eq(currency)] if not old.empty else old
            st.caption("MAE, sesgo y error de magnitud están en moneda nativa. Las divisas se evalúan por separado. Persistencia se conserva como referencia en los archivos, no como solución.")
            for col,target in zip(st.columns(2),["saldo","variacion"]):
                with col:
                    st.markdown("**"+LABELS[target]+"**")
                    d=now[now.target.eq(target)]
                    if d.empty:
                        st.info("Sin observaciones en esta selección.")
                        continue
                    m=measures(d)
                    prev=measures(old[old.target.eq(target)]) if not old.empty else None
                    rows=[]
                    for key,label,percent in [("MAE","Error del puntual · menor es mejor",False),("Sesgo","Sesgo · más cerca de cero es mejor",False),("Magnitud","Error de magnitud · menor es mejor",False),("Dirección","Acierto de dirección · mayor es mejor",True),("Planos","Pronósticos planos · menor es mejor",True),("Dispersión","Dispersión pronóstico / observado",False)]:
                        fmt=lambda v:f"{v:.1%}" if percent else f"{v:,.3g}"
                        row={"Medida":label,"Actual":fmt(m[key])}
                        if prev is not None:row["Original 0.1.10"]=fmt(prev[key])
                        rows.append(row)
                    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
                    if prev:
                        if m["MAE"]<prev["MAE"] and m["Planos"]<prev["Planos"]:
                            st.success("En esta selección mejora el error del puntual y disminuye el aplanamiento. Revisa también dirección y magnitud.")
                        elif m["MAE"]>=prev["MAE"] and m["Planos"]>=prev["Planos"]:
                            st.warning("En esta selección no mejora el error del puntual ni disminuye el aplanamiento.")
                        else:
                            st.info("Resultado mixto: error del puntual y aplanamiento no mejoran a la vez.")
            st.caption("Plano: desviación del pronóstico inferior al 5 % de la observada en la misma cuenta y fold. Se excluyen de esa proporción los casos con dispersión observada nula. Dirección compara el signo del movimiento; incluye aciertos de movimiento cero. Las métricas de error son promedios por observación.")

    st.subheader("4. Verlo en las cuentas")
    if not forecasts.empty:
        account=st.selectbox("Cuenta para inspeccionar",sorted(forecasts.account_id.unique()))
        choices=[s for s in STAGES if s in forecasts.fold.unique()]
        fold=st.selectbox("Corte del pronóstico",choices)
        d=forecasts[forecasts.account_id.eq(account)&forecasts.fold.eq(fold)&forecasts.model.ne("persistencia")]
        fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=["Saldo","Variación"])
        for row,target in enumerate(["saldo","variacion"],1):
            g=d[d.target.eq(target)].sort_values("date")
            for field,label,color in [("observed","Observado","#235a97"),("forecast","TFT X2 · puntual","#008579")]:
                fig.add_trace(go.Scatter(x=g.date,y=g[field],name=label,legendgroup=field,showlegend=row==1,line=dict(color=color,dash="solid" if field=="observed" else "dash")),row=row,col=1)
            fig.update_yaxes(title_text="Importe en moneda nativa",row=row,col=1)
        fig.update_layout(height=570,hovermode="x unified",legend=dict(orientation="h"))
        st.plotly_chart(fig,width="stretch")
        st.caption("FUTURO todavía no tiene observados: su calidad no puede comprobarse aquí. Esta comparación prioriza el puntual; las bandas MAD de la corrida permanecen guardadas sin cambios.")
    st.link_button("Abrir Fast · elegir experimento / modelo","http://127.0.0.1:8510")
    st.caption("En Fast selecciona esta corrida para revisar sus cuentas, puntuales y bandas.")
    with st.expander("Configuración, últimas actualizaciones y errores"):
        st.json(plan)
        st.dataframe(learning.tail(12),hide_index=True,width="stretch")
        st.code(log[-6000:] or "Sin errores registrados")


def main(base=None):
    global ROOT,REFERENCE
    if base is not None:ROOT=Path(base).resolve()
    REFERENCE=ROOT/'runs/ada-0110-original-50/fast/point_forecasts.parquet'
    st.sidebar.title('Consola de experimentos')
    st.sidebar.caption('Detecta ejecuciones existentes. Abrir el monitor no inicia ni duplica un entrenamiento.')
    if st.sidebar.button('Actualizar lista y estado'):st.rerun()
    records=discover(ROOT)
    with st.sidebar.expander('Nuevo experimento',expanded=False):
        with st.form('new_experiment'):
            name=st.text_input('Nombre único','tft-x1-triplete-100')
            st.caption('Familia 03_encoder_decoder · TFT compartido · Saldo y variación · Triplete · Transformación original · Bandas MAD')
            inp=st.selectbox('Input',['X1','X2'])
            st.caption('X1: calendario pasado. X2: calendario futuro conocido.')
            series=st.number_input('Cuentas',min_value=1,max_value=100,value=100)
            epochs=st.number_input('Épocas por ajuste',min_value=1,max_value=1000,value=75)
            width=st.selectbox('Ancho',[32,64,128])
            depth=st.number_input('Capas del encoder',min_value=1,max_value=6,value=1)
            head=st.number_input('Capas del head',min_value=1,max_value=6,value=1)
            lr=st.number_input('LR inicial',min_value=.000001,max_value=.1,value=.001,format='%.6f')
            st.caption('GELU · plateau (factor 0.5, paciencia 5) · WD 0 · Sin LayerNorm · Dropout 0.1 · CUDA · 4096 ventanas/época')
            submit=st.form_submit_button('Crear e iniciar experimento')
        if submit:
            try:
                root=create_experiment(ROOT,name,ExperimentConfig(input=inp,series=int(series),epochs=int(epochs),width=width,encoder_depth=int(depth),decoder_depth=int(head),lr=lr))
                pid=launch(ROOT,root)
                st.session_state['selected_experiment']=root.name
                st.sidebar.success(f'Iniciado: {root.name} · PID {pid}')
                st.rerun()
            except Exception as exc:st.sidebar.error(str(exc))
    if not records:
        st.info('No hay experimentos detectados. Crea uno desde la barra lateral.')
        return
    names=[r['name'] for r in records]
    current=st.session_state.get('selected_experiment',names[0])
    if current not in names:current=names[0]
    selected=st.sidebar.selectbox('Corrida',names,index=names.index(current),key='run_choice')
    st.session_state['selected_experiment']=selected
    record=next(r for r in records if r['name']==selected)
    if record['plan'].get('trainer')=='ada_x3':
        from .ada_progress_app import render as render_ada
        render_ada(record['path'])
        return
    if record['plan'].get('trainer')=='backtest_x3':
        from .backtest_x3 import launch as launch_backtest
        from .backtest_x3_ui import render as render_backtest
        st.sidebar.write('Estado detectado: **'+record['state']+'**')
        if not record['running'] and record['state']!='COMPLETE':
            if st.sidebar.button('Iniciar / reanudar ajustes históricos'):
                launch_backtest(ROOT,record['path']);st.rerun()
        render_backtest(ROOT,record['path'])
        return
    if record['plan'].get('trainer')=='final_x3':
        from .final_x3 import launch as launch_final
        from .final_x3_ui import render as render_final
        st.sidebar.write('Estado detectado: **'+record['state']+'**')
        if not record['running'] and record['state']!='COMPLETE':
            if st.sidebar.button('Iniciar / reanudar ajustes finales'):
                launch_final(ROOT,record['path']);st.rerun()
        render_final(ROOT,record['path'])
        return
    st.sidebar.write('Estado detectado: **'+record['state']+'**')
    if record['registered']:
        if record['resumable']:
            st.sidebar.caption('Continuará desde la última época completa, con optimizador y scheduler restaurados. La configuración y los datos deben coincidir.')
            if st.sidebar.button('Reanudar desde checkpoint'):
                try:
                    launch(ROOT,record['path'],resume=True)
                    st.rerun()
                except Exception as exc:st.sidebar.error(str(exc))
        elif record['state']=='CREATED':
            if st.sidebar.button('Iniciar experimento guardado'):
                try:
                    launch(ROOT,record['path'])
                    st.rerun()
                except Exception as exc:st.sidebar.error(str(exc))
        elif record['running']:st.sidebar.info('Proceso activo: conectado sin iniciar otro entrenamiento.')
        elif record['state']=='COMPLETE':st.sidebar.success('Corrida completa: resultados conservados.')
    else:st.sidebar.caption('Corrida anterior: solo lectura. No dispone del nuevo contrato de reanudación.')
    with st.expander('Corridas detectadas'):
        st.dataframe(pd.DataFrame([dict(Corrida=r['name'],Estado=r['state'],Activa=r['running'],Reanudable=r['resumable']) for r in records]),hide_index=True,width='stretch')
    if record['registered'] or selected=='tft-x2-triplete-100':
        live(record['path'])
    else:
        from .legacy_run_ui import render as render_legacy
        render_legacy(record['path'],record['plan'])
