"""Run the original MAC 2 rule port on paired experiment outputs."""
import numpy as np
import pandas as pd
import polars as pl

from ._mac_runtime.observatorio_athena.mac_rules_reference import OriginalMacRules
from ._mac_runtime.observatorio_athena.mac2_events import mac2_events


def alert_report(forecasts, panel, root, fx=None,require_complete_fx=True):
    """Only official FX is used outside domestic MXP. Same input required on both backends."""
    rates = None
    if fx is not None:
        rates = pd.read_parquet(fx, columns=["date","currency","fx"])
        rates["date"] = pd.to_datetime(rates.date, format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
        if rates.duplicated(["date","currency"]).any() or not np.all(np.isfinite(rates.fx) & (rates.fx > 0)):
            raise ValueError("FX must be positive, finite and unique per currency/date")
    original = OriginalMacRules()
    status = []
    events = []
    monitor = []
    for (method, stage, origin), frame in forecasts[forecasts.fold != "FUTURO"].groupby(
        ["model","fold","origin"], sort=False
    ):
        candidates = frame.copy()
        if rates is not None:
            candidates = candidates.merge(rates, on=["date","currency"], how="left", validate="many_to_one")
        else:
            candidates["fx"] = np.nan
        candidates.loc[candidates.currency == "MXP", "fx"] = 1.
        if rates is not None and require_complete_fx:
            candidates["fx"] = candidates.groupby("account_id").fx.transform(
                lambda group: group if group.notna().all() else group * np.nan)
        keep = candidates.fx.notna()
        status.append(dict(model=method,fold=stage,scored_rows=len(frame),
                           scored_rows_with_fx=int(keep.sum()), missing_fx_rows=int((~keep).sum())))
        candidates = candidates[keep].copy()
        if candidates.empty:
            continue
        indices = panel.ids.get_indexer(candidates.account_id)
        dates = panel.dates.get_indexer(candidates.date)
        end = panel.dates.get_loc(origin) + 1
        balance, variation = panel.values
        # Same historical context for both models, through each evaluated business date.
        used = np.unique(indices)
        sd = np.stack([np.stack([np.nanstd(v[used,:i+1],axis=1,ddof=1) for v in panel.values]) for i in np.unique(dates)],axis=1)
        sd_index = np.searchsorted(used, indices)
        date_index = np.searchsorted(np.unique(dates),dates)
        currency, fx_rate = candidates.currency, candidates.fx
        balance_now, prev, variation_now = balance[indices,dates], balance[indices,dates-1], variation[indices,dates]
        inputs = pd.DataFrame(dict(
            account_id=candidates.account_id, cutoff_date=candidates.date, gl_account_id=candidates.gl_account_id,
            currency_id=currency, classification_account_type=candidates.sign,
            gl_account_hist_behaviour_type=candidates.taxonomy, saldo_del_dia=balance_now, saldo_anterior=prev,
            variacion_saldo=variation_now, saldo_del_dia_valorizado=balance_now*fx_rate,
            saldo_del_dia_anterior_valorizado=prev*fx_rate, variacion_valorizada=variation_now*fx_rate,
            tipo_cambio_final=fx_rate, stddev_saldo_del_dia=sd[0,date_index,sd_index],
            stddev_variacion_saldo=sd[1,date_index,sd_index], final_model=np.repeat(method,len(candidates)),
            cross_key_id=candidates.account_id + np.where(candidates.target == "variacion","_var",""),
            forecast=candidates.forecast, lower_interval=candidates.lower,upper_interval=candidates.upper))
        # Accounts classified as zero have no fitted forecast. Evaluate their raw accounting rule.
        zero_ids = np.flatnonzero(panel.taxes[:,end-1] == "cuentas_cero")
        zero_rows = []
        rate_index = None if rates is None else rates.set_index(["date","currency"]).fx
        for account in zero_ids:
            ccy = panel.currencies[account]
            account_id = panel.ids[account]
            for idx in np.unique(dates):
                bal, previous, var = balance[account,idx], balance[account,idx-1], variation[account,idx]
                rate = 1. if ccy == "MXP" else (None if rate_index is None else rate_index.get((panel.dates[idx],ccy)))
                if rate is None or not np.isfinite([bal,previous,var]).all():
                    continue
                zero_rows.append(dict(account_id=account_id,cutoff_date=panel.dates[idx],
                    gl_account_id=panel.gl_ids[account],currency_id=ccy,classification_account_type=panel.signs[account,end-1],
                    gl_account_hist_behaviour_type="cuentas_cero",saldo_del_dia=bal,saldo_anterior=previous,
                    variacion_saldo=var,saldo_del_dia_valorizado=bal*rate,saldo_del_dia_anterior_valorizado=previous*rate,
                    variacion_valorizada=var*rate,tipo_cambio_final=rate,stddev_saldo_del_dia=np.nan,
                    stddev_variacion_saldo=np.nan,final_model="",cross_key_id=account_id,forecast=np.nan,
                    lower_interval=np.nan,upper_interval=np.nan))
        if zero_rows:
            inputs = pd.concat([inputs,pd.DataFrame(zero_rows)],ignore_index=True)
        result = original.run_partitioned(pl.from_pandas(inputs), context=("cutoff_date",))
        accounts = {row.account_id:dict(currency=row.currency_id,taxonomy=row.gl_account_hist_behaviour_type,
                    cohort="seen" if row.gl_account_hist_behaviour_type=="cuentas_entrenamiento" else "zero_shot",
                    budget=None) for row in inputs.itertuples()}
        monitor.extend(mac2_events(result,source=method,fold=stage,accounts=accounts,include_zeros=True))
        events.append(result.official.with_columns(pl.lit(stage).alias("fold"),pl.lit(method).alias("comparison_model")))
    from ._mac_runtime.observatorio_athena.schemas import SCHEMAS
    pd.DataFrame(monitor, columns=SCHEMAS["events"].names).to_parquet(root/"fast_events.parquet", index=False)
    pd.DataFrame(status).to_csv(root/"engine3_scope.csv",index=False)
    if events:
        result = pl.concat(events)
        result.write_parquet(root/"engine3_mac2.parquet")
        (result.group_by(["comparison_model","fold","currency_id","alert_status_type","overdraft_type"])
         .len().sort(["comparison_model","fold","currency_id","alert_status_type"]).write_csv(root/"engine3_summary.csv"))
