"""Historical MAC 2 metrics and date-specific diagnostics."""
import numpy as np
import pandas as pd


def report(forecasts, panel, root):
    from .mac_point_dynamics import horizon_dynamics
    horizon_dynamics(forecasts).to_parquet(root/"horizon_dynamics.parquet",index=False)
    frame = forecasts[forecasts.fold != "FUTURO"].copy()
    frame["error"] = frame.forecast - frame.observed
    frame["ae"] = frame.error.abs()
    frame["se"] = frame.error**2
    actual = frame.observed.abs()
    denominator = actual + frame.forecast.abs()
    frame["ape"] = 100 * frame.ae / actual.where(actual != 0)
    frame["sape"] = 200 * frame.ae / denominator.where(denominator != 0)
    frame["magnitude"] = (frame.predicted_movement.abs() - frame.observed_movement.abs()).abs()
    frame["direction"] = np.sign(frame.predicted_movement) == np.sign(frame.observed_movement)
    frame["outside"] = (frame.observed < frame.lower) | (frame.observed > frame.upper)
    calendar = pd.DataFrame(panel.calendar.cpu().numpy(), index=panel.dates, columns=panel.flags)
    quincena = calendar.loc[:, calendar.columns == "día de cobro de quincena"].max(axis=1).eq(1)
    holiday = calendar.loc[:, calendar.columns.str.contains("festivo", case=False)].max(axis=1).eq(1)
    closing = calendar.index.to_series().str[:7].ne(calendar.index.to_series().shift(-1).str[:7])
    for name, dates in dict(quincena=quincena, offset_festivo=holiday, cierre_mes=closing).items():
        frame[name] = frame.date.map(dates).fillna(False)

    def summarize(source, keys):
        out = source.groupby(keys, dropna=False, as_index=False).agg(
            n=("ae","size"), mape_n=("ape","count"), smape_n=("sape","count"), mape=("ape","mean"),
            smape=("sape","mean"), mae=("ae","mean"), mse=("se","mean"), sesgo=("error","mean"),
            error_magnitud=("magnitude","mean"), acierto_direccion=("direction","mean"),
            cruces_banda=("outside","sum"))
        out["rmse"] = np.sqrt(out.mse)
        return out

    keys = ["model","target","currency","fold"]
    summarize(frame,keys+["account_id"]).to_parquet(root/"mac2_metrics_by_account.parquet",index=False)
    summarize(frame,keys+["h"]).to_csv(root/"metrics_by_horizon.csv",index=False)
    summary = [summarize(frame,keys).assign(evento="todos")]
    for name in ("quincena","offset_festivo","cierre_mes"):
        summary.append(summarize(frame[frame[name]],keys).assign(evento=name))
    pd.concat(summary).to_csv(root/"metrics_by_event.csv",index=False)
    vals = summarize(frame[frame.fold.isin(("F1","F2","F3"))], ["model","target","currency","account_id"])
    scored = vals[vals.model != "persistencia"].sort_values(["account_id","currency","target","smape","rmse","model"]).copy()
    scored["rank"] = scored.groupby(["account_id","currency","target"]).cumcount() + 1
    scored.to_parquet(root/"mac2_reference_rank.parquet",index=False)
    engine2_layout(forecasts, scored, root)
    test = frame[frame.fold == "TEST"]
    aggregate = summarize(test, ["model","target","currency"])
    aggregate.to_csv(root/"test_summary.csv", index=False)



def engine2_layout(forecasts, scores, root):
    """Emit the original Engine 2 column contract for the future projection."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ._mac_runtime.observatorio_athena.mac_rules_reference import spark_decimal
    from ._mac_runtime.observatorio_athena.schemas import SCHEMAS

    future = forecasts[(forecasts.fold == "FUTURO") & (forecasts.model != "persistencia")]
    keys = ["account_id","currency","target","model"]
    result = future.merge(scores[keys+["mape","smape","mae","mse","rmse"]],on=keys,how="left",validate="many_to_one")
    columns = dict(load_date=pd.to_datetime(result.origin).dt.date.tolist(),
                   cutoff_date=pd.to_datetime(result.date).dt.date.tolist(),
                   cross_key_id=(result.account_id+np.where(result.target=="variacion","_var","")).tolist(),
                   data_mach_learning_model_type=(result.model+"_"+result.candidate.astype(str)).tolist(),
                   dmlm_business_attributes_desc=[""]*len(result),
                   dmlm_business_attributes1_desc=[""]*len(result),dmlm_bus_atrb_value_number=[None]*len(result))
    for name, source in {
        "dmlm_gl_account_pntb_amount":"forecast","dmlm_lower_interval_number":"lower",
        "dmlm_upper_interval_number":"upper","dmlm_mean_absolute_error_per":"mape",
        "dmlm_symc_mean_abs_error_per":"smape","dmlm_mean_abs_error_number":"mae",
        "dmlm_mean_square_error_number":"mse","dmlm_root_mean_sq_error_number":"rmse",
    }.items():
        values = [spark_decimal(value) for value in result[source]]
        if source in ("mape", "smape"):
            # Spark non-ANSI Decimal(10,8) overflows to null at 100 percentage points.
            values = [v if v is None or abs(v) < 100 else None for v in values]
        columns[name] = values
    pq.write_table(pa.Table.from_pydict(columns,schema=SCHEMAS["engine2"]),root/"engine2_mac2.parquet")
