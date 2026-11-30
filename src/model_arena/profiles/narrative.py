"""Summaries of the frozen evidence used by the ADA notebook."""
import json

import polars as pl


SERIES = ["account_id", "currency"]
SLOT = ["target", "component"]
LABELS = {"Q2.5": "L_t", "Q50": "y_t", "Q97.5": "U_t"}


def selection_report(curves, series=None):
    winners = pl.read_parquet(curves / "winners_FUTURO.parquet")
    if "component" not in winners.columns:
        raise ValueError("La corrida usa selección puntual anterior al protocolo de seis asignaciones.")
    slots = winners.group_by(SERIES).agg(
        pl.struct(SLOT).n_unique().alias("asignaciones"), pl.len().alias("filas")
    )
    sample = series or winners.sort(SERIES).select(SERIES).row(0)
    selected = winners.filter(
        (pl.col("account_id") == sample[0]) & (pl.col("currency") == sample[1])
    )
    scores = (pl.scan_parquet(curves / ("selection_scores.parquet" if (curves / "selection_scores.parquet").exists() else "scores.parquet"))
              .filter((pl.col("account_id") == sample[0]) & (pl.col("currency") == sample[1]))
              .group_by(SLOT + ["candidate"])
              .agg(pl.col("fold").n_unique().alias("folds"), pl.col("mae","rmse","score").mean())
              .collect())
    catalog = json.loads((curves / "candidatos.json").read_text())
    models = pl.DataFrame([{"candidate": c["id"], "family": c["family"], "input": c["inputs"]} for c in catalog])
    table = (selected.join(models, on="candidate", how="left")
             .join(scores, on=SLOT + ["candidate"], how="left")
             .select(*SERIES, *SLOT, "family", "input", "candidate", "selection_source", "folds", "mae","rmse","score")
             .with_columns(pl.col("component").replace(LABELS)).sort(SLOT))
    comparisons = []
    for candidate in selected["candidate"].unique():
        paths = sorted((curves / "predicciones").glob(f"{candidate}_F[123].parquet"))
        paths = [curves/"predicciones_finalistas"/p.name if (curves/"predicciones_finalistas"/p.name).exists() else p for p in paths]
        if not paths:
            continue
        baseline = (pl.scan_parquet(paths)
                    .filter((pl.col("account_id") == sample[0]) & (pl.col("currency") == sample[1])
                            & (pl.col("method") == "Persistencia") & pl.col("reference_value").is_not_null())
                    .with_columns((pl.col("forecast") - pl.col("reference_value")).alias("error"))
                    .group_by(SLOT + ["fold"])
                    .agg(((pl.col("error").abs().mean() + pl.col("error").pow(2).mean().sqrt()) / 2)
                         .alias("score_persistencia"))
                    .group_by(SLOT).agg(pl.col("score_persistencia").mean())
                    .with_columns(pl.lit(candidate).alias("candidate"), pl.col("component").replace(LABELS))
                    .collect())
        comparisons.append(baseline)
    if comparisons:
        table = table.join(pl.concat(comparisons), on=SLOT + ["candidate"], how="left")
    return slots.filter((pl.col("asignaciones")==6) & (pl.col("filas")==6)).height, slots.height, table


def forecast_report(path):
    keys = SERIES + ["date", "target"]
    trajectories = (pl.scan_parquet(path).filter(pl.col("method") == "Winner")
                    .group_by(keys).agg([
                        pl.col("raw_forecast").filter(pl.col("component")==label).first().alias(name)
                        for label, name in LABELS.items()
                    ]).with_columns((pl.col("L_t") - pl.col("U_t")).alias("brecha")))
    return (trajectories.group_by("target", "currency")
            .agg(pl.len().alias("serie_días"), pl.col("date").n_unique().alias("días"),
                 (pl.col("brecha") > 0).sum().alias("cruces"),
                 ((pl.col("brecha") > 0).mean()*100).alias("porcentaje"),
                 pl.col("brecha").clip(lower_bound=0).max().alias("brecha_máxima"))
            .sort("target","currency").collect())
