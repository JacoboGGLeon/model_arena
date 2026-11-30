"""Contratos de publicación MAC. Ejecutar con pytest en el entorno del SDK."""
from datetime import date, timedelta

import polars as pl
import pytest

from model_arena._mac_runtime.observatorio_athena.prepare import metric_rows, read_prediction

ORIGIN = date(2026, 1, 5)


@pytest.fixture
def inventory():
    return pl.DataFrame({
        "account_id": ["A", "B"], "budget": [1, 1], "cohort": ["seen"] * 2,
        "taxonomy": ["entrenable"] * 2, "sign": ["D"] * 2,
    })


@pytest.fixture
def predictions():
    return pl.DataFrame([
        dict(account_id=account, currency="MXP", date=ORIGIN + timedelta(days=1),
             origin=ORIGIN, target="saldo", fold="F1", method=method, component=component,
             forecast=forecast, observed=11., scale=1., input="X0")
        for account in ("A", "B")
        for method in ("modelo", "Persistencia")
        for component, forecast in zip(("Q2.5", "Q50", "Q97.5"), (8., 10., 12.))
    ])


def load(tmp_path, inventory, frame):
    path = tmp_path / "modelo_F1.parquet"
    frame.write_parquet(path)
    return read_prediction(path, inventory, targets=("saldo",), mad=True)


def test_valid_pairs_and_errors(tmp_path, inventory, predictions):
    paired = load(tmp_path, inventory, predictions)
    assert paired.height == 2
    rows = metric_rows(paired, "modelo", "Modeling")
    assert len(rows) == 4
    assert all(row["n"] == row["ae_sum"] == row["se_sum"] == 1 for row in rows)


def test_duplicate_component_rejected(tmp_path, inventory, predictions):
    with pytest.raises(ValueError, match="duplicados"):
        load(tmp_path, inventory, pl.concat([predictions, predictions.head(1)]))


def test_unpaired_account_rejected(tmp_path, inventory, predictions):
    missing = (pl.col("account_id") == "B") & (pl.col("method") == "Persistencia")
    with pytest.raises(ValueError, match="población"):
        load(tmp_path, inventory, predictions.filter(~missing))


def test_unknown_inventory_account_must_be_reported(tmp_path, inventory, predictions):
    with pytest.raises(ValueError):
        load(tmp_path, inventory.head(1), predictions)


def test_missing_point_for_one_account_must_be_reported(tmp_path, inventory, predictions):
    missing = (pl.col("account_id") == "B") & (pl.col("component") == "Q50")
    with pytest.raises(ValueError):
        load(tmp_path, inventory, predictions.filter(~missing))


@pytest.mark.parametrize(("column", "value"), [
    ("origin", ORIGIN - timedelta(days=1)), ("observed", 99.), ("scale", 2.)
])
def test_paired_metadata_must_agree(tmp_path, inventory, predictions, column, value):
    frame = predictions.with_columns(
        pl.when(pl.col("method") == "Persistencia").then(pl.lit(value))
        .otherwise(pl.col(column)).alias(column)
    )
    with pytest.raises(ValueError):
        load(tmp_path, inventory, frame)


def test_historical_fold_must_account_for_missing_truth(tmp_path, inventory, predictions):
    frame = predictions.with_columns(
        pl.when(pl.col("account_id") == "A").then(None).otherwise(pl.col("observed")).alias("observed")
    )
    with pytest.raises(ValueError):
        metric_rows(load(tmp_path, inventory, frame), "modelo", "Modeling")


def test_future_without_truth_has_no_scored_rows(tmp_path, inventory, predictions):
    future = predictions.with_columns(pl.lit("FUTURO").alias("fold"),
                                      pl.lit(None, dtype=pl.Float64).alias("observed"))
    assert metric_rows(load(tmp_path, inventory, future), "operational", "Winner") == []
