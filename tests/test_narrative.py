import polars as pl

from model_arena.profiles.narrative import forecast_report


def test_crossing_counts_one_series_day_and_uses_raw_limits(tmp_path):
    rows = [
        ("A", "Winner", "Q2.5", 5), ("A", "Winner", "Q97.5", 2),
        ("B", "Winner", "Q2.5", 1), ("B", "Winner", "Q97.5", 2),
        ("A", "Persistencia", "Q2.5", 100),
    ]
    data = pl.DataFrame(rows, schema=["account_id", "method", "component", "raw_forecast"], orient="row")
    path = tmp_path / "forecast.parquet"
    data.with_columns(currency=pl.lit("MXP"), target=pl.lit("saldo"), date=pl.lit("2026-01-02")).write_parquet(path)
    report = forecast_report(path).row(0, named=True)
    assert (report["serie_días"], report["cruces"], report["porcentaje"], report["brecha_máxima"]) == (2, 1, 50, 3)
