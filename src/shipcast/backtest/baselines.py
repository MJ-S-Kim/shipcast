"""Reference forecasts every model has to beat."""

import pandas as pd

from shipcast.backtest.runner import Forecaster, PanelSchema
from shipcast.exceptions import InvalidInputError


def naive(schema: PanelSchema) -> Forecaster:
    """Repeat the actual of the last known period of each series."""
    return seasonal_naive(schema, season_length=1)


def seasonal_naive(schema: PanelSchema, *, season_length: int) -> Forecaster:
    """Repeat the actual from the same position in the last known season.

    Parameters
    ----------
    schema : PanelSchema
        Column roles of the panel.
    season_length : int
        Number of periods in a season, e.g. 12 for monthly data with a yearly
        pattern.

    Returns
    -------
    Forecaster
        Predicts NaN where the series has no actual in the referenced period.
    """
    if season_length < 1:
        raise InvalidInputError(f"season_length must be at least 1, got {season_length}")

    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        origin = history[schema.time].max()
        offset = pd.tseries.frequencies.to_offset(schema.freq)
        # 지평이 계절보다 길면 마지막 계절을 반복한다: 참조 시점은 항상 origin 이하여야 한다.
        reference = {}
        for lead, period in enumerate(
            pd.date_range(origin, future[schema.time].max(), freq=offset)[1:], start=1
        ):
            periods_back = season_length - 1 - (lead - 1) % season_length
            reference[period] = pd.date_range(end=origin, periods=periods_back + 1, freq=offset)[0]

        lookup = future[list(schema.series)].copy()
        lookup[schema.time] = future[schema.time].map(reference)
        actuals = history[[*schema.keys, schema.target]]
        merged = lookup.merge(actuals, on=list(schema.keys), how="left", validate="many_to_one")
        return pd.Series(merged[schema.target].to_numpy(), index=future.index)

    return forecast


def from_column(column: str) -> Forecaster:
    """Use a column known at the origin, such as a submitted plan, as the forecast."""

    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        if column not in future.columns:
            raise InvalidInputError(
                f"{column!r} is not available at forecast time; "
                "declare it in PanelSchema.known_future or PlanSource.values"
            )
        return future[column]

    return forecast
