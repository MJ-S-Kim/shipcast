"""Reference forecasts every model has to beat."""

import pandas as pd

from shipcast.backtest.schema import Forecaster, PanelSchema
from shipcast.exceptions import InvalidInputError


def naive(schema: PanelSchema) -> Forecaster:
    """Repeat the last known actual of each series.

    Args:
        schema: Column roles of the panel.

    Returns:
        A model predicting the actual at the origin, or NaN if the series has
        no row in that period.
    """
    return seasonal_naive(schema, season_length=1)


def seasonal_naive(schema: PanelSchema, *, season_length: int) -> Forecaster:
    """Repeat the actual from the same position in the last known season.

    A horizon longer than one season repeats that season again.

    Args:
        schema: Column roles of the panel.
        season_length: Number of periods in a season, such as 12 for monthly
            data with a yearly pattern.

    Returns:
        A model predicting NaN where the series has no actual in the referenced
        period.

    Raises:
        InvalidInputError: If ``season_length`` is not a positive integer.

    Examples:
        >>> import pandas as pd
        >>> from shipcast.backtest import PanelSchema, seasonal_naive
        >>> months = pd.date_range("2026-01-01", periods=7, freq="MS")
        >>> history = pd.DataFrame(
        ...     {"product": "A", "month": months[:4], "shipped": [10, 20, 11, 21]}
        ... )
        >>> future = pd.DataFrame({"product": "A", "month": months[4:]})
        >>> schema = PanelSchema(
        ...     time="month", target="shipped", series=("product",), freq="MS"
        ... )
        >>> seasonal_naive(schema, season_length=2)(history, future).tolist()
        [11, 21, 11]
    """
    if not pd.api.types.is_integer(season_length) or season_length < 1:
        raise InvalidInputError(f"season_length must be a positive integer, got {season_length}")

    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        known = history[schema.time].drop_duplicates().sort_values(ignore_index=True)
        upcoming = pd.date_range(known.iloc[-1], future[schema.time].max(), freq=schema.freq)[1:]
        # Refer to past periods by position, not by date arithmetic: a date before
        # the history may not even exist (daylight saving time). Positions before
        # the history are negative and become NaT, hence NaN predictions.
        season_start = len(known) - season_length
        source_position = {
            period: season_start + i % season_length for i, period in enumerate(upcoming)
        }

        lookup = future[list(schema.series)].copy()
        lookup[schema.time] = future[schema.time].map(source_position).map(known)
        actuals = history[[*schema.keys, schema.target]]
        merged = lookup.merge(actuals, on=list(schema.keys), how="left", validate="many_to_one")
        return pd.Series(merged[schema.target].to_numpy(), index=future.index)

    return forecast


def from_column(column: str) -> Forecaster:
    """Use a column known at the origin, such as a submitted plan, as the forecast.

    Args:
        column: Column listed in ``PanelSchema.known_future`` or
            ``PlanSource.values``.

    Returns:
        A model that returns the column unchanged. It raises
        ``InvalidInputError`` if the column is not available at forecast time.
    """

    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        if column not in future.columns:
            raise InvalidInputError(
                f"{column!r} is not available at forecast time; "
                "declare it in PanelSchema.known_future or PlanSource.values"
            )
        return future[column]

    return forecast
