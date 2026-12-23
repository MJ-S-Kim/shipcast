"""Reference forecasts every model has to beat."""

import pandas as pd

from shipcast.backtest.runner import Forecaster, PanelSchema
from shipcast.exceptions import InvalidInputError


def naive(schema: PanelSchema) -> Forecaster:
    """Repeat each series' actual at the origin, or NaN if it is absent."""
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
    if not pd.api.types.is_integer(season_length) or season_length < 1:
        raise InvalidInputError(f"season_length must be a positive integer, got {season_length}")

    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        train = history[schema.time].drop_duplicates().sort_values(ignore_index=True)
        test = pd.date_range(train.iloc[-1], future[schema.time].max(), freq=schema.freq)[1:]
        # 학습 구간 밖의 날짜는 일광절약시간 전환 등으로 존재하지 않을 수 있다.
        # 마지막 계절을 위치로 반복하면 학습 시작 전의 음수 위치는 map에서 NaT가 된다.
        position = {
            period: len(train) - season_length + i % season_length for i, period in enumerate(test)
        }

        lookup = future[list(schema.series)].copy()
        lookup[schema.time] = future[schema.time].map(position).map(train)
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
