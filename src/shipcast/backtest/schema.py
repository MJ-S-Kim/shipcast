"""Descriptions of the panel, the plans and the models used in a backtest."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

Forecaster = Callable[[pd.DataFrame, pd.DataFrame], pd.Series | np.ndarray]
"""A model written as ``forecast(history, future)``.

``history`` holds the training periods and ``future`` the rows to predict. The
function returns one prediction per row of ``future``, either as a Series with
the same index or as an array in row order.
"""


@dataclass(frozen=True)
class PanelSchema:
    """Column roles of a panel with one row per series and period.

    Attributes:
        time: Datetime column holding the period.
        target: Column holding the actual value to forecast.
        series: Columns that together identify a series, such as product and
            customer group.
        freq: Pandas frequency of ``time``, such as ``"MS"`` or ``"D"``.
        known_future: Columns whose future values are truly known in advance,
            such as calendar attributes. Every other column is withheld from
            ``future``.

    Examples:
        >>> schema = PanelSchema(
        ...     time="month", target="shipped", series=("product", "region"), freq="MS"
        ... )
        >>> schema.keys
        ('product', 'region', 'month')
    """

    time: str
    target: str
    series: tuple[str, ...]
    freq: str
    known_future: tuple[str, ...] = ()

    @property
    def keys(self) -> tuple[str, ...]:
        """Columns that identify a row."""
        return (*self.series, self.time)


@dataclass(frozen=True)
class PlanSource:
    """Plans with their publication history.

    At each origin, only the version known at that moment is shown to the
    models.

    Attributes:
        data: One row per panel key and published version.
        published_at: Column holding the publication time of each version.
        values: Plan columns to show to the models.
        as_of: Function mapping an origin period to the moment the forecast is
            made. It has no default because only the caller knows it: with
            period-start stamps, the origin ``2026-07-01`` usually means "after
            July closed".
    """

    data: pd.DataFrame
    published_at: str
    values: tuple[str, ...]
    as_of: Callable[[pd.Timestamp], pd.Timestamp]
