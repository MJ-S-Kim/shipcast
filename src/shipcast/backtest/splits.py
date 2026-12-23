"""Time-ordered train/test splits defined on periods, not on rows."""

from dataclasses import dataclass

import pandas as pd

from shipcast.exceptions import InsufficientHistoryError, InvalidInputError


@dataclass(frozen=True)
class Split:
    """One forecast origin.

    Attributes
    ----------
    train : pandas.DatetimeIndex
        Periods whose actuals are known at the origin.
    test : pandas.DatetimeIndex
        The ``horizon`` periods that follow immediately.
    """

    train: pd.DatetimeIndex
    test: pd.DatetimeIndex

    @property
    def origin(self) -> pd.Timestamp:
        """Last period with known actuals."""
        return self.train[-1]


def rolling_origin_splits(
    periods: pd.DatetimeIndex,
    *,
    horizon: int,
    min_train: int,
    step: int = 1,
    max_train: int | None = None,
) -> list[Split]:
    """Build rolling-origin splits.

    Parameters
    ----------
    periods : pandas.DatetimeIndex
        Strictly increasing, unique periods.
    horizon : int
        Number of periods forecast from each origin.
    min_train : int
        Number of training periods at the first origin.
    step : int, default 1
        Number of periods between consecutive origins.
    max_train : int, optional
        Keep only the latest ``max_train`` training periods (sliding window).
        By default the window expands.

    Returns
    -------
    list of Split
        Ordered by origin. Every split has a complete horizon.

    Raises
    ------
    InvalidInputError
        If a parameter or the period order is invalid.
    InsufficientHistoryError
        If not even one complete split fits.
    """
    lengths = {"horizon": horizon, "min_train": min_train, "step": step}
    if max_train is not None:
        lengths["max_train"] = max_train
    for name, value in lengths.items():
        if not pd.api.types.is_integer(value) or value < 1:
            raise InvalidInputError(f"{name} must be a positive integer, got {value}")
    if max_train is not None and max_train < min_train:
        raise InvalidInputError(f"max_train ({max_train}) must be >= min_train ({min_train})")
    if not (periods.is_monotonic_increasing and periods.is_unique):
        raise InvalidInputError("periods must be unique and increasing")
    if len(periods) < min_train + horizon:
        raise InsufficientHistoryError(
            f"need at least {min_train + horizon} periods "
            f"(min_train + horizon), got {len(periods)}"
        )

    splits = []
    for end in range(min_train, len(periods) - horizon + 1, step):
        start = 0 if max_train is None else max(0, end - max_train)
        splits.append(Split(train=periods[start:end], test=periods[end : end + horizon]))
    return splits
