"""Time-ordered train/test splits defined on periods, not on rows."""

from dataclasses import dataclass

import pandas as pd

from shipcast.exceptions import InsufficientHistoryError, InvalidInputError


@dataclass(frozen=True)
class Split:
    """One forecast origin.

    Attributes:
        train: Periods used for training. The last one is the origin.
        test: Periods to forecast, immediately after the origin.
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
    """Build train/test splits by moving the forecast origin through time.

    Args:
        periods: Unique periods in increasing order.
        horizon: Number of periods forecast from each origin.
        min_train: Number of training periods at the first origin.
        step: Number of periods between consecutive origins.
        max_train: Maximum number of training periods. The training window
            keeps growing if omitted, and slides once it reaches this length
            otherwise.

    Returns:
        Splits ordered by origin, each with a complete horizon.

    Raises:
        InvalidInputError: If a parameter or the order of periods is invalid.
        InsufficientHistoryError: If not even one complete split fits.

    Examples:
        >>> import pandas as pd
        >>> from shipcast.backtest import rolling_origin_splits
        >>> periods = pd.date_range("2026-01-01", periods=5, freq="MS")
        >>> for split in rolling_origin_splits(periods, horizon=2, min_train=2):
        ...     print(split.train.month.tolist(), "->", split.test.month.tolist())
        [1, 2] -> [3, 4]
        [1, 2, 3] -> [4, 5]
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
