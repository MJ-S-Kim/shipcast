"""Selection of the plan version that was actually known at a point in time."""

from collections.abc import Sequence

import pandas as pd

from shipcast.exceptions import InvalidInputError


def select_snapshot(
    plans: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
    published_at: str,
    keys: Sequence[str],
) -> pd.DataFrame:
    """Return the latest plan per key among those published by ``as_of``.

    Plans are revised after the fact. Using the final revision as a feature
    leaks future information, so later versions are discarded first.

    Args:
        plans: One row per key and published version.
        as_of: Moment at which the forecast is made. A version published
            exactly at this moment is treated as known.
        published_at: Column holding the publication time of each version.
        keys: Columns identifying what is planned, including the planned period.

    Returns:
        At most one row per key. Keys without a version by ``as_of`` are absent.

    Raises:
        InvalidInputError: If columns are missing, a publication time is null,
            or one version of a key appears more than once.

    Examples:
        >>> import pandas as pd
        >>> from shipcast.backtest import select_snapshot
        >>> plans = pd.DataFrame(
        ...     {
        ...         "month": pd.Timestamp("2026-05-01"),
        ...         "published": pd.to_datetime(["2026-03-10", "2026-05-20"]),
        ...         "planned": [100, 130],
        ...     }
        ... )
        >>> known = select_snapshot(
        ...     plans,
        ...     as_of=pd.Timestamp("2026-04-30"),
        ...     published_at="published",
        ...     keys=["month"],
        ... )
        >>> known["planned"].tolist()
        [100]
    """
    keys = list(keys)
    missing = sorted({published_at, *keys} - set(plans.columns))
    if missing:
        raise InvalidInputError(f"plans is missing columns: {missing}")
    if plans[published_at].isna().any():
        raise InvalidInputError(f"plans has null values in {published_at!r}")
    if plans.duplicated([*keys, published_at]).any():
        raise InvalidInputError("plans has duplicate rows for the same key and version")

    known = plans[plans[published_at] <= as_of].sort_values(published_at)
    return known.drop_duplicates(keys, keep="last").reset_index(drop=True)
