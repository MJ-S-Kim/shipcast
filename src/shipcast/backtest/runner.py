"""Backtest execution with explicit control over what a model may see."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from shipcast.backtest.schema import Forecaster, PanelSchema, PlanSource
from shipcast.backtest.snapshot import select_snapshot
from shipcast.backtest.splits import Split, rolling_origin_splits
from shipcast.exceptions import InvalidInputError

_RESULT_COLUMNS = ("origin", "lead", "model", "y_true", "y_pred")


def run_backtest(
    data: pd.DataFrame,
    forecasters: Mapping[str, Forecaster],
    schema: PanelSchema,
    *,
    horizon: int,
    min_train: int,
    step: int = 1,
    max_train: int | None = None,
    plans: PlanSource | None = None,
) -> pd.DataFrame:
    """Forecast from successive origins and collect out-of-sample predictions.

    Models never receive the actuals of the test periods, nor any column that
    was not declared as known in advance.

    Args:
        data: Panel described by ``schema``. Periods without demand must be
            present as zero rows, because an absent row is not evaluated.
        forecasters: Models by name. Each is called once per origin and must be
            fitted from scratch on the ``history`` it receives.
        schema: Column roles of ``data``.
        horizon: Number of periods forecast from each origin.
        min_train: Number of training periods at the first origin.
        step: Number of periods between consecutive origins.
        max_train: Maximum number of training periods. The training window
            keeps growing if omitted.
        plans: Versioned plans to show to the models.

    Returns:
        One row per series, period, origin and model. In addition to the panel
        keys, the columns are ``origin``, ``lead`` (1 is the first period after
        the origin), ``model``, ``y_true`` and ``y_pred``.

    Raises:
        InvalidInputError: If the data violates the schema, or predictions have
            a wrong shape or index.
        InsufficientHistoryError: If there are too few periods for one split.

    Examples:
        >>> import pandas as pd
        >>> from shipcast.backtest import PanelSchema, naive, run_backtest
        >>> panel = pd.DataFrame(
        ...     {
        ...         "product": "A",
        ...         "month": pd.date_range("2026-01-01", periods=4, freq="MS"),
        ...         "shipped": [10, 12, 11, 15],
        ...     }
        ... )
        >>> schema = PanelSchema(
        ...     time="month", target="shipped", series=("product",), freq="MS"
        ... )
        >>> result = run_backtest(
        ...     panel, {"naive": naive(schema)}, schema, horizon=1, min_train=2
        ... )
        >>> result["y_true"].tolist()
        [11.0, 15.0]
        >>> result["y_pred"].tolist()
        [12.0, 11.0]
    """
    if not forecasters:
        raise InvalidInputError("forecasters must not be empty")
    periods = _validate_panel(data, schema)
    if plans is not None:
        _validate_plans(plans, schema)

    splits = rolling_origin_splits(
        periods, horizon=horizon, min_train=min_train, step=step, max_train=max_train
    )
    return pd.concat(
        [_run_split(data, forecasters, schema, split, plans) for split in splits],
        ignore_index=True,
    )


def _run_split(
    data: pd.DataFrame,
    forecasters: Mapping[str, Forecaster],
    schema: PanelSchema,
    split: Split,
    plans: PlanSource | None,
) -> pd.DataFrame:
    """Collect the predictions of every model at one origin."""
    history = data[data[schema.time].isin(split.train)].reset_index(drop=True)
    actual = data[data[schema.time].isin(split.test)].reset_index(drop=True)
    future = _build_future(actual, schema, split.origin, plans)

    lead_by_period = {period: lead for lead, period in enumerate(split.test, start=1)}
    evaluated = actual[list(schema.keys)].assign(
        origin=split.origin, lead=actual[schema.time].map(lead_by_period)
    )
    y_true = actual[schema.target].astype(float)

    results = []
    for name, forecaster in forecasters.items():
        # Pass copies so that a model modifying its input cannot affect the next one.
        y_pred = _as_predictions(name, forecaster(history.copy(), future.copy()), future)
        results.append(evaluated.assign(model=name, y_true=y_true, y_pred=y_pred))
    return pd.concat(results, ignore_index=True)


def _build_future(
    actual: pd.DataFrame,
    schema: PanelSchema,
    origin: pd.Timestamp,
    plans: PlanSource | None,
) -> pd.DataFrame:
    """Keep only what is known at the origin about the rows to predict."""
    keys = list(schema.keys)
    # Select allowed columns instead of dropping the target, so that a column
    # nobody thought about is withheld rather than leaked.
    future = actual[[*keys, *schema.known_future]]
    if plans is None:
        return future

    snapshot = select_snapshot(
        plans.data, as_of=plans.as_of(origin), published_at=plans.published_at, keys=keys
    )
    future = future.merge(
        snapshot[[*keys, *plans.values]], on=keys, how="left", validate="one_to_one"
    )
    # Merging with string keys drops the panel's categories, so restore the keys.
    future[keys] = actual[keys]
    return future


def _validate_panel(data: pd.DataFrame, schema: PanelSchema) -> pd.DatetimeIndex:
    """Check the panel against the schema and return its periods."""
    if not schema.series:
        raise InvalidInputError("schema.series must name at least one column")
    reserved = sorted(set(schema.keys) & set(_RESULT_COLUMNS))
    if reserved:
        raise InvalidInputError(f"key columns clash with result columns: {reserved}")
    # Keys and known_future are copied into future, so a target among them would leak.
    if schema.target in {*schema.keys, *schema.known_future}:
        raise InvalidInputError("the target cannot be a key column or listed in known_future")
    missing = sorted({*schema.keys, schema.target, *schema.known_future} - set(data.columns))
    if missing:
        raise InvalidInputError(f"data is missing columns: {missing}")
    if data.empty:
        raise InvalidInputError("data is empty")
    if not pd.api.types.is_datetime64_any_dtype(data[schema.time]):
        raise InvalidInputError(f"{schema.time!r} must be a datetime column")
    if data[[*schema.keys, schema.target]].isna().any(axis=None):
        raise InvalidInputError("key and target columns must not contain nulls")
    if data.duplicated(list(schema.keys)).any():
        raise InvalidInputError("data has more than one row per series and period")

    periods = pd.DatetimeIndex(data[schema.time].unique()).sort_values()
    # Match the unit: pandas 2 builds ns ranges, and equals() is False across units.
    expected = pd.date_range(periods[0], periods[-1], freq=schema.freq, unit=periods.unit)
    # A period missing from every series would make lead differ from the real distance.
    if not periods.equals(expected):
        raise InvalidInputError(
            f"periods do not form a complete {schema.freq!r} range "
            f"({len(periods)} found, {len(expected)} expected)"
        )
    return periods


def _validate_plans(plans: PlanSource, schema: PanelSchema) -> None:
    """Check plan columns that select_snapshot does not know about."""
    missing = sorted(set(plans.values) - set(plans.data.columns))
    if missing:
        raise InvalidInputError(f"plans is missing columns: {missing}")
    clash = sorted(set(plans.values) & {*schema.keys, *schema.known_future, schema.target})
    if clash:
        raise InvalidInputError(f"plan values clash with panel columns: {clash}")


def _as_predictions(name: str, raw: pd.Series | np.ndarray, future: pd.DataFrame) -> np.ndarray:
    """Convert forecaster output to an array aligned with ``future``."""
    shape = np.shape(raw)
    if shape != (len(future),):
        raise InvalidInputError(f"{name!r} returned shape {shape}, expected ({len(future)},)")
    if isinstance(raw, pd.Series):
        # Align by index so that a reordered Series is not attached to the wrong rows.
        if not raw.index.is_unique or (raw.index.get_indexer(future.index) < 0).any():
            raise InvalidInputError(f"{name!r} returned a Series whose index differs from future")
        raw = raw.reindex(future.index)
    else:
        raw = pd.Series(raw)
    # pd.NA in nullable columns and object arrays has no direct conversion to float.
    return raw.to_numpy(dtype=float, na_value=np.nan)
