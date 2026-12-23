"""Backtest execution with explicit control over what a model may see."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from shipcast.backtest.snapshot import select_snapshot
from shipcast.backtest.splits import rolling_origin_splits
from shipcast.exceptions import InvalidInputError

Forecaster = Callable[[pd.DataFrame, pd.DataFrame], "pd.Series | np.ndarray"]
"""``forecast(history, future)`` returns a Series aligned by index or an array in row order."""

_RESULT_COLUMNS = ("origin", "lead", "model", "y_true", "y_pred")


@dataclass(frozen=True)
class PanelSchema:
    """Column roles of a panel with one row per series and period.

    Attributes
    ----------
    time : str
        Period column (datetime).
    target : str
        Actual value to forecast.
    series : tuple of str
        Columns identifying a series, e.g. product and customer group.
    freq : str
        Pandas frequency of ``time``, e.g. ``"MS"`` or ``"D"``.
    known_future : tuple of str
        Columns whose future values are genuinely known in advance (calendar
        attributes). Any other column is withheld from ``future``.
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
    """Versioned plans joined to ``future`` as they were known at each origin.

    Attributes
    ----------
    data : pandas.DataFrame
        Contains the panel keys, ``published_at`` and ``values``.
    published_at : str
        Publication time of each plan version.
    values : tuple of str
        Plan columns to expose to forecasters.
    as_of : callable
        Maps an origin period to the moment the forecast is made. There is no
        default: with period-start stamps, the origin ``2026-07-01`` usually
        means "after July closed", which only the caller can know.
    """

    data: pd.DataFrame
    published_at: str
    values: tuple[str, ...]
    as_of: Callable[[pd.Timestamp], pd.Timestamp]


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

    Parameters
    ----------
    data : pandas.DataFrame
        Panel described by ``schema``. Periods without demand must be present as
        zero rows; an absent row is not evaluated.
    forecasters : mapping of str to Forecaster
        Models by name. Each is called once per origin and must fit from scratch
        on the ``history`` it receives.
    schema : PanelSchema
        Column roles.
    horizon, min_train, step, max_train
        See :func:`shipcast.backtest.rolling_origin_splits`.
    plans : PlanSource, optional
        Versioned plans to expose in ``future``.

    Returns
    -------
    pandas.DataFrame
        One row per series, period, origin and model with columns ``origin``,
        ``lead`` (1 = first period after the origin), ``model``, ``y_true`` and
        ``y_pred`` in addition to the panel keys.

    Raises
    ------
    InvalidInputError
        If the data violates the schema or predictions have a wrong shape or index.
    InsufficientHistoryError
        If there are too few periods for one split.
    """
    if not forecasters:
        raise InvalidInputError("forecasters must not be empty")
    periods = _validate_panel(data, schema)
    if plans is not None:
        _validate_plans(plans, schema)

    keys = list(schema.keys)
    results = []
    for split in rolling_origin_splits(
        periods, horizon=horizon, min_train=min_train, step=step, max_train=max_train
    ):
        history = data[data[schema.time].isin(split.train)].reset_index(drop=True)
        actual = data[data[schema.time].isin(split.test)].reset_index(drop=True)
        # 정답과 선언되지 않은 컬럼은 모델에 아예 넘기지 않는다: 누수를 규칙이 아니라 구조로 막는다.
        future = actual[[*keys, *schema.known_future]]
        if plans is not None:
            snapshot = select_snapshot(
                plans.data,
                as_of=plans.as_of(split.origin),
                published_at=plans.published_at,
                keys=keys,
            )
            future = future.merge(
                snapshot[[*keys, *plans.values]], on=keys, how="left", validate="one_to_one"
            )
            # 계획 키가 문자열이면 병합 때 패널의 범주 코드가 사라지므로 원래 키를 유지한다.
            future[keys] = actual[keys]

        lead = actual[schema.time].map({p: i for i, p in enumerate(split.test, start=1)})
        for name, forecaster in forecasters.items():
            # 복사본을 넘겨 한 모델이 입력을 고쳐도 다음 모델에 영향을 주지 않게 한다.
            y_pred = _as_predictions(name, forecaster(history.copy(), future.copy()), future)
            results.append(
                actual[keys].assign(
                    origin=split.origin,
                    lead=lead,
                    model=name,
                    y_true=actual[schema.target].astype(float),
                    y_pred=y_pred,
                )
            )
    return pd.concat(results, ignore_index=True)


def _validate_panel(data: pd.DataFrame, schema: PanelSchema) -> pd.DatetimeIndex:
    """Check the panel against the schema and return its periods."""
    if not schema.series:
        raise InvalidInputError("schema.series must name at least one column")
    reserved = sorted(set(schema.keys) & set(_RESULT_COLUMNS))
    if reserved:
        raise InvalidInputError(f"key columns clash with result columns: {reserved}")
    # 키와 known_future는 future에 그대로 실리므로, 여기에 target이 있으면 정답이 새어 나간다.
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
    # 단위를 맞춘다: pandas 2.x의 date_range는 ns라서, 날짜가 같아도 단위가 다르면 equals가 False다.
    expected = pd.date_range(periods[0], periods[-1], freq=schema.freq, unit=periods.unit)
    # 기간이 통째로 빠지면 lead가 실제 시차와 어긋나므로 조용히 넘기지 않는다.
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


def _as_predictions(name: str, raw: "pd.Series | np.ndarray", future: pd.DataFrame) -> np.ndarray:
    """Convert forecaster output to an array aligned with ``future``."""
    shape = np.shape(raw)
    if shape != (len(future),):
        raise InvalidInputError(f"{name!r} returned shape {shape}, expected ({len(future)},)")
    if isinstance(raw, pd.Series):
        # 행 순서를 바꿔 반환한 Series가 엉뚱한 행에 붙지 않도록 인덱스로 맞춘다.
        if not raw.index.is_unique or (raw.index.get_indexer(future.index) < 0).any():
            raise InvalidInputError(f"{name!r} returned a Series whose index differs from future")
        raw = raw.reindex(future.index)
    else:
        raw = pd.Series(raw)
    # nullable 컬럼과 object 배열 모두 pd.NA를 직접 float로 변환할 수 없다.
    return raw.to_numpy(dtype=float, na_value=np.nan)
