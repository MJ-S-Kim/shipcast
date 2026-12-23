"""Error summaries computed on rows every model can be compared on."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from shipcast.exceptions import InvalidInputError


def score(predictions: pd.DataFrame, *, by: Sequence[str] = ()) -> pd.DataFrame:
    """Summarise forecast errors per model.

    Only rows with finite predictions from **every** model are scored. Otherwise a model that
    skips difficult rows would look better than one that attempts them.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Output of :func:`shipcast.backtest.run_backtest`. Columns added to it,
        such as a customer group, must have the same value for every model.
    by : sequence of str
        Additional grouping columns, e.g. ``["lead"]`` or a customer group.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``by`` and ``model`` with columns

        - ``mae``: mean absolute error
        - ``wape``: sum of absolute errors / sum of absolute actuals
        - ``bias``: sum of (prediction - actual) / sum of absolute actuals;
          positive means over-forecasting
        - ``n_scored``, ``n_total``: rows scored and rows available

        ``wape`` and ``bias`` are NaN if all actuals are zero, and every error
        is NaN if no row is scored.

    Raises
    ------
    InvalidInputError
        If required columns are missing, ``by`` includes ``model``, or a model
        has multiple predictions for the same row.
    """
    by = list(by)
    required = {"origin", "lead", "model", "y_true", "y_pred", *by}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise InvalidInputError(f"predictions is missing columns: {missing}")
    if "model" in by:
        raise InvalidInputError("'model' is always a grouping column; remove it from by")

    row_id = [c for c in predictions.columns if c not in {"model", "y_true", "y_pred"}]
    # 중복 예측이 다른 모델의 누락을 가리면 공통 행 수가 부풀려진다.
    if predictions.duplicated([*row_id, "model"]).any():
        raise InvalidInputError("duplicate predictions for the same row and model")
    predicted = np.isfinite(predictions["y_pred"])
    n_predicted = predicted.groupby(
        [predictions[c] for c in row_id], observed=True, dropna=False
    ).transform("sum")
    # 모델 수와 비교한다: 행 자체가 없는 모델도 예측하지 못한 것으로 센다.
    comparable = n_predicted == predictions["model"].nunique()

    error = (predictions["y_pred"] - predictions["y_true"]).where(comparable)
    parts = pd.DataFrame(
        {
            "abs_error": error.abs(),
            "error": error,
            "abs_actual": predictions["y_true"].abs().where(comparable),
        }
    )
    # 이름이 아니라 값으로 묶는다: by 컬럼 이름이 parts의 컬럼과 같아도 덮어쓰이지 않는다.
    grouped = parts.groupby([predictions[c] for c in [*by, "model"]], observed=True, dropna=False)
    total = grouped[["abs_error", "error", "abs_actual"]].sum(min_count=1)
    denominator = total["abs_actual"].where(total["abs_actual"] > 0)
    return pd.DataFrame(
        {
            "mae": grouped["abs_error"].mean(),
            "wape": total["abs_error"] / denominator,
            "bias": total["error"] / denominator,
            "n_scored": grouped["abs_error"].count(),
            "n_total": grouped.size(),
        }
    )
