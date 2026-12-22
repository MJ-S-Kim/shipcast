"""Error summaries computed on rows every model can be compared on."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from shipcast.exceptions import InvalidInputError


def score(predictions: pd.DataFrame, *, by: Sequence[str] = ()) -> pd.DataFrame:
    """Summarise forecast errors per model.

    Only rows predicted by **every** model are scored. Otherwise a model that
    skips difficult rows would look better than one that attempts them.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Output of :func:`shipcast.backtest.run_backtest`.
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
    """
    by = list(by)
    required = {"origin", "lead", "model", "y_true", "y_pred", *by}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise InvalidInputError(f"predictions is missing columns: {missing}")
    if "model" in by:
        raise InvalidInputError("'model' is always a grouping column; remove it from by")

    row_id = [c for c in predictions.columns if c not in {"model", "y_true", "y_pred"}]
    predicted = np.isfinite(predictions["y_pred"])
    comparable = predicted.groupby([predictions[c] for c in row_id]).transform("all")

    error = (predictions["y_pred"] - predictions["y_true"]).where(comparable)
    parts = predictions[[*by, "model"]].assign(
        abs_error=error.abs(),
        error=error,
        abs_actual=predictions["y_true"].abs().where(comparable),
    )
    grouped = parts.groupby([*by, "model"])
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
