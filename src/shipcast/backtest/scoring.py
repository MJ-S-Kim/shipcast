"""Error summaries computed on rows every model can be compared on."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from shipcast.exceptions import InvalidInputError


def score(predictions: pd.DataFrame, *, by: Sequence[str] = ()) -> pd.DataFrame:
    """Summarize forecast errors per model.

    Only rows with finite predictions from **every** model are scored.
    Otherwise, a model that skips difficult rows would look better than one that
    attempts them.

    Args:
        predictions: Output of :func:`shipcast.backtest.run_backtest`. Columns
            added to it, such as a customer group, must have the same value for
            every model.
        by: Additional grouping columns, such as ``["lead"]``.

    Returns:
        Error table indexed by ``by`` and ``model``, with the following columns.

        - ``mae``: mean absolute error.
        - ``wape``: sum of absolute errors divided by sum of absolute actuals.
        - ``bias``: sum of errors (prediction minus actual) divided by sum of
          absolute actuals. Positive means over-forecasting.
        - ``n_scored``: number of rows scored.
        - ``n_total``: number of rows available.

        ``wape`` and ``bias`` are NaN if all scored actuals are zero. All three
        errors are NaN if no row is scored.

    Raises:
        InvalidInputError: If required columns are missing, ``by`` includes
            ``model``, or a model has several predictions for the same row.

    Examples:
        >>> import pandas as pd
        >>> from shipcast.backtest import score
        >>> predictions = pd.DataFrame(
        ...     {
        ...         "product": ["A", "B"],
        ...         "origin": pd.Timestamp("2026-01-01"),
        ...         "lead": 1,
        ...         "model": "naive",
        ...         "y_true": [10.0, 30.0],
        ...         "y_pred": [12.0, 24.0],
        ...     }
        ... )
        >>> errors = score(predictions).loc["naive"]
        >>> float(errors["wape"]), float(errors["bias"])
        (0.2, -0.1)
    """
    by = list(by)
    required = {"origin", "lead", "model", "y_true", "y_pred", *by}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise InvalidInputError(f"predictions is missing columns: {missing}")
    if "model" in by:
        raise InvalidInputError("'model' is always a grouping column; remove it from by")

    row_id = [c for c in predictions.columns if c not in {"model", "y_true", "y_pred"}]
    # A duplicate from one model would hide a missing prediction from another.
    if predictions.duplicated([*row_id, "model"]).any():
        raise InvalidInputError("duplicate predictions for the same row and model")
    predicted = np.isfinite(predictions["y_pred"])
    n_predicted = predicted.groupby(
        [predictions[c] for c in row_id], observed=True, dropna=False
    ).transform("sum")
    # Compare with the number of models so that an absent row counts as not predicted.
    comparable = n_predicted == predictions["model"].nunique()

    error = (predictions["y_pred"] - predictions["y_true"]).where(comparable)
    parts = pd.DataFrame(
        {
            "abs_error": error.abs(),
            "error": error,
            "abs_actual": predictions["y_true"].abs().where(comparable),
        }
    )
    # Group by values, not names: a by column may share its name with a column of parts.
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
