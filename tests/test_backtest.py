import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from shipcast import InsufficientHistoryError, InvalidInputError
from shipcast.backtest import (
    PanelSchema,
    PlanSource,
    from_column,
    naive,
    rolling_origin_splits,
    run_backtest,
    score,
    seasonal_naive,
    select_snapshot,
)

SCHEMA = PanelSchema(time="month", target="y", series=("item",), freq="MS")


def make_panel(n=8, items=("a", "b")):
    months = pd.date_range("2024-01-01", periods=n, freq="MS")
    return pd.DataFrame(
        [
            {"item": item, "month": m, "y": 100.0 * i + t}
            for i, item in enumerate(items, start=1)
            for t, m in enumerate(months)
        ]
    )


# --- splits


@pytest.mark.parametrize("max_train", [None, 5])
def test_splits_match_sklearn_reference(max_train):
    periods = pd.date_range("2024-01-01", periods=12, freq="MS")
    ours = rolling_origin_splits(periods, horizon=2, min_train=4, step=2, max_train=max_train)
    reference = TimeSeriesSplit(n_splits=4, test_size=2, max_train_size=max_train)
    expected = list(reference.split(np.arange(12)))
    assert len(ours) == len(expected)
    for split, (train, test) in zip(ours, expected, strict=True):
        assert split.train.equals(periods[train])
        assert split.test.equals(periods[test])


def test_last_split_reaches_last_period():
    periods = pd.date_range("2024-01-01", periods=6, freq="MS")
    splits = rolling_origin_splits(periods, horizon=2, min_train=3)
    assert [s.origin.month for s in splits] == [3, 4]
    assert splits[-1].test[-1] == periods[-1]


def test_splits_reject_short_history_and_bad_parameters():
    periods = pd.date_range("2024-01-01", periods=4, freq="MS")
    with pytest.raises(InsufficientHistoryError):
        rolling_origin_splits(periods, horizon=2, min_train=3)
    with pytest.raises(InvalidInputError):
        rolling_origin_splits(periods, horizon=0, min_train=3)
    with pytest.raises(InvalidInputError):
        rolling_origin_splits(periods, horizon=1, min_train=3, max_train=2)
    with pytest.raises(InvalidInputError):
        rolling_origin_splits(periods[::-1], horizon=1, min_train=2)


# --- leakage


def test_forecaster_never_sees_future_actuals_or_undeclared_columns():
    panel = make_panel().assign(secret=1.0, holiday=0)
    schema = PanelSchema(
        time="month", target="y", series=("item",), freq="MS", known_future=("holiday",)
    )

    def spy(history, future):
        assert history["month"].max() < future["month"].min()
        assert list(future.columns) == ["item", "month", "holiday"]
        return np.zeros(len(future))

    run_backtest(panel, {"spy": spy}, schema, horizon=2, min_train=3)


def test_changing_the_future_does_not_change_earlier_predictions():
    panel = make_panel()
    changed = panel.copy()
    changed.loc[changed["month"] >= "2024-07-01", "y"] = 1e6

    def predict(data):
        out = run_backtest(data, {"naive": naive(SCHEMA)}, SCHEMA, horizon=1, min_train=3)
        return out.loc[out["origin"] < "2024-07-01", "y_pred"]

    pd.testing.assert_series_equal(predict(panel), predict(changed))


def test_a_forecaster_mutating_its_input_does_not_affect_the_next():
    def vandal(history, future):
        history["y"] = -1.0
        return np.zeros(len(future))

    panel = make_panel()
    both = run_backtest(
        panel, {"vandal": vandal, "naive": naive(SCHEMA)}, SCHEMA, horizon=1, min_train=3
    )
    alone = run_backtest(panel, {"naive": naive(SCHEMA)}, SCHEMA, horizon=1, min_train=3)
    assert both.loc[both["model"] == "naive", "y_pred"].tolist() == alone["y_pred"].tolist()


# --- plan snapshots


def make_plans():
    target = pd.Timestamp("2024-05-01")
    return pd.DataFrame(
        {
            "item": "a",
            "month": target,
            "published": pd.to_datetime(["2024-03-10", "2024-04-10", "2024-05-20"]),
            "plan": [1.0, 2.0, 3.0],
        }
    )


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [("2024-03-01", []), ("2024-04-09", [1.0]), ("2024-04-10", [2.0]), ("2024-06-01", [3.0])],
)
def test_select_snapshot_uses_latest_known_version(as_of, expected):
    out = select_snapshot(
        make_plans(),
        as_of=pd.Timestamp(as_of),
        published_at="published",
        keys=["item", "month"],
    )
    assert out["plan"].tolist() == expected


def test_select_snapshot_rejects_ambiguous_versions():
    plans = pd.concat([make_plans(), make_plans()])
    with pytest.raises(InvalidInputError):
        select_snapshot(
            plans,
            as_of=pd.Timestamp("2024-06-01"),
            published_at="published",
            keys=["item", "month"],
        )


def test_backtest_joins_the_plan_known_at_each_origin():
    out = run_backtest(
        make_panel(n=5, items=("a",)),
        {"plan": from_column("plan")},
        SCHEMA,
        horizon=2,
        min_train=3,
        plans=PlanSource(
            data=make_plans(),
            published_at="published",
            values=("plan",),
            as_of=lambda origin: origin + pd.offsets.MonthEnd(0),
        ),
    )
    # 3월 말 시점: 4월 계획은 없고, 5월은 3월 10일 버전만 알려져 있다.
    assert np.isnan(out["y_pred"].iloc[0])
    assert out["y_pred"].iloc[1] == 1.0


def test_from_column_refuses_undeclared_column():
    with pytest.raises(InvalidInputError, match="not available"):
        run_backtest(
            make_panel().assign(plan=1.0),
            {"plan": from_column("plan")},
            SCHEMA,
            horizon=1,
            min_train=3,
        )


# --- baselines


def test_naive_repeats_last_actual_over_the_horizon():
    out = run_backtest(
        make_panel(n=6, items=("a",)), {"n": naive(SCHEMA)}, SCHEMA, horizon=3, min_train=3
    )
    assert out["y_pred"].tolist() == [102.0] * 3
    assert out["y_true"].tolist() == [103.0, 104.0, 105.0]
    assert out["lead"].tolist() == [1, 2, 3]


def test_seasonal_naive_wraps_when_horizon_exceeds_season():
    out = run_backtest(
        make_panel(n=7, items=("a",)),
        {"s": seasonal_naive(SCHEMA, season_length=2)},
        SCHEMA,
        horizon=3,
        min_train=4,
    )
    assert out["y_pred"].tolist() == [102.0, 103.0, 102.0]


def test_new_series_gets_nan_from_naive():
    panel = make_panel(n=4)
    panel = panel[(panel["item"] == "a") | (panel["month"] == "2024-04-01")]
    out = run_backtest(panel, {"n": naive(SCHEMA)}, SCHEMA, horizon=1, min_train=3)
    assert out.set_index("item")["y_pred"].isna().to_dict() == {"a": False, "b": True}


# --- runner contract


def test_series_output_is_aligned_by_index():
    def shuffled(history, future):
        return future["month"].dt.month.astype(float).iloc[::-1]

    out = run_backtest(make_panel(), {"m": shuffled}, SCHEMA, horizon=2, min_train=3)
    assert (out["y_pred"] == out["month"].dt.month).all()


def test_wrong_length_output_is_rejected():
    with pytest.raises(InvalidInputError, match="shape"):
        run_backtest(
            make_panel(), {"bad": lambda h, f: np.zeros(1)}, SCHEMA, horizon=2, min_train=3
        )


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d.drop(columns="y"),
        lambda d: d.iloc[:0],
        lambda d: d.assign(month=d["month"].astype(str)),
        lambda d: d.assign(y=np.nan),
        lambda d: pd.concat([d, d]),
        lambda d: d[d["month"] != "2024-03-01"],
    ],
    ids=["missing-column", "empty", "text-time", "null-target", "duplicates", "period-gap"],
)
def test_invalid_panels_are_rejected(corrupt):
    with pytest.raises(InvalidInputError):
        run_backtest(corrupt(make_panel()), {"n": naive(SCHEMA)}, SCHEMA, horizon=1, min_train=3)


# --- scoring


def make_predictions():
    return pd.DataFrame(
        {
            "item": ["a", "b"] * 2,
            "origin": pd.Timestamp("2024-01-01"),
            "lead": 1,
            "model": ["m1", "m1", "m2", "m2"],
            "y_true": [10.0, 30.0, 10.0, 30.0],
            "y_pred": [12.0, 24.0, 10.0, np.nan],
        }
    )


def test_score_values():
    m1 = score(make_predictions().query("model == 'm1'")).loc["m1"]
    assert m1["mae"] == pytest.approx(4.0)
    assert m1["wape"] == pytest.approx(8 / 40)
    assert m1["bias"] == pytest.approx(-4 / 40)


def test_score_compares_models_on_common_rows_only():
    out = score(make_predictions())
    assert out["n_scored"].tolist() == [1, 1]
    assert out["n_total"].tolist() == [2, 2]
    assert out.loc["m1", "wape"] == pytest.approx(0.2)


def test_score_is_nan_when_actuals_are_all_zero():
    out = score(make_predictions().query("model == 'm1'").assign(y_true=0.0))
    assert np.isnan(out.loc["m1", "wape"])
    assert out.loc["m1", "mae"] == pytest.approx(18.0)


def test_score_by_group():
    out = score(make_predictions().query("model == 'm1'"), by=["item"])
    assert out.loc[("b", "m1"), "wape"] == pytest.approx(6 / 30)
