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


@pytest.mark.parametrize("name", ["horizon", "min_train", "step", "max_train"])
def test_split_lengths_must_be_integers(name):
    periods = pd.date_range("2024-01-01", periods=6, freq="D")
    with pytest.raises(InvalidInputError, match=name):
        rolling_origin_splits(periods, **{"horizon": 1, "min_train": 2, name: 2.5})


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


@pytest.mark.parametrize("role", [{"series": ("item", "y")}, {"known_future": ("y",)}])
def test_target_cannot_reach_future_through_the_schema(role):
    schema = PanelSchema(
        **{"time": "month", "target": "y", "series": ("item",), "freq": "MS"} | role
    )
    with pytest.raises(InvalidInputError, match="target"):
        run_backtest(make_panel(), {"n": naive(schema)}, schema, horizon=1, min_train=3)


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
    # At the end of March, April has no plan and only the March 10 version of May is known.
    assert np.isnan(out["y_pred"].iloc[0])
    assert out["y_pred"].iloc[1] == 1.0


def test_string_plan_keys_preserve_panel_categories():
    panel = make_panel(n=5).astype({"item": "category"})

    def forecast(history, future):
        assert future["item"].cat.categories.equals(history["item"].cat.categories)
        return future["plan"]

    out = run_backtest(
        panel,
        {"plan": forecast},
        SCHEMA,
        horizon=1,
        min_train=4,
        plans=PlanSource(make_plans(), "published", ("plan",), lambda origin: origin),
    )
    assert out["y_pred"].iloc[0] == 1.0
    assert np.isnan(out["y_pred"].iloc[1])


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


def test_seasonal_naive_rejects_fractional_length():
    with pytest.raises(InvalidInputError, match="season_length"):
        seasonal_naive(SCHEMA, season_length=1.5)


def test_seasonal_naive_does_not_construct_missing_time_before_training():
    # 02:30 on the day before the history starts does not exist (daylight saving time).
    periods = pd.date_range("2024-03-11 02:30", periods=5, freq="D", tz="America/New_York")
    panel = make_panel(n=5, items=("a",)).assign(month=periods)
    schema = PanelSchema(time="month", target="y", series=("item",), freq="D")
    out = run_backtest(
        panel, {"s": seasonal_naive(schema, season_length=4)}, schema, horizon=2, min_train=3
    )
    assert np.isnan(out["y_pred"].iloc[0])
    assert out["y_pred"].iloc[1] == 100.0


@pytest.mark.parametrize("freq", ["D", "W-MON", "MS"])
@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_seasonal_naive_matches_formula_for_every_freq_and_datetime_unit(freq, unit):
    season, horizon = 3, 7
    periods = pd.date_range("2024-01-01", periods=15, freq=freq, unit=unit)
    panel = pd.DataFrame({"item": "a", "month": periods, "y": np.arange(15.0)})
    schema = PanelSchema(time="month", target="y", series=("item",), freq=freq)
    out = run_backtest(
        panel,
        {"s": seasonal_naive(schema, season_length=season)},
        schema,
        horizon=horizon,
        min_train=4,
    )
    origin = out["origin"].map({p: i for i, p in enumerate(periods)})
    expected = origin + out["lead"] - season * np.ceil(out["lead"] / season)
    assert out["y_pred"].tolist() == expected.tolist()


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


def test_nullable_plan_with_missing_value_becomes_nan():
    plans = make_plans().astype({"plan": "Int64"})
    out = run_backtest(
        make_panel(n=5, items=("a",)),
        {"plan": from_column("plan")},
        SCHEMA,
        horizon=2,
        min_train=3,
        plans=PlanSource(plans, "published", ("plan",), as_of=lambda origin: origin),
    )
    assert out["y_pred"].isna().tolist() == [True, True]


def test_missing_prediction_in_object_array_becomes_nan():
    out = run_backtest(
        make_panel(n=4), {"m": lambda h, f: np.array([pd.NA, 2])}, SCHEMA, horizon=1, min_train=3
    )
    assert np.isnan(out["y_pred"].iloc[0])
    assert out["y_pred"].iloc[1] == 2.0


def test_boolean_index_does_not_match_integer_row_labels():
    def misaligned(history, future):
        return pd.Series([1.0, 2.0], index=[True, False])

    with pytest.raises(InvalidInputError, match="index"):
        run_backtest(make_panel(n=4), {"m": misaligned}, SCHEMA, horizon=1, min_train=3)


def test_category_codes_agree_between_history_and_future():
    # Models using raw codes (xgboost 2.x) would silently predict another item on a mismatch.
    panel = make_panel(n=4, items=("a", "b", "c")).astype({"item": "category"})
    panel = panel[(panel["item"] != "b") | (panel["month"] < "2024-04-01")]

    def by_code(history, future):
        last = history.groupby(history["item"].cat.codes)["y"].last()
        return future["item"].cat.codes.map(last)

    out = run_backtest(panel, {"m": by_code}, SCHEMA, horizon=1, min_train=3)
    assert out.set_index("item")["y_pred"].to_dict() == {"a": 102.0, "c": 302.0}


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


def test_score_excludes_rows_absent_for_one_model():
    out = score(make_predictions().dropna())
    assert out["n_scored"].to_dict() == {"m1": 1, "m2": 1}
    assert out["n_total"].to_dict() == {"m1": 2, "m2": 1}


def test_duplicate_prediction_cannot_replace_an_absent_model():
    predictions = make_predictions().iloc[[0, 1, 2, 1]]
    with pytest.raises(InvalidInputError, match="duplicate"):
        score(predictions)


def test_score_keeps_rows_with_a_null_attribute():
    predictions = make_predictions().query("model == 'm1'").assign(group=["x", None])
    assert score(predictions).loc["m1", "n_scored"] == 2
    assert score(predictions, by=["group"])["n_total"].tolist() == [1, 1]


def test_score_by_categorical_omits_unused_categories():
    predictions = make_predictions().query("model == 'm1'")
    predictions["item"] = pd.Categorical(predictions["item"], categories=["a", "b", "unused"])
    assert len(score(predictions, by=["item"])) == 2


def test_score_is_nan_when_actuals_are_all_zero():
    out = score(make_predictions().query("model == 'm1'").assign(y_true=0.0))
    assert np.isnan(out.loc["m1", "wape"])
    assert out.loc["m1", "mae"] == pytest.approx(18.0)


def test_score_by_group():
    out = score(make_predictions().query("model == 'm1'"), by=["item"])
    assert out.loc[("b", "m1"), "wape"] == pytest.approx(6 / 30)


def test_score_by_column_named_like_an_internal_one():
    predictions = make_predictions().query("model == 'm1'").rename(columns={"item": "error"})
    out = score(predictions, by=["error"])
    assert out["mae"].to_dict() == {("a", "m1"): 2.0, ("b", "m1"): 6.0}
