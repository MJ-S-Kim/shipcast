"""Rolling-origin backtesting for panel data."""

from shipcast.backtest.baselines import from_column, naive, seasonal_naive
from shipcast.backtest.runner import run_backtest
from shipcast.backtest.schema import Forecaster, PanelSchema, PlanSource
from shipcast.backtest.scoring import score
from shipcast.backtest.snapshot import select_snapshot
from shipcast.backtest.splits import Split, rolling_origin_splits

__all__ = [
    "Forecaster",
    "PanelSchema",
    "PlanSource",
    "Split",
    "from_column",
    "naive",
    "rolling_origin_splits",
    "run_backtest",
    "score",
    "seasonal_naive",
    "select_snapshot",
]
