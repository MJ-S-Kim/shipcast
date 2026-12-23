"""Run a complete backtest on synthetic data.

The numbers only show that the pipeline works. They are not a performance claim.
"""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from shipcast.backtest import (
    PanelSchema,
    PlanSource,
    from_column,
    naive,
    run_backtest,
    score,
    seasonal_naive,
)

CONFIG = Path(__file__).parents[1] / "config" / "example_synthetic.toml"


def make_synthetic(
    cfg: dict, schema: PanelSchema, plan_cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create seasonal shipments and plans whose later versions are more accurate."""
    rng = np.random.default_rng(cfg["seed"])
    months = pd.date_range(cfg["start"], periods=cfg["n_periods"], freq=schema.freq)
    panel = pd.MultiIndex.from_product(
        [cfg["products"], cfg["customer_groups"], months], names=list(schema.keys)
    ).to_frame(index=False)
    season = np.sin(2 * np.pi * panel[schema.time].dt.month / cfg["season_length"])
    noise = rng.normal(0, cfg["noise_sd"], len(panel))
    panel[schema.target] = (cfg["base_level"] + cfg["season_amplitude"] * season + noise).clip(
        lower=0
    )

    (value,) = plan_cfg["values"]
    versions = []
    for version in cfg["plan_versions"]:
        plan = panel[list(schema.keys)].copy()
        plan[plan_cfg["published_at"]] = plan[schema.time] - pd.DateOffset(
            months=version["months_before"]
        )
        plan[value] = panel[schema.target] + rng.normal(0, version["error_sd"], len(panel))
        versions.append(plan)
    return panel, pd.concat(versions, ignore_index=True)


def main() -> None:
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    schema = PanelSchema(**{**cfg["schema"], "series": tuple(cfg["schema"]["series"])})
    panel, plan_versions = make_synthetic(cfg["synthetic"], schema, cfg["plans"])
    bt = cfg["backtest"]
    (plan_column,) = cfg["plans"]["values"]

    predictions = run_backtest(
        panel,
        {
            "naive": naive(schema),
            "seasonal_naive": seasonal_naive(schema, season_length=bt["season_length"]),
            "current_plan": from_column(plan_column),
        },
        schema,
        horizon=bt["horizon"],
        min_train=bt["min_train"],
        step=bt["step"],
        plans=PlanSource(
            data=plan_versions,
            published_at=cfg["plans"]["published_at"],
            values=tuple(cfg["plans"]["values"]),
            # Months are stamped on their first day; forecasts are made after the month closes.
            as_of=lambda origin: origin + pd.offsets.MonthEnd(0),
        ),
    )
    print("[synthetic] Overall")
    print(score(predictions).round(3), end="\n\n")
    print("[synthetic] By lead (months ahead)")
    print(score(predictions, by=["lead"]).round(3))


if __name__ == "__main__":
    main()
