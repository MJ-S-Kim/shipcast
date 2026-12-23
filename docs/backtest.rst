Backtest
========

.. currentmodule:: shipcast.backtest

Running a backtest
------------------

.. autofunction:: run_backtest

.. autofunction:: score

Describing the data
-------------------

.. autoclass:: PanelSchema
   :members: keys

.. autoclass:: PlanSource

.. autodata:: shipcast.backtest.schema.Forecaster
   :no-value:

Baselines
---------

.. autofunction:: naive

.. autofunction:: seasonal_naive

.. autofunction:: from_column

Building blocks
---------------

.. autofunction:: rolling_origin_splits

.. autoclass:: Split
   :members: origin

.. autofunction:: select_snapshot
