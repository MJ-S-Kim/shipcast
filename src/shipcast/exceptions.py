"""Exceptions raised at the public API boundary."""


class ShipcastError(Exception):
    """Base class for every error raised by this package."""


class InvalidInputError(ShipcastError, ValueError):
    """Input data or parameters violate the documented contract."""


class InsufficientHistoryError(ShipcastError, ValueError):
    """There are too few periods to build a single backtest split."""
