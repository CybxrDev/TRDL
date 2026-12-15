"""Strategies: the `Strategy` protocol (`base`) and registered implementations."""

from __future__ import annotations

from collections.abc import Callable

from trdl.strategies.base import Strategy, strategy_hash
from trdl.strategies.sma_dip import SmaDip

REGISTRY: dict[str, Callable[[], Strategy]] = {"sma-dip": SmaDip}

__all__ = ["REGISTRY", "SmaDip", "Strategy", "strategy_hash"]
