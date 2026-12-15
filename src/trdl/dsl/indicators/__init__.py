"""Pure-Polars indicator primitives for the DSL (spec M2 §5, §6).

Modules know nothing about the AST; the compiler wires AST nodes to them via the registry.
`timeseries`: per-sid window functions (staleness rule P-3, price space §6).
"""

from trdl.dsl.indicators import timeseries

__all__ = ["timeseries"]
