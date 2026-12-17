"""TRDL rule language (M2). `load_rule(path|text, overrides)` -> `CompiledStrategy`."""

from trdl.dsl.strategy import CompiledStrategy, load_rule

__all__ = ["CompiledStrategy", "load_rule"]
