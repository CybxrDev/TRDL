"""`CompiledStrategy`: a checked, compiled rule as a `PanelStrategy` (spec M2 §1, §3.1, §8.1,
P-5, P-6).

`load_rule(path_or_text, overrides, allow_off_grid)` runs parse → check (overrides validated
on the param grid) → desugar → compile, and wraps the `CompiledPlan`.

Invariants.

* **Identity (P-5).** `name = "dsl"`, `version = "dsl-v1"`, `rule_text = canonical_body`
  (metadata and comments excluded), `params` = resolved param values (plus
  `"_off_grid": True` when an override is off the grid). So the M1 `strategy_hash` of a
  `CompiledStrategy` equals `canonical.dsl_strategy_hash`, and renaming the rule or editing a
  comment leaves it unchanged. The rule's display name is `display_name`.
* **Series breaks (D-044, D-049).** A row is ineligible (`u = c = e = false`, `u_excl` and
  `score` null) while the rule's lookback would span a missed-split candidate: some bar among
  the sid's last `lookback_bars` bars (incl. t) has `suspect_ca`. A candidate on the window's
  first bar is fine (the window starts on the new basis), exactly the M1 `bars.features`
  rule. `lookback_bars` = max resolved warmup of the plan's nodes ("any window"), so
  `sma(20)` gives 19 and the mask equals M1's null `sma20_tr`/`adv20_usd`. Top-N is applied
  after masking. `x`, distances and `size_frac` are not masked (exits keep working).
* **No lookahead.** The mask at t reads `suspect_ca` of bars ≤ t only; everything else is the
  compiled plan's (lookback-only) output.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import polars as pl

from trdl.config import EngineConfig
from trdl.dsl import ast as A
from trdl.dsl.canonical import (
    DSL_STRATEGY_NAME,
    DSL_STRATEGY_VERSION,
    canonical_body,
    canonical_full,
    rule_body_hash,
)
from trdl.dsl.check import CheckReport, check
from trdl.dsl.compile import CompiledPlan, compile_rule
from trdl.dsl.errors import Diagnostic
from trdl.dsl.lexer import decode_source
from trdl.dsl.parser import parse
from trdl.engine.bars import FEATURE_COLUMNS
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
)

SUSPECT_COLUMN = "suspect_ca"
ENGINE_FRAME_COLUMNS: frozenset[str] = frozenset(
    (*FEATURE_COLUMNS, "ticker", "src", "type", "identity_uncertain",
     "open_sa", "high_sa", "low_sa", "volume_sa")
)  # fmt: skip
"""Columns the engine's strategy frame provides (`SimInputs.from_chunk`: `bars.features` +
the adjusted bar columns of `bars.adjust` (`*_sa`) + PIT ticker/attributes)."""

_DEFAULT_CFG = EngineConfig()


@dataclass(frozen=True)
class _Source:
    text: str
    path: Path | None


def _read(path_or_text: str | bytes | Path) -> _Source:
    """A `Path`, or a one-line `str` naming an existing file, is read; else it is rule text."""
    if isinstance(path_or_text, Path):
        return _Source(decode_source(path_or_text.read_bytes()), path_or_text)
    if isinstance(path_or_text, str) and "\n" not in path_or_text:
        p = Path(path_or_text)
        if p.suffix == ".trdl" or p.is_file():
            return _Source(decode_source(p.read_bytes()), p)
    return _Source(decode_source(path_or_text), None)


class CompiledStrategy:
    """`PanelStrategy` over a `CompiledPlan` (see module docstring for the invariants)."""

    name: str = DSL_STRATEGY_NAME
    version: str = DSL_STRATEGY_VERSION

    def __init__(
        self,
        rule: A.Rule,
        report: CheckReport,
        source: str,
        *,
        path: Path | None = None,
        feature_max_span_sessions: int = _DEFAULT_CFG.feature_max_span_sessions,
    ) -> None:
        self.plan: CompiledPlan = compile_rule(rule, report)
        self.report = report
        self.source_text = source
        self.path = path
        self.display_name = rule.name
        self.rule_text = canonical_body(rule, source)
        self.canonical_full = canonical_full(rule, source)
        self.rule_body_hash = rule_body_hash(rule, source)
        self.warmup_bars = report.warmup_bars
        self.warmup_sessions = report.warmup_sessions(feature_max_span_sessions)
        self.lookback_bars = max((n.warmup for n in self.plan.dag.nodes), default=0)
        self._params: Mapping[str, Any] = MappingProxyType(report.resolved_params())

    # ------------------------------------------------------------------ identity
    @property
    def params(self) -> Mapping[str, Any]:
        """Resolved param values (sorted), plus `_off_grid: True` when an override is off-grid."""
        return self._params

    @property
    def off_grid(self) -> bool:
        return self.report.off_grid

    @property
    def warnings(self) -> list[Diagnostic]:
        return self.report.warnings

    @property
    def data_notes(self) -> Counter[str]:
        """The plan's run data notes (SIC `sic_rows_*`), read by the engine's restatement hook
        into `metrics["data_notes"]`; empty for rules that read no SIC and restate nothing."""
        return self.plan.data_notes

    def chunk_notes(self, ctx: PanelContext) -> dict[str, int]:
        return self.plan.chunk_notes(ctx)

    def record_chunk_notes(self, ctx: PanelContext, notes: Mapping[str, int]) -> None:
        self.plan.record_chunk_notes(ctx, notes)

    def reset_data_notes(self) -> None:
        self.plan.reset_data_notes()

    def data_note_lines(self, notes: Mapping[str, int]) -> list[str]:
        return self.plan.data_note_lines(notes)

    # ------------------------------------------------------------------ engine checks
    @property
    def required_columns(self) -> frozenset[str]:
        """Chunk columns `prepare` reads (plan inputs plus `suspect_ca`, D-049)."""
        return self.plan.required_columns | {SUSPECT_COLUMN}

    def validate(self, cfg: EngineConfig) -> None:
        """Raise `ValueError` if the engine's frame/config cannot feed this rule: warm-up too
        short for the engine's features (left-truncation invariance of `suspect_ca` and the
        windows), or the plan reads columns the engine's strategy frame lacks."""
        need = cfg.feature_max_span_sessions - 1
        if self.warmup_sessions < need:
            raise ValueError(
                f"warmup_sessions={self.warmup_sessions} < feature_max_span_sessions - 1 = "
                f"{need}; reload the rule with feature_max_span_sessions="
                f"{cfg.feature_max_span_sessions}"
            )
        missing = self.required_columns - ENGINE_FRAME_COLUMNS
        if missing:
            raise ValueError(
                f"rule {self.display_name!r} needs columns the engine frame lacks: "
                f"{sorted(missing)}"
            )

    # ------------------------------------------------------------------ panel
    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        """`PANEL_COLUMNS`, one row per chunk row, sorted by (session, sid); D-049 applied."""
        return self._prepare(chunk, ctx, state_inputs=False)

    def prepare_with_state(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        """`prepare` plus the `_st_*` columns (`state_columns`) that `state_exit` reads; the
        engine keeps them on the `held` rows (§8.3)."""
        return self._prepare(chunk, ctx, state_inputs=True)

    @property
    def state_columns(self) -> tuple[str, ...]:
        return self.plan.state_columns

    def _prepare(self, chunk: pl.DataFrame, ctx: PanelContext, *, state_inputs: bool):
        if SUSPECT_COLUMN not in chunk.columns:
            raise ValueError(f"chunk lacks column {SUSPECT_COLUMN!r} (D-044/D-049)")
        panel = self.plan.prepare(chunk, ctx, state_inputs=state_inputs)
        if self.lookback_bars < 1:
            return panel
        broken = self._broken(chunk)
        if broken.height == 0:
            return panel
        return self._mask(panel, broken)

    def _broken(self, chunk: pl.DataFrame) -> pl.DataFrame:
        """(sid, session) rows whose last `lookback_bars` bars (incl. t) hold a suspect."""
        n = self.lookback_bars
        brk = pl.col(SUSPECT_COLUMN).fill_null(False).cast(pl.Int64).cum_sum().over("sid")
        return (
            chunk.select(
                pl.col("sid").cast(pl.Utf8),
                pl.col("session").cast(pl.Date),
                pl.col(SUSPECT_COLUMN),
            )
            .sort(["sid", "session"])
            .with_columns(brk.alias("_brk"))
            .filter(pl.col("_brk") - pl.col("_brk").shift(n).over("sid").fill_null(0) > 0)
            .select("sid", "session", pl.lit(True).alias("_broken"))
        )

    def _mask(self, panel: pl.DataFrame, broken: pl.DataFrame) -> pl.DataFrame:
        cols = panel.columns
        out = panel.join(broken, on=["sid", "session"], how="left", maintain_order="left")
        ok = pl.col("_broken").is_null()
        out = out.with_columns(
            (pl.col("u") & ok).alias("u"),
            pl.when(ok).then(pl.col("u_excl")).alias("u_excl"),
            (pl.col("c") & ok).alias("c"),
            pl.when(ok & pl.col("c")).then(pl.col("score")).alias("score"),
        )
        out = _reselect(out, ("c", "score", "e"), self.plan.top_n)
        if "c_s" in cols:  # short leg (M7 §3): same mask, its own top-N
            out = out.with_columns(
                (pl.col("c_s") & ok).alias("c_s"),
                pl.when(ok & pl.col("c_s")).then(pl.col("score_s")).alias("score_s"),
            )
            out = _reselect(out, ("c_s", "score_s", "e_s"), self.plan.top_n_short)
        return out.select(cols).cast(PANEL_COLUMNS)  # type: ignore[arg-type]

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        """Stateful residual of `exit.when` on `held` (panel rows + `_st_*` + state columns)."""
        return self.plan.state_exit(held)

    # ------------------------------------------------------------------ specs
    def exit_spec(self) -> ExitSpec:
        return self.plan.exit_spec()

    def sizing_spec(self) -> SizingSpec:
        return self.plan.sizing_spec()

    def portfolio_spec(self) -> PortfolioSpec:
        return self.plan.portfolio_spec()

    def explain(self) -> str:
        head = (
            f"rule: {self.display_name} body_hash={self.rule_body_hash[:12]} "
            f"warmup_sessions={self.warmup_sessions} lookback_bars={self.lookback_bars} "
            f"(D-049 series-break mask)\n"
        )
        return head + self.plan.explain()

    def __repr__(self) -> str:
        return f"CompiledStrategy({self.display_name!r}, params={dict(self.params)})"


def _reselect(out: pl.DataFrame, names: tuple[str, str, str], top_n: int | None) -> pl.DataFrame:
    """Re-select one leg's top-N among its remaining candidates (ties by sid, as compiled)."""
    c, score, e = names
    if top_n is None:
        return out.with_columns(pl.col(c).alias(e))
    ranked = (
        out.filter(c)
        .select("sid", "session", score)
        .sort(["session", score, "sid"])
        .with_columns((pl.int_range(pl.len()).over("session") < top_n).alias("_e"))
        .select("sid", "session", "_e")
    )
    out = out.join(ranked, on=["sid", "session"], how="left", maintain_order="left")
    return out.with_columns(pl.col("_e").fill_null(False).alias(e)).drop("_e")


def load_rule(
    path_or_text: str | bytes | Path,
    overrides: Mapping[str, str | int | float] | None = None,
    allow_off_grid: bool = False,
    *,
    feature_max_span_sessions: int = _DEFAULT_CFG.feature_max_span_sessions,
) -> CompiledStrategy:
    """Load a rule file (or text): parse, check, compile. Raises `RuleErrors` on parse/check
    errors (incl. an off-grid override without ``allow_off_grid``, E505) and `CompileError`
    for checked forms the compiler cannot express."""
    src = _read(path_or_text)
    rule = parse(src.text)
    report = check(rule, source=src.text, overrides=overrides, off_grid=allow_off_grid)
    report.raise_on_error()
    return CompiledStrategy(
        rule, report, src.text, path=src.path, feature_max_span_sessions=feature_max_span_sessions
    )


__all__ = ["ENGINE_FRAME_COLUMNS", "CompiledStrategy", "load_rule"]
