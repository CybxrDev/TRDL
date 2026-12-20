"""D-075 sleeve capital (L1) and clean member-compile refusals (L2) for ensembles.

L1: every sleeve runs at the full sleeve capital (default $100k, `--sleeve-capital`), the
ensemble return is the (weight-drifted) weighted sum of sleeve returns, and the ensemble's
trades / P&L are reported in ensemble units. L2: `trdl ensemble check|hash` report a member
compile refusal (E604) as a diagnostic, never a traceback, and still print `ensemble_hash`.
Synthetic data only; run logs live under the tmp settings."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
from test_engine import clean
from test_eval_ensemble import _ens_text, _register, _write_rules, world  # noqa: F401

from trdl import cli
from trdl.config import EngineConfig, Settings
from trdl.dsl.compile import CompileError
from trdl.dsl.ensemble import (
    CAPITAL_MODEL,
    ensemble_hash,
    ensemble_strategy_hash,
    load_ensemble,
    parse_ensemble,
)
from trdl.dsl.errors import E604, RuleErrors
from trdl.eval.ensemble import (
    EnsembleEvaluator,
    ensemble_unit_trades,
    scale_trade,
    sleeve_returns,
    sleeve_scales,
)

# --------------------------------------------------------------------------- L1 sleeve capital


def _never(settings: Settings, tmp_path: Path, log, weights: str = "fixed (a = 70%, b = 30%)"):
    rules = _write_rules(tmp_path / "never")
    p = tmp_path / "never.trdl-ens"
    p.write_text(_ens_text(rules, weights=weights, rebalance="never"))
    _register(log, p, settings)
    return p


@pytest.fixture
def never_dir(tmp_path: Path) -> Path:
    (tmp_path / "never").mkdir()
    return tmp_path


def test_each_sleeve_gets_full_capital_and_return_is_weighted_sum(
    settings: Settings,
    world,  # noqa: F811
    never_dir: Path,
) -> None:
    _m, _rules, _ens, log = world
    p = _never(settings, never_dir, log)
    ev = EnsembleEvaluator(p, settings, runlog=log, code_version=clean)
    out = ev.run({}, "dev")
    e0 = ev.cfg.initial_cash
    assert e0 == 100_000.0
    comps = [r for r in log.list_runs() if r.run_kind == "component"]
    assert [json.loads(c.engine_config_json)["initial_cash"] for c in comps] == [e0, e0]
    for s in out.sleeves:
        assert s.cfg.initial_cash == e0 and s.equity[0].equity == pytest.approx(e0, rel=0.05)
    # `never`: the ensemble's total return = sum_k w_k x sleeve k's total return
    w = {"a": 0.7, "b": 0.3}
    sleeve_tr = {s.id: s.equity[-1].equity / e0 - 1.0 for s in out.sleeves}
    ens_tr = out.daily["equity"].to_list()[-1] / e0 - 1.0
    assert ens_tr == pytest.approx(math.fsum(w[k] * sleeve_tr[k] for k in w), abs=1e-12)
    # and every day: R_t = sum_k (C_k,t-1 / E_t-1) r_k,t (weighted sum, drifting weights)
    comb = out.combination
    assert comb is not None
    rets = [sleeve_returns([r.equity for r in s.equity], e0) for s in out.sleeves]
    prev_e, prev_c = e0, [w["a"] * e0, w["b"] * e0]
    for i in range(len(comb.sessions)):
        r = math.fsum(prev_c[k] / prev_e * rets[k][i] for k in range(2))
        assert comb.equity[i] / prev_e - 1.0 == pytest.approx(r, abs=1e-12)
        prev_e, prev_c = comb.equity[i], [comb.capital[k][i] for k in range(2)]
    m = json.loads(log.get_run(out.run_id).metrics_json)["ensemble"]
    assert m["capital_model"] == CAPITAL_MODEL and m["sleeve_capital"] == e0


def test_trades_and_pnl_in_ensemble_units(
    settings: Settings,
    world,  # noqa: F811
    never_dir: Path,
) -> None:
    _m, _rules, _ens, log = world
    p = _never(settings, never_dir, log)
    ev = EnsembleEvaluator(p, settings, runlog=log, code_version=clean)
    out = ev.run({}, "dev")
    assert out.combination is not None
    n_sleeve = sum(len(s.trades) for s in out.sleeves)
    assert n_sleeve > 0 and len(out.trades) == n_sleeve
    # `never`: the scale of sleeve k is its fixed weight -> trade money x w_k
    scales = sleeve_scales(out.combination, out.sleeves)
    for k, wk in enumerate((0.7, 0.3)):
        assert all(x == pytest.approx(wk, rel=1e-12) for x in scales[k])
    by_sleeve = ensemble_unit_trades(out.combination, out.sleeves)
    for s, ts, wk in zip(out.sleeves, by_sleeve, (0.7, 0.3), strict=True):
        for raw, t in zip(s.trades, ts, strict=True):
            assert t.net_pnl == pytest.approx(raw.net_pnl * wk, rel=1e-12)
            assert t.entry_commission == pytest.approx(raw.entry_commission * wk, rel=1e-12)
            assert t.shares_entry == pytest.approx(raw.shares_entry * wk, rel=1e-12)
            assert (t.entry_fill, t.net_return_pct) == (raw.entry_fill, raw.net_return_pct)
    # same units: the gap between trade P&L and the equity curve (end-of-period exit costs,
    # the last row is marked pre-exit) is the weighted sum of the sleeves' own gaps
    eq = out.daily["equity"].to_list()
    gap = math.fsum(t.net_pnl for t in out.trades) - (eq[-1] - 100_000.0)
    sleeve_gap = [
        math.fsum(t.net_pnl for t in s.trades) - (s.equity[-1].equity - 100_000.0)
        for s in out.sleeves
    ]
    assert gap == pytest.approx(0.7 * sleeve_gap[0] + 0.3 * sleeve_gap[1], abs=1e-6)
    assert abs(gap) < 1e-3 * 100_000.0
    # trades.csv carries the ensemble-unit numbers; component run dirs keep sleeve units
    import csv

    rows = list(csv.DictReader((out.run_dir / "trades.csv").open()))
    assert [float(r["net_pnl"]) for r in rows] == pytest.approx([t.net_pnl for t in out.trades])
    comp = log.get_run(out.component_run_ids[0])
    from trdl.data.paths import DataPaths

    crow = list(csv.DictReader((DataPaths.from_settings(settings).run_dir(comp.run_id)
                                / "trades.csv").open()))  # fmt: skip
    assert [float(r["net_pnl"]) for r in crow] == pytest.approx(
        [t.net_pnl for t in out.sleeves[0].trades]
    )


def test_scale_trade_fields(settings: Settings, world) -> None:  # noqa: F811
    _m, _rules, ens, log = world
    _register(log, ens, settings)
    out = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean).run({}, "dev")
    t = out.sleeves[0].trades[0]
    u = scale_trade(t, 0.5)
    assert u.gross_pnl == 0.5 * t.gross_pnl and u.exit_commission_and_fees == pytest.approx(
        0.5 * t.exit_commission_and_fees
    )
    assert u.shares_exit == 0.5 * t.shares_exit and u.exit_fill == t.exit_fill
    assert dataclasses.replace(u, **{f: getattr(t, f) for f in (
        "gross_pnl", "net_pnl", "net_pnl_unknown_full_loss", "entry_commission",
        "exit_commission_and_fees", "dividends_cash", "borrow_fee_cash", "resize_cost",
        "shares_entry", "shares_exit", "max_shares")}) == t  # fmt: skip
    # monthly resets: scale differs across resets, trades take their entry-session scale
    assert out.combination is not None
    scales = sleeve_scales(out.combination, out.sleeves)
    sidx = {d: i for i, d in enumerate(out.combination.sessions)}
    for s, ts, sc in zip(out.sleeves, ensemble_unit_trades(out.combination, out.sleeves),
                         scales, strict=True):  # fmt: skip
        for raw, x in zip(s.trades, ts, strict=True):
            assert x.net_pnl == pytest.approx(raw.net_pnl * sc[sidx[raw.entry_session]])


def test_sleeve_capital_option_enters_hash(settings: Settings, world) -> None:  # noqa: F811
    _m, _rules, ens, log = world
    _register(log, ens, settings)
    base = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    big = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean, sleeve_capital=250_000)
    assert big.cfg.initial_cash == 250_000.0
    assert big.strategy_hash() != base.strategy_hash()
    assert big.strategy_hash() == ensemble_strategy_hash(
        big.loaded, dataclasses.replace(EngineConfig(), initial_cash=250_000.0)
    )
    out = big.run({}, "dev")
    assert all(s.cfg.initial_cash == 250_000.0 for s in out.sleeves)
    assert out.daily["equity"].to_list()[0] == pytest.approx(250_000.0, rel=0.05)


def test_cli_sleeve_capital(
    settings: Settings, world, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    _m, rules, ens, _log = world
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    loaded = load_ensemble(ens.read_text(), root=settings.project_root)
    assert cli.main(["ensemble", "hash", str(ens), "--sleeve-capital", "200000"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    want = ensemble_strategy_hash(loaded, EngineConfig(initial_cash=200_000.0))
    assert f"strategy_hash: {want}" in out
    assert cli.main(["ensemble", "hash", str(ens)]) == cli.EXIT_OK
    assert ensemble_strategy_hash(loaded, EngineConfig()) in capsys.readouterr().out
    # ensemble-only flag: a plain rule is refused before anything runs
    rc = cli.main(["eval", "screen", str(rules["a"]), "--sleeve-capital", "200000"])
    assert rc == cli.EXIT_USAGE and "ensemble files" in capsys.readouterr().err
    assert cli.main(["ensemble", "hash", str(ens), "--sleeve-capital", "-5"]) == cli.EXIT_USAGE
    assert "positive finite" in capsys.readouterr().err


# --------------------------------------------------------------------------- L2 compile refusals


def _refuse_compile(monkeypatch: pytest.MonkeyPatch, refused: str = "sma_dip_b") -> None:
    import trdl.dsl.strategy as S

    real = S.load_rule

    def fake(text, *a, **kw):  # type: ignore[no-untyped-def]
        if f"name: {refused}" in str(text):
            raise CompileError("not supported by the engine yet: hedge")
        return real(text, *a, **kw)

    monkeypatch.setattr(S, "load_rule", fake)


def test_load_ensemble_compile_refusal_is_e604(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = _write_rules(tmp_path)
    text = _ens_text(rules)
    _refuse_compile(monkeypatch)
    with pytest.raises(RuleErrors) as ei:
        load_ensemble(text, root=tmp_path)
    assert [d.code for d in ei.value.diagnostics] == [E604]
    assert "member 'b'" in ei.value.diagnostics[0].message
    le = load_ensemble(text, root=tmp_path, compile_members=False)
    assert le.ensemble_hash == ensemble_hash(parse_ensemble(text))
    assert all(lm.strategy is None for lm in le.members)
    with pytest.raises(ValueError, match="compiled members"):
        ensemble_strategy_hash(le, EngineConfig())


@pytest.mark.parametrize("sub", ["check", "hash"])
def test_cli_check_hash_report_compile_refusal(
    sub: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    rules = _write_rules(tmp_path)
    ens = tmp_path / "pair.trdl-ens"
    ens.write_text(_ens_text(rules))
    want = ensemble_hash(parse_ensemble(ens.read_text()))  # the library route (§8)
    assert cli.main(["ensemble", sub, str(ens)]) == cli.EXIT_OK
    assert f"ensemble_hash: {want}" in capsys.readouterr().out  # same hash when compilable
    _refuse_compile(monkeypatch)
    assert cli.main(["ensemble", sub, str(ens)]) == cli.EXIT_USAGE  # no traceback
    cap = capsys.readouterr()
    assert f"ensemble_hash: {want}" in cap.out
    assert "strategy_hash: n/a" in cap.out
    assert "E604" in cap.err and "compile refused" in cap.err and "Traceback" not in cap.err
    # other member errors still refuse without printing a hash
    rules["a"].write_text(rules["a"].read_text().replace("held >= 5d", "held >= 6d"))
    assert cli.main(["ensemble", sub, str(ens)]) == cli.EXIT_USAGE
    cap = capsys.readouterr()
    assert "ensemble_hash" not in cap.out and "E602" in cap.err
