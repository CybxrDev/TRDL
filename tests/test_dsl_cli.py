"""T-CLI-1 (M2 §13, §15): `trdl rule check|fmt|hash|explain|backtest`, and the
end-to-end T-EQ-1 check: `rule backtest rules/examples/sma_dip.trdl` writes the same
`trades.csv`/`equity.csv` as `backtest sma-dip` on the M1 E2E fixture. Synthetic data only."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from synth import SynthMarket
from test_e2e import N_SESSIONS, _market

from trdl.cli import main
from trdl.config import EngineConfig, Settings
from trdl.dsl import load_rule
from trdl.dsl.canonical import canonical_full, dsl_strategy_hash, rule_body_hash
from trdl.dsl.parser import parse
from trdl.strategies import strategy_hash

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "rules" / "examples"
NAMES = sorted(p.name for p in EXAMPLES.glob("*.trdl"))
SMA = EXAMPLES / "sma_dip.trdl"
BAD = "name: x\n\nentry: close < smaa(20) * 0.95\nexit: held >= 5d\nsize: 10% of equity\n"


def _run(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    rc = main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


def _fields(out: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in out.splitlines() if ": " in line)


def test_examples_present() -> None:
    assert {
        "sma_dip.trdl",
        "momentum_12_1.trdl",
        "rsi2_meanrev.trdl",
        "gap_down_reversal.trdl",
        "event_8k_stub.trdl",
        "short_overextended.trdl",
    } <= set(NAMES)


# ---------------------------------------------------------------------------- check / hash


@pytest.mark.parametrize("name", NAMES)
def test_rule_check_examples_ok(capsys: pytest.CaptureFixture, name: str) -> None:
    path = EXAMPLES / name
    rc, out, err = _run(capsys, "rule", "check", str(path))
    assert rc == 0, err
    f = _fields(out)
    text = path.read_text()
    assert f["name"] == name.removesuffix(".trdl")
    assert f["rule_body_hash"] == rule_body_hash(parse(text), text)
    assert f["strategy_hash"] == strategy_hash(load_rule(path), EngineConfig())
    assert "error[" not in err


def test_rule_check_event_stub_warns_w104(capsys: pytest.CaptureFixture) -> None:
    rc, _, err = _run(capsys, "rule", "check", str(EXAMPLES / "event_8k_stub.trdl"))
    assert rc == 0
    assert "warning[W104]" in err


def test_rule_check_sma_dip_summary(capsys: pytest.CaptureFixture) -> None:
    rc, out, _ = _run(capsys, "rule", "check", str(SMA))
    assert rc == 0
    f = _fields(out)
    assert f["warmup"] == "19 bars, 30 sessions"
    assert f["grid_size"] == str(9 * 7 * 7)
    assert "param dip = 0.95 (grid 9)" in out


def test_rule_check_errors_on_stderr_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture):
    bad = tmp_path / "bad.trdl"
    bad.write_text(BAD)
    rc, out, err = _run(capsys, "rule", "check", str(bad))
    assert rc == 2
    assert out == ""
    assert f"{bad}:3:16: error[E301]" in err
    assert "1 error" in err


def test_rule_check_missing_file_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc, _, err = _run(capsys, "rule", "check", str(tmp_path / "nope.trdl"))
    assert rc == 2 and "cannot read" in err


def test_rule_params_override_malformed_and_off_grid(capsys: pytest.CaptureFixture) -> None:
    assert _run(capsys, "rule", "check", str(SMA), "--param", "dip")[0] == 2
    rc, _, err = _run(capsys, "rule", "check", str(SMA), "--param", "dip=0.931")
    assert rc == 2 and "error[E502]" in err
    rc, out, _ = _run(capsys, "rule", "check", str(SMA), "--param", "dip=0.931", "--off-grid")
    assert rc == 0 and "OFF-GRID" in out
    rc, out, _ = _run(capsys, "rule", "check", str(SMA), "--param", "dip=0.93")
    assert rc == 0 and "param dip = 0.93 (grid 9)" in out


def test_rule_hash_matches_library(capsys: pytest.CaptureFixture) -> None:
    text = SMA.read_text()
    rc, out, _ = _run(capsys, "rule", "hash", str(SMA), "--param", "tp=8%")
    assert rc == 0
    f = _fields(out)
    assert f["rule_body_hash"] == rule_body_hash(parse(text), text)
    cs = load_rule(SMA, {"tp": "8%"})
    params = {k: v for k, v in cs.params.items() if k != "_off_grid"}
    assert f["strategy_hash"] == dsl_strategy_hash(cs.rule_text, params, EngineConfig())
    rc, out2, _ = _run(capsys, "rule", "hash", str(SMA))
    assert _fields(out2)["rule_body_hash"] == f["rule_body_hash"]  # overrides: same body
    assert _fields(out2)["strategy_hash"] != f["strategy_hash"]  # but a different strategy


# ---------------------------------------------------------------------------- fmt / explain


@pytest.mark.parametrize("name", NAMES)
def test_rule_fmt_prints_canonical_full(capsys: pytest.CaptureFixture, name: str) -> None:
    text = (EXAMPLES / name).read_text()
    rc, out, _ = _run(capsys, "rule", "fmt", str(EXAMPLES / name))
    assert rc == 0
    assert out == canonical_full(parse(text), text)


def test_rule_fmt_write_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    f = tmp_path / "sma_dip.trdl"
    shutil.copy(SMA, f)
    before_hash = rule_body_hash(parse(f.read_text()), f.read_text())
    rc, out, _ = _run(capsys, "rule", "fmt", str(f), "--write")
    assert rc == 0 and out.startswith("formatted")
    first = f.read_text()
    assert rule_body_hash(parse(first), first) == before_hash
    rc, out, _ = _run(capsys, "rule", "fmt", str(f), "--write")
    assert rc == 0 and out.startswith("unchanged") and f.read_text() == first
    assert [p.name for p in tmp_path.iterdir()] == ["sma_dip.trdl"]  # no temp file left


def test_rule_fmt_error_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    bad = tmp_path / "bad.trdl"
    bad.write_text("name: x\nentry: close <\n")
    rc, out, err = _run(capsys, "rule", "fmt", str(bad))
    assert rc == 2 and out == "" and "error[" in err


def test_rule_explain(capsys: pytest.CaptureFixture) -> None:
    rc, out, _ = _run(capsys, "rule", "explain", str(EXAMPLES / "rsi2_meanrev.trdl"))
    assert rc == 0
    assert out.startswith("rule: rsi2_meanrev") and "plan:" in out and "atr(14)" in out


# ---------------------------------------------------------------------------- backtest


@pytest.fixture
def e2e(settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> SynthMarket:
    m = _market()
    m.write_raw_root(raw_root)
    m.write_api_source(settings.data_dir / "raw_api")
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["build", "all"]) == 0
    return m


def test_t_eq_1_cli_rule_backtest_equals_m1_on_e2e_fixture(
    e2e: SynthMarket, capsys: pytest.CaptureFixture
) -> None:
    s = e2e.sessions
    span = ["--start", s[45].isoformat(), "--end", s[N_SESSIONS - 1].isoformat(), "--no-costs"]
    rc, out, err = _run(capsys, "backtest", "sma-dip", *span, "--family", "e2e")
    assert rc == 0, err
    m1_dir = Path(_fields(out)["run_dir"])
    rc, out, err = _run(capsys, "rule", "backtest", str(SMA), *span)
    assert rc == 0, err
    f = _fields(out)
    dsl_dir = Path(f["run_dir"])
    assert f["family"].startswith("sma_dip ")  # default family = display name
    assert f["trades"].startswith("4 ")
    for name in ("trades.csv", "equity.csv"):
        assert (dsl_dir / name).read_bytes() == (m1_dir / name).read_bytes(), name
    text = SMA.read_text()
    assert (dsl_dir / "rule.trdl").read_text() == text
    assert (dsl_dir / "rule.canonical.trdl").read_text() == canonical_full(parse(text), text)
    for name in ("trades.md", "events.csv", "summary.md"):
        assert (dsl_dir / name).is_file()
    assert main(["runs", "verify", "--deep"]) == 0


def test_rule_backtest_event_rule_exit_2(e2e: SynthMarket, capsys: pytest.CaptureFixture):
    s = e2e.sessions
    span = ["--start", s[45].isoformat(), "--end", s[N_SESSIONS - 1].isoformat()]
    rc, _, err = _run(capsys, "rule", "backtest", str(EXAMPLES / "event_8k_stub.trdl"), *span)
    assert rc == 2
    assert "event data unavailable" in err


def test_rule_backtest_rule_error_and_usage(tmp_path: Path, capsys: pytest.CaptureFixture):
    bad = tmp_path / "bad.trdl"
    bad.write_text(BAD)
    rc, _, err = _run(capsys, "rule", "backtest", str(bad), "--period", "dev")
    assert rc == 2 and "error[E301]" in err
    rc, _, err = _run(capsys, "rule", "backtest", str(SMA))
    assert rc == 2 and "--period" in err
