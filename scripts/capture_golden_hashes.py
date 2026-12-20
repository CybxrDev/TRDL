"""Capture the golden rule/strategy hashes (spec M7 §1.1/§11 T-HASH-M7).

Run ONCE on the pre-M7 tree:

    uv run python scripts/capture_golden_hashes.py --extract-search --write-corpus --capture

* ``--extract-search`` copies each STRATEGY_SEARCH §2 rule block verbatim to
  ``tests/golden/search/Hxx.trdl`` (H17 has no rule text).
* ``--write-corpus`` writes the generated corpus (``CORPUS`` below) to ``tests/golden/corpus/``.
* ``--capture`` hashes every ``rules/examples/*.trdl`` and ``tests/golden/**/*.trdl`` exactly as
  ``trdl rule check`` does (``rule_body_hash`` and ``strategy_hash`` at default ``EngineConfig()``
  with default params) and writes ``tests/golden/rule_hashes.json`` with the git sha.

Re-running ``--capture`` after an M7 change would silently re-baseline the goldens: it refuses
if the JSON already exists unless ``--force`` is given. Never pass ``--force`` to paper over a
hash change; a changed hash is a bug (or a recorded decision).

* ``--capture-amendments`` (D-071) copies each STRATEGY_SEARCH §7 amended rule block
  (``#### Hxx — amended text (D-…)``) verbatim to ``tests/golden/amended/Hxx.trdl``, checks the
  §7 amendment table (old hash = the golden §2 hash, new hash = the amended text's) and ADDS
  the amended files to ``rule_hashes.json`` with an ``amendments`` history entry. It never
  changes an existing entry (it refuses instead): the §2 texts and hashes stay as history.
* ``--capture-m7-examples`` ADDS ``m7_examples`` to ``rule_hashes.json``: every
  ``rules/examples/m7/*.trdl`` (``rule_body_hash``, ``strategy_hash``) and ``*.trdl-ens``
  (``ensemble_hash``, ``strategy_hash``) at default params / ``EngineConfig()``, with the git
  sha. It refuses to change an existing entry (an edited example is a new file name).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
SEARCH_DOC = ROOT / "specs" / "STRATEGY_SEARCH.md"
OUT = GOLDEN / "rule_hashes.json"
AMENDED = GOLDEN / "amended"

_HEAD = "name: c{i:02d}\n"

# Generated corpus: one rule per M2/M4 key, function and argument form (spec M7 §11 T-HASH-M7).
# Each entry is (file stem, rule body after the `name:` line).
CORPUS: tuple[tuple[str, str], ...] = (
    (
        "fields_bare",
        """universe: price > 5 and dollar_volume > 1M and volume > 100000
entry: close > open and high > low and range_pct < 10% and gap > -5%
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "calendar_ids",
        """universe: price > 5
entry: day_of_week == 1 and month != 12 and day_of_month <= 10 and session_of_month == 1 and days_to_month_end > 3
exit: held >= 3d
size: 10% of equity
""",
    ),
    (
        "ts_smoothing",
        """universe: price > 5
entry: sma(20) > sma(close, 50) and ema(10) > ema(close, 30) and stdev(close, 20) > 0
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_extremes",
        """universe: price > 5
entry: close > highest(20)[1] and low > lowest(low, 10)[2] and high < highest(high, 252)
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_returns",
        """universe: price > 5
entry: return(20) > 5% and log_return(5) < 0.1 and return(0) == 0 and volatility(20) < 0.5
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_osc",
        """universe: price > 5
entry: zscore(close, 20) < -2 and rsi(14) < 30 and atr(14) < close * 5%
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_volume",
        """universe: avg_dollar_volume(20) > 10M and median_dollar_volume(60) > 5M
entry: volume > 3 * avg_volume(50)[1]
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_logic",
        """universe: price > 5
entry: count(close > open, 10) >= 7 and any(gap > 3%, 5) and not all(close > sma(50), 20)
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_cross",
        """universe: price > 5
entry: crosses_above(sma(10), sma(50)) or crosses_below(close, sma(200))
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "ts_days_since_beta",
        """universe: price > 5
entry: days_since(close > highest(252)[1]) > 20 and days_since(gap > 5%, max=60) < 60 and beta(252) < 1
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "elementwise",
        """universe: price > 5
entry: abs(gap) > 2% and sign(return(5)) < 0 and log(1 + return(20)) > 0 and sqrt(volatility(20)) < 1
  rank by max(return(5), return(10)) - min(return(5), return(10)) desc
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "if_else",
        """universe: price > 5
entry: if_else(close > sma(200), return(5) > 0, return(5) > 5%)
  rank by if_else(gap > 0, gap, -gap) desc
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "xs_all",
        """universe: price > 5
entry: percentile(return(20)) > 0.9 and rank(volume) <= 50 and xs_zscore(gap) > 1 and return(5) > xs_mean(return(5)) and return(5) > xs_median(return(5)) and universe_count() > 20
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "of_market",
        """universe: price > 5
entry: of("SPY", close > sma(200)) and market_return(20) > 0 and rel_return(5) > 2%
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "params_all_forms",
        """params:
  a = 20 range 10..30 step 10
  b = 3% range 1%..5% step 2%
  c = 0.5 range 0.25..0.75 step 0.25
  d = 5d range 5d..15d step 5d
  e = -2 range -3..-1 step 1
universe: price > 5
entry: return(a) > b and zscore(close, a) > e
  rank by return(a) * c desc
exit: held >= d
size: 10% of equity
""",
    ),
    (
        "version_desc",
        """version: 3
description: corpus rule with metadata sections
universe: price > 5
entry: close > sma(20)
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "universe_keyed",
        """universe:
  types: CS, ETF
  include_uncertain: yes
  where: price > 5 and avg_dollar_volume(20) > 1M
entry: close > sma(20)
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "universe_tickers",
        """universe:
  tickers: SPY, QQQ, "BRK.B", DIA
entry: session_of_month == 1
exit: held >= 5d
size: 25% of equity
portfolio:
  max_positions: 4
""",
    ),
    (
        "entry_keyed_top",
        """universe: price > 5
entry:
  when: close > sma(200)
  rank: return(126) desc top 15
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: 15
  rebalance: weekly
  hold_rank: 30
""",
    ),
    (
        "exit_keyed_all",
        """universe: price > 5
entry: close > sma(20)
exit:
  stop: 2 * atr(14)
  target: 10%
  trailing: 8%
  max_hold: 20d
  when: close < sma(10) or gain > 15%
size: 10% of equity
""",
    ),
    (
        "exit_sugar_all",
        """universe: price > 5
entry: close > sma(20)
exit: gain > 10% or loss > 5% or drawdown > 7% or held >= 15d
size: 10% of equity
""",
    ),
    (
        "exit_state",
        """universe: price > 5
entry: close > sma(20)
exit:
  when: close < entry_price * 0.9 or close < peak_close * 0.85 or close > trough_close * 2 or held > 10d
size: 10% of equity
""",
    ),
    (
        "size_risk",
        """universe: price > 5
entry: close > sma(20)
exit:
  stop: 3 * atr(20)
size: risk 0.75% of equity
""",
    ),
    (
        "size_target_vol",
        """universe: price > 5
entry: close > sma(20)
exit: held >= 10d
size: target_vol 1% using volatility(20)
""",
    ),
    (
        "portfolio_all",
        """universe: price > 5
entry:
  when: true
  rank: return(252) - return(21) desc top 20
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: 20
  max_position: 8%
  rebalance: monthly
  hold_rank: 40
  max_new_per_day: 5
  max_gross: 90%
  benchmark: QQQ
""",
    ),
    (
        "portfolio_daily",
        """universe: price > 5
entry: rsi(2) < 10
  rank by rsi(2) asc
exit: held >= 3d
size: 5% of equity
portfolio:
  max_positions: 10
  rebalance: daily
  max_new_per_day: 3
""",
    ),
    (
        "short_direction",
        """direction: short
universe: price > 10 and avg_dollar_volume(20) > 25M
entry: rsi(3) > 90 and close < sma(100)
  rank by rsi(3) desc
exit:
  stop: 10%
  target: 5%
  max_hold: 5d
size: 5% of equity
""",
    ),
    (
        "long_direction_explicit",
        """direction: long
universe: price > 5
entry: close > sma(20)
exit: held >= 5d
size: 10% of equity
""",
    ),
    (
        "events_filed",
        """universe: price > 5
entry: filed("10-K", within=5d) and filed("8-K", within=2d, items=["2.02", "7.01"]) and not filed("NT 10-Q", within=10d, amended=true)
exit: held >= 20d
size: 10% of equity
""",
    ),
    (
        "events_insider",
        """universe: price > 3
entry: insider_buy(within=20d, min_value=50000) and not insider_sell(within=20d, min_value=1M, role="ceo_cfo", min_insiders=2, exclude_planned=true)
  rank by insider_count("buy", within=20d, role="director") desc
exit: held >= 40d
size: 5% of equity
""",
    ),
    (
        "events_insider_value",
        """universe: price > 3
entry: insider_value("sell", within=30d, role="officer") > 1M and insider_buy(within=5d, role="any")
exit: held >= 20d
size: 5% of equity
""",
    ),
    (
        "events_days_since",
        """universe: price > 5
entry: days_since_filed("8-K", ["2.02"]) < 5 and days_since_filed("10-Q", max=100) > 30 and days_since_filed("4") < 252
exit: held >= 20d
size: 5% of equity
""",
    ),
    (
        "xbrl_fundamentals",
        """universe: price > 5
entry: fundamental("revenue") > fundamental("revenue", years_ago=1) and fundamental("gross_profit", "q") > 0 and fundamental("net_income", basis="fy") > 0 and fundamental("operating_cash_flow") > fundamental("accruals")
exit: held >= 60d
size: 5% of equity
""",
    ),
    (
        "xbrl_balance_shares",
        """universe: price > 5
entry: balance("total_assets") > balance("total_liabilities") and balance("book_equity", years_ago=1) > 0 and shares_outstanding() < shares_outstanding(years_ago=1)
  rank by balance("book_equity") / (close * shares_outstanding()) desc
exit: held >= 60d
size: 5% of equity
""",
    ),
    (
        "lags_and_units",
        """universe: price > 5 and avg_dollar_volume(20)[1] > 2.5M and volume[1] > 1000
entry: close[1] < close[2] and return(5)[3] > 50bp and gap[1] < 1.5%
exit: held >= 2d
size: 12.5% of equity
""",
    ),
    (
        "bool_ops",
        """universe: price > 5 and not (gap > 20% or gap < -20%)
entry: (close > open and volume > avg_volume(20)) or (close < open and true) and not false
exit: held >= 2d
size: 10% of equity
""",
    ),
    (
        "arith_ops",
        """universe: price > 5
entry: (close - open) / open > 1% and close * 2 > high + low and -return(5) > 0.02
exit: held >= 2d
size: 10% of equity
""",
    ),
)


def extract_search() -> list[Path]:
    """Copy each §2 candidate's first fenced block verbatim (section §2 only)."""
    text = SEARCH_DOC.read_text(encoding="utf-8")
    sec2 = text.split("\n## 2. Candidates", 1)[1].split("\n## 3.", 1)[0]
    parts = re.split(r"^### (H\d\d)\b.*$", sec2, flags=re.M)
    out: list[Path] = []
    for hid, body in zip(parts[1::2], parts[2::2], strict=True):
        m = re.search(r"^```\n(.*?)^```$", body, flags=re.M | re.S)
        if m is None:
            print(f"{hid}: no rule text (skipped)")
            continue
        path = GOLDEN / "search" / f"{hid}.trdl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(m.group(1), encoding="utf-8")
        out.append(path)
    return out


def search_table() -> dict[str, str]:
    """`{Hxx: full rule_body_hash}` from the STRATEGY_SEARCH hash table."""
    text = SEARCH_DOC.read_text(encoding="utf-8")
    return dict(re.findall(r"^\| (H\d\d) \| `([0-9a-f]{64})` \|$", text, flags=re.M))


def _section7() -> str:
    text = SEARCH_DOC.read_text(encoding="utf-8")
    return text.split("\n## 7. Amendments", 1)[1]


def amendment_table() -> dict[str, tuple[str, str, str]]:
    """`{Hxx: (decision, old hash, new hash)}` from the §7 amendment tables."""
    out: dict[str, tuple[str, str, str]] = {}
    sec = _section7()
    heads = list(re.finditer(r"^### Amendments \((D-\d+)\).*$", sec, flags=re.M))
    for i, h in enumerate(heads):
        body = sec[h.end() : heads[i + 1].start() if i + 1 < len(heads) else len(sec)]
        rows = re.findall(r"^\| (H\d\d) \| `([0-9a-f]{64})` \| `([0-9a-f]{64})` \|$", body,
                          flags=re.M)  # fmt: skip
        for hid, old, new in rows:
            out[hid] = (h.group(1), old, new)
    return out


def extract_amendments() -> list[Path]:
    """Copy each §7 amended rule block verbatim to `tests/golden/amended/Hxx.trdl`."""
    out: list[Path] = []
    blocks = re.findall(r"^#### (H\d\d) — amended text \(D-\d+\)\n```\n(.*?)^```$",
                        _section7(), flags=re.M | re.S)  # fmt: skip
    for hid, body in blocks:
        path = AMENDED / f"{hid}.trdl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        out.append(path)
    return out


def capture_amendments() -> None:
    """Add the amended texts to `rule_hashes.json` (append-only; see the module doc)."""
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    rules = doc["rules"]
    history = doc.setdefault("amendments", {})
    extract_amendments()
    for hid, (decision, old, new) in sorted(amendment_table().items()):
        orig = f"tests/golden/search/{hid}.trdl"
        if rules[orig]["rule_body_hash"] != old:
            sys.exit(f"{hid}: §7 old hash {old} != golden {rules[orig]['rule_body_hash']}")
        path = AMENDED / f"{hid}.trdl"
        rel = path.relative_to(ROOT).as_posix()
        got = hashes_of(path)
        if got["rule_body_hash"] != new:
            sys.exit(f"{rel}: hash {got['rule_body_hash']} != §7 table {new}")
        if rel in rules and rules[rel] != got:
            sys.exit(f"{rel}: refusing to change an existing golden entry")
        rules[rel] = got
        history[hid] = {"decision": decision, "original": orig, "amended": rel,
                        "old_rule_body_hash": old, "new_rule_body_hash": new}  # fmt: skip
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(history)} amendments")


def capture_m7_examples() -> None:
    """Add the M7 example hashes to `rule_hashes.json` (append-only; see the module doc)."""
    from trdl.config import EngineConfig
    from trdl.dsl.ensemble import (
        ensemble_hash,
        ensemble_strategy_hash,
        load_ensemble,
        parse_ensemble,
    )

    doc = json.loads(OUT.read_text(encoding="utf-8"))
    entries = doc.setdefault("m7_examples", {})
    for path in sorted((ROOT / "rules" / "examples" / "m7").iterdir()):
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix == ".trdl":
            got = hashes_of(path)
        elif path.suffix == ".trdl-ens":
            text = path.read_text(encoding="utf-8")
            got = {"ensemble_hash": ensemble_hash(parse_ensemble(text)),
                   "strategy_hash": ensemble_strategy_hash(load_ensemble(text, root=ROOT),
                                                           EngineConfig())}  # fmt: skip
        else:
            continue
        if rel in entries and entries[rel] != got:
            sys.exit(f"{rel}: refusing to change an existing golden entry")
        entries[rel] = got
    doc["m7_examples_captured_at_sha"] = _git_sha()
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(entries)} M7 examples")


def write_corpus() -> list[Path]:
    out = []
    for i, (stem, body) in enumerate(CORPUS, start=1):
        path = GOLDEN / "corpus" / f"c{i:02d}_{stem}.trdl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_HEAD.format(i=i) + body, encoding="utf-8")
        out.append(path)
    return out


def rule_files() -> list[Path]:
    files = sorted((ROOT / "rules" / "examples").glob("*.trdl"))
    files += sorted(GOLDEN.rglob("*.trdl"))
    return files


def hashes_of(path: Path) -> dict[str, str]:
    """Hashes exactly as `trdl rule check` prints them (default params, default EngineConfig)."""
    from trdl.config import EngineConfig
    from trdl.dsl.strategy import load_rule
    from trdl.strategies import strategy_hash

    cs = load_rule(path)
    return {
        "rule_body_hash": cs.rule_body_hash,
        "strategy_hash": strategy_hash(cs, EngineConfig()),  # type: ignore[arg-type]
    }


def builtin_hashes() -> dict[str, str]:
    """`strategy_hash` of every registered Python strategy (M1 `sma-dip`) at defaults."""
    from trdl.config import EngineConfig
    from trdl.strategies import REGISTRY, strategy_hash

    return {name: strategy_hash(REGISTRY[name](), EngineConfig()) for name in sorted(REGISTRY)}


def _git_sha() -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "src/trdl/dsl", "src/trdl/strategies",
         "src/trdl/config.py", "src/trdl/hashing.py"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    return sha + (" (dirty: dsl/strategies/config/hashing)" if dirty else "")


def capture(force: bool) -> None:
    if OUT.exists() and not force:
        sys.exit(f"{OUT} exists; refusing to re-baseline (use --force only with a decision)")
    table = search_table()
    rules: dict[str, dict[str, str]] = {}
    for path in rule_files():
        rel = path.relative_to(ROOT).as_posix()
        rules[rel] = hashes_of(path)
        if path.parent.name == "search":
            want = table.get(path.stem)
            if want != rules[rel]["rule_body_hash"]:
                sys.exit(f"{rel}: hash {rules[rel]['rule_body_hash']} != table {want}")
    doc = {
        "captured_at_sha": _git_sha(),
        "note": "pre-M7 golden hashes (T-HASH-M7); default params, default EngineConfig",
        "rules": rules,
        "builtin_strategies": builtin_hashes(),
    }
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rules)} rules")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract-search", action="store_true")
    ap.add_argument("--write-corpus", action="store_true")
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--capture-amendments", action="store_true")
    ap.add_argument("--capture-m7-examples", action="store_true")
    a = ap.parse_args(argv)
    if a.extract_search:
        print(f"extracted {len(extract_search())} search rules")
    if a.write_corpus:
        print(f"wrote {len(write_corpus())} corpus rules")
    if a.capture:
        capture(a.force)
    if a.capture_amendments:
        capture_amendments()
    if a.capture_m7_examples:
        capture_m7_examples()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
