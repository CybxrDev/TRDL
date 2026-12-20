# M2 spec — TRDL rule language (DSL)

Authoritative inputs: `docs/DECISIONS.md` (all, esp. D-017, D-019, D-025, D-026, D-031), `specs/M1-spec.md`, and the M1 code interfaces (`strategies/base.py`, `engine/bars.py`).

Goal: a small, declarative, safely-parsed language that can express **most real daily-bar equity strategies** (filters, signals, cross-sectional ranking, regime filters, market-relative fields, events, time/price/trailing/expression exits, risk-based sizing, periodic rebalancing, shorts), compiles to a **vectorised Polars panel computation** (never per-row Python loops on full data), and is **lookahead-free by construction** plus by test.

Out of scope for M2 (deferred, grammar slots reserved where noted): long and short in ONE rule (`entry_short:` reserved → error "not yet supported"), sector/industry constraints (`max_per_sector` reserved; needs SIC from M4), resampled weekly/monthly bars (use longer daily windows), intraday (M5), pairs/spreads between two named securities beyond `of()`. These are v2-branch candidates (D-017).

---

## 1. Package layout

```
src/trdl/dsl/
  __init__.py          # load_rule(path|text, overrides) -> CompiledStrategy ; check_rule(...) -> Report
  ast.py               # typed AST node dataclasses, every node carries a Span
  errors.py            # Span, RuleError, Diagnostic, render(), suggest()
  lexer.py             # tokens with line/col
  parser.py            # hand-written recursive descent + Pratt for expressions
  functions.py         # function/identifier registry: signatures, dims, lookback
  check.py             # semantic validation, dimensions, lookahead, warmup
  canonical.py         # canonical printer, desugaring, rule hashes
  compile.py           # AST -> Polars panel plan (CSE, price space, masks)
  strategy.py          # CompiledStrategy implementing PanelStrategy
  indicators/
    timeseries.py      # per-sid window primitives (pure Polars)
    crosssection.py    # per-session rank/percentile/xs_* + of() broadcast
    calendar.py        # calendar fields
    events.py          # EventProvider protocol, NullEventProvider, InMemory test provider
src/trdl/strategies/panel.py   # PanelStrategy protocol v2, ExitSpec/SizingSpec/PortfolioSpec, legacy adapter
rules/examples/*.trdl          # example rules (§12)
```

The indicator modules know nothing about the AST; they are pure functions `(...pl.Expr, n) -> pl.Expr` (or frame → frame for cross-sectional), unit-tested on tiny frames. The compiler wires AST nodes to them through the registry.

## 2. Decisions taken in this spec

| id | decision | why |
|---|---|---|
| P-1 | **Hand-written** lexer + recursive-descent parser with a Pratt expression parser; no `lark`, no `eval`, no `ast.literal_eval`, no Python code objects anywhere. | Small grammar; exact line/col and custom hints are easier; zero dependency; nothing in rule text can reach Python evaluation. |
| P-2 | Every price-valued expression is in **as-of-t raw units** (D-025). Implementation evaluates price nodes in total-return-adjusted space and converts at boundaries (§6). Lags of price values are restated in today's units. | Absolute levels never depend on future corporate actions; `close > close[1]` is not broken by a split. |
| P-3 | Windowed functions are **bar-based** with M1's staleness rule generalised: a window of `w` bars is valid only if its oldest bar lies within `ceil(1.5·w)` sessions (M1: 20 bars / 30 sessions). Exponential smoothers use **finite windows** (residual weight < 0.1 %). | Exact left-truncation invariance → chunked computation equals full-history computation; deterministic. |
| P-4 | `direction: long | short` per rule. **Shorts supported** with a conservative borrow-fee assumption, shorting disallowed in illiquid tiers and below $5, no short rebate, pessimistic delisting for shorts (§9.4). Long+short in one rule deferred. | Many real strategies need the short side; the assumptions are stated and costed, and sensitivity-tested in M3. |
| P-5 | DSL strategy identity: `strategy_hash` uses fixed `name="dsl"`, `version="dsl-v1"`, `rule_text = canonical body` (metadata `name/version/description` and comments excluded), resolved params, engine config. | Renaming a rule or editing a comment must not yield a fresh hash (would bypass D-006 once-per-hash unlock and D-023 trial counting). |
| P-6 | No `rank` clause ⇒ entries tie-broken by `sha256(sid‖session)` (deterministic pseudo-random), **not** sid order. With a rank clause ties break by sid (M1 compatible). | Avoids alphabetical selection bias when signals exceed slots. |
| P-7 | Rebalance (weekly/monthly) signals are computed at the close of the **first session of each new week/month** (by data calendar), filled next open. | Knowing "last session of the month" requires the future calendar; first-session detection uses only sessions ≤ t. |
| P-8 | Price-level exits (stop/target/trailing) trigger **on touch** (`low ≤ stop`, `high ≥ target`) regardless of `>`/`>=` in sugar; `max_hold: N` = exit signalled at the close of the session where `held` reaches N (fill next open). The M1 example therefore reads `held >= 5d` (M1's `RULE_TEXT` says `> 5d` but implements `≥ 5`, T-FILL-4). | Matches M1 fills exactly; one unambiguous canonical form. |
| P-9 | Event predicates (`filed`, `insider_buy`, …) are in the grammar and type checker now; compiling them requires an `EventProvider`. Default provider raises `EventDataUnavailable` (exit code 2 in CLI) until M4. | Grammar ready without inventing data (data rule 5). |

## 3. File format

UTF-8 text, extension `.trdl`. `#` starts a comment to end of line (not inside strings). Tabs are an error (`E101 tab character; indent with spaces`).

A file is a sequence of **sections**. A section header starts in column 1: `<section>:`. Its body is either the rest of the header line (inline form) or the following lines indented by ≥ 1 space (block form), or both (inline first line + indented continuation). A body ends at the next column-1 line. Inside a block, a line of the form `<key>: <value>` at the block's base indentation is a key; any deeper-indented line continues the previous key/expression. Newlines inside `(...)`/`[...]` are ignored.

Sections (order free in source; canonical order as listed; each at most once):

| section | required | body |
|---|---|---|
| `name` | yes | identifier `[a-z0-9_-]{1,64}` (display only) |
| `version` | no | free text to EOL (display only) |
| `description` | no | string or free text (display only) |
| `direction` | no | `long` (default) \| `short` |
| `params` | no | param declarations (§3.1) |
| `universe` | no | bare expression (= `where`) or keys `types`, `tickers`, `include_uncertain`, `where` |
| `entry` | yes | bare expression (= `when`) with optional `rank by …` line, or keys `when`, `rank` |
| `exit` | yes | sugar disjunction (§3.3) or keys `stop`, `target`, `trailing`, `max_hold`, `when` |
| `size` | yes | sizing form (§3.4) |
| `portfolio` | no | keys (§3.5) |
| `entry_short` | — | reserved: `E305 not yet supported` |

### 3.1 params

```
params:
  dip  = 0.95 range 0.90..0.98 step 0.01
  n    = 20   range 10..40 step 5
  tp   = 6%   range 4%..10% step 1%
  hold = 5d   range 3d..10d step 1d
  lev  = 1.0                         # no range: fixed, never swept (warning W103)
```

- Value/bounds/step are literals with optional units (§4.2), all with the same unit kind. Integer-typed iff default, bounds and step are all integral and have no `%`/`bp`/decimal point; `d` params are integer sessions.
- `lo ≤ default ≤ hi`, `step > 0`, and `(default − lo)/step` integral within 1e-9 (else `E502 default not on grid`). Grid = `lo, lo+step, …, ≤ hi + 1e-9·step`.
- Overrides (`--param dip=0.93`) must be on the grid unless `--off-grid` (logged in run params as `"_off_grid": true`).
- Params are constants usable anywhere a literal is; a function argument that must be an integer window accepts only integer params/literals (`E303`).
- Unused param → `W101`.

### 3.2 universe

```
universe:
  types: CS                 # list of reference `type` codes; default CS (D-019a)
  tickers: SPY, QQQ         # optional whitelist; matched on the PIT ticker at t (ticker_map)
  include_uncertain: no     # default no: identity_uncertain sids excluded (counted)
  where: price > 5 and avg_dollar_volume(20) > 10M
```

Bare form `universe: <expr>` ≡ defaults + `where: <expr>`. Section absent ⇒ defaults, `where: true`. Security attributes are point-in-time (D-031): the engine joins the attributes valid at t. The **base set** at t = sids with a bar at t passing `types`/`tickers`/`include_uncertain`; the **universe** = base set ∧ `where`. Rows passing `where` but excluded by type/identity are counted per M1's `EXCLUSION_REASONS`.

### 3.3 entry and exit

```
entry:
  when: close < sma(20) * dip
  rank: close / sma(20) asc            # or:  rank: return(252) - return(21) desc top 20
```
Bare form: `entry: <expr>` optionally followed by a block line `rank by <expr> asc|desc [top N]`.

- `rank` score: `asc` ⇒ lower is better, `desc` ⇒ higher is better. `top N` (integer literal/param ≥ 1) keeps the N best candidates per signal session (after `when`, before slot limits). Null score ⇒ not a candidate.
- Required when `portfolio.rebalance` ≠ `daily` (with `top`).

```
exit:
  stop: 3%                # number ⇒ fraction of entry_ref ; price ⇒ distance frozen at signal (e.g. 2 * atr(14))
  target: 6%              # same forms
  trailing: 10%           # same forms; level = peak·(1−x) or peak − dist (long), mirrored (short)
  max_hold: 5d
  when: close > sma(5) or (held >= 3d and gain < 0)    # close-evaluated, exits next open
```
**Sugar form** (short form): `exit: gain > 6% or loss > 3% or held >= 5d`. The top-level `or` is split into terms; a term that is exactly one of
`gain >|>= c` → `target: c`; `loss >|>= c` → `stop: c`; `held >= n` → `max_hold: n`; `held > n` → `max_hold: n+1`; `drawdown >|>= c` → `trailing: c`
(with `c`/`n` a constant expression: literal, param, or arithmetic of those) is mapped to the structured key; all remaining terms are OR-ed into `when`. Duplicate keys (two `gain` terms) → `E306`. Canonical form always prints the structured form.

Exit key semantics are in §9. `exit` must define at least one of the keys (`E307 no exit rule: positions would never close`).

**Position-state identifiers** (only inside `exit.when`; elsewhere `E402`): `gain` (close-based, price-only, vs split-adjusted `entry_ref`, sign-correct for shorts), `held` (sessions since entry session, dim sessions), `entry_price` (price, `entry_ref` in today's raw units), `peak_close`, `trough_close` (price, since entry incl. entry session). They may not appear inside windowed, lagged or cross-sectional functions (`E403 position state cannot be windowed`).

### 3.4 size

| form | meaning |
|---|---|
| `size: 10% of equity` | fixed fraction of equity at signal close (M1) |
| `size: equal weight` | fraction = 1 / `max_positions` |
| `size: risk 1% of equity` | shares = `floor(r · equity_t / stop_distance_raw_at_fill)`; requires `exit.stop`; pct stop ⇒ distance = `open_fill · pct` |
| `size: target_vol 15% using volatility(60)` | fraction = `0.15 / volatility(60)_t` (expression must be dimensionless, evaluated at t) |

Every form is capped by `portfolio.max_position` (fraction of equity). Null/non-positive sizing input ⇒ entry skipped, event `size_unavailable`.

### 3.5 portfolio

| key | default | meaning |
|---|---|---|
| `max_positions` | 10 | held + pending entries ≤ this |
| `max_position` | `max(1/max_positions, 10%)` capped at 100 % | per-position fraction cap |
| `rebalance` | `daily` | `daily` (signal mode) \| `weekly` \| `monthly` (§9.3) |
| `hold_rank` | = `top` | rebalance mode: a held sid stays while its rank among candidates ≤ `hold_rank` (turnover buffer) |
| `max_new_per_day` | unlimited | cap on entries filled per session |
| `max_gross` | 100 % | Σ|position value| / equity limit at signal time (entries beyond are dropped, event `gross_limited`) |
| `benchmark` | `SPY` | ticker used by `market_return`, `rel_return`, `beta` |
| `max_per_sector` | — | reserved: `E305` |

## 4. Lexical grammar

- NUMBER `\d+(\.\d+)?([eE][+-]?\d+)?` optionally followed **immediately** by a unit: `%` (×0.01), `bp` (×0.0001), `k` (×1e3), `M` (×1e6), `B` (×1e9), `d` (sessions; integer only). `10m` → `E102 unknown unit 'm' (did you mean 'M' = million?)`. A unit followed by an identifier char is an error.
- IDENT `[A-Za-z_][A-Za-z0-9_]*`, case-sensitive. Keywords (lower-case): `and or not true false by asc desc top range step of equity equal weight risk target_vol using in`. (`in` reserved.)
- STRING `"…"` with escapes `\"`, `\\` only.
- Operators `+ - * / < <= > >= == != ( ) [ ] , = : ..`. A single `=` inside an expression → `E201 '=' is assignment; use '==' for equality` (except `name=value` keyword arguments).
- Positions: 1-based line and column of the first char; spans cover the token.

### 4.1 Expression grammar (EBNF; precedence low → high)

```
expr     := or_e
or_e     := and_e ('or' and_e)*
and_e    := not_e ('and' not_e)*
not_e    := 'not' not_e | cmp
cmp      := sum (cmpop sum)?                 # no chaining: a < b < c → E203 with hint "a < b and b < c"
sum      := prod (('+' | '-') prod)*
prod     := unary (('*' | '/') unary)*
unary    := '-' unary | postfix
postfix  := atom ('[' lag ']')?
lag      := INT | IDENT                       # integer literal or integer param, value ≥ 1
atom     := NUMBER | STRING | 'true' | 'false' | IDENT | call | '(' expr ')'
call     := IDENT '(' [arg (',' arg)*] ')'
arg      := expr | IDENT '=' expr             # keyword args after positional
```
Lag: `x[n]` = value of `x` n bars back of the same sid. `x[-1]`, `x[0]`, non-integer or non-constant `n` → `E401 lag must be a positive integer constant: x[n] looks n bars back; future values are never available`.

### 4.2 Literals and dimensions

Dimensions: `price` (per-share $, as-of-t raw units), `dollars` (raw $, e.g. dollar volume), `shares` (as-of-t raw shares), `number` (dimensionless; `%`/`bp` literals are numbers), `sessions`, `bool`, `string`.

| rule | result |
|---|---|
| `price ± price`, `price * number`, `number * price`, `price / number` | price |
| `price / price`, `dollars / dollars`, `shares / shares` | number |
| `price * shares` | dollars; `dollars / price` → shares; `dollars / shares` → price |
| `sessions ± sessions`, `sessions * number` | sessions |
| comparison | both sides same dim (or a bare literal, which adopts the other side's dim; a `%` literal never adopts `price`/`dollars` → `E304 5% is a fraction; compare price with a $ amount or use a ratio`) |
| `price * price`, `price + dollars`, … | `E304 dimension mismatch` with both dims named |
| `and/or/not` | bool operands only |

Unitless literals adopt the dimension of their counterpart (`price > 5` ⇒ $5 as of t; `held > 5` ⇒ 5 sessions). `5d` is `sessions` and may only meet sessions.

## 5. Function and identifier library

All functions are backward-looking (register only `lookback ≥ 0`, no negative shifts). `n` = integer window in bars (literal or integer param, ≥ 1; `E303` otherwise). `x` defaults shown in brackets. Warmup column = extra past bars needed beyond the inputs' own warmup `L(x)` (§7). EW windows: `W(α) = ceil(ln(0.001)/ln(1−α))`.

**Fields** (per sid, session t):

| name | dim | definition |
|---|---|---|
| `open high low close` | price | raw values at t; in lag/window context restated in today's units (§6) |
| `price` | price | alias of `close` (canonicalised to `close`) |
| `volume` | shares | raw shares at t (past values restated by splits) |
| `dollar_volume` | dollars | raw `close·volume` at t |
| `vwap` | — | reserved (`E305`; not in day flat files used) |

**Time-series** (per sid; null if any input in window null or window stale):

| function | dim | definition | warmup |
|---|---|---|---|
| `sma([x=close], n)` | dim x | mean of last n | n−1 |
| `ema([x=close], n)` | dim x | finite EW mean, α=2/(n+1), window W(α), weights normalised | W−1 |
| `stdev(x, n)` | dim x | sample stdev (ddof 1), n ≥ 2 | n−1 |
| `highest([x=high], n)`, `lowest([x=low], n)` | dim x | max/min of last n | n−1 |
| `return(n)` | number | `close_tr(t)/close_tr(t−n) − 1` (total return) | n |
| `log_return(n)` | number | `ln` of the above +1 | n |
| `volatility(n)` | number | stdev of the last n daily total returns × √252 | n |
| `zscore(x, n)` | number | `(x − sma(x,n)) / stdev(x,n)`; stdev 0 → null | n−1 |
| `rsi(n)` | number 0..100 | Wilder RSI on total-return close changes, α=1/n, finite window W(α); all gains 0 & losses 0 → null | W |
| `atr(n)` | price | Wilder mean of true range (adjusted H/L and previous close), α=1/n, window W(α) | W |
| `avg_dollar_volume(n)` | dollars | mean raw `close·volume` (n=20 ≡ M1 `adv20_usd`) | n−1 |
| `median_dollar_volume(n)` | dollars | median (n=20 ≡ `mdv20_usd`) | n−1 |
| `avg_volume(n)` | shares | mean of volume in today's share units | n−1 |
| `gap` | number | `open(t)/close(t−1) − 1`, both total-return adjusted (an ex-div day does not create a fake gap) | 1 |
| `range_pct` | number | `(high − low)/close` at t | 0 |
| `count(cond, n)` | number | number of true in last n (null counts false) | n−1 |
| `any(cond, n)`, `all(cond, n)` | bool | count ≥ 1 / count == n | n−1 |
| `crosses_above(a, b)`, `crosses_below(a, b)` | bool | `a > b and a[1] <= b[1]` (mirror) | 1 |
| `days_since(cond, max=252)` | sessions | sessions (calendar index) since `cond` last true incl. t (0 if true at t); null if not true within the last `max` bars | max |
| `beta(n)` | number | OLS slope of sid daily total returns on benchmark daily total returns over the sid's last n bars (sessions where both exist); n ≥ 20 | n |
| `abs(x) min(a,b) max(a,b) log(x) sqrt(x) sign(x)` | per arg | elementwise; log/sqrt of ≤0 / <0 → null | 0 |
| `if_else(cond, a, b)` | dim a (=dim b) | | 0 |

**Cross-sectional** (per session; over the **universe** in `entry`/`exit`/`size`, over the **base set** inside `universe.where`; nulls excluded and stay null):

| function | dim | definition |
|---|---|---|
| `percentile(x)` | number 0..1 | `(rank_avg − 1)/(m − 1)`, ascending; m = non-null count; m = 1 → 0.5 |
| `rank(x)` | number | ascending average rank, 1 = smallest |
| `xs_zscore(x)` | number | `(x − mean)/stdev` across the set (ddof 1); m < 3 → null |
| `xs_mean(x)`, `xs_median(x)` | dim x | broadcast to every row |
| `universe_count()` | number | size of the set |
| `winsorize(x, p)` | dim x | `x` clipped to `[q(p), q(1−p)]` of the set's finite values; `q` = linear-interpolation quantile (Polars `"linear"`, numpy default); `0 < p < 0.5`, a constant (literal or param), else E309; no minimum m; accepts `by=` like the others (added L4, Phase 2 §6) |

**Market / other securities** (same session only):

| function | dim | definition |
|---|---|---|
| `of("TICKER", expr)` | dim expr | `expr` evaluated on the sid that has PIT ticker `TICKER` at t, broadcast to all rows of t (null if none). Inner expr may not use cross-sectional functions or position state. |
| `market_return(n)` | number | `of(benchmark, return(n))` |
| `rel_return(n)` | number | `return(n) − market_return(n)` |

**Calendar** (from the session date only; no future calendar):

| name | dim | definition |
|---|---|---|
| `day_of_week` | number | 1 = Mon … 5 = Fri |
| `month` | number | 1..12 |
| `day_of_month` | number | 1..31 |
| `session_of_month` | number | 1-based count of data-calendar sessions so far in the month (≤ t) |
| `days_to_month_end` | number | count of weekdays (Mon–Fri) after t in t's month; holidays ignored (documented approximation) |

**Events** (bool; M4 data; §10): `filed(form, within=Nd, items=[...])`, `insider_buy(within=Nd, min_value=$)`, `insider_sell(within=Nd, min_value=$)`. `within=Nd` ⇒ an event that became available on one of the last N sessions incl. t.

Unknown identifiers/functions → `E301` with `difflib.get_close_matches(cutoff=0.6)` suggestion. Wrong arity/keyword → `E302` showing the signature.

## 6. Semantics of units, nulls and lags (normative)

- **Price space.** Let `close_tr` be M1's total-return-adjusted close and `k(t) = close(t)/close_tr(t)` (raw/adjusted at t). The *as-of-t* value of any price expression `P` is `P_adj(t)·k(t)`, where `P_adj` is `P` computed on adjusted inputs (`open/high/low_tr = *_sa·D`). Hence `(P[n])(t) = P_adj(t−n)·k(t)`. Implementation: compile all price nodes in adjusted space; convert a **literal/param** compared with or added to a price node into adjusted space by dividing by `k(t)`; convert price-valued **outputs** (stop/target/trailing distances) to raw by multiplying by `k(t)`. Ratios of price nodes need no conversion. Absolute adjusted levels never leave the compiler. **Exactness rule:** a comparison/arithmetic whose price operands are all *unlagged raw fields at t* (`open/high/low/close` with no window or lag) is evaluated in raw space directly (`price > 5` ⇒ `close > 5`, bit-identical to M1), so universe filters never suffer conversion round-off.
- **Shares:** past share quantities are restated with `S(t)/S(t−n)` (via `volume_sa · S(t)`). **Dollars** are raw and need no restating.
- **Nulls:** arithmetic with null → null; `x/0`, non-finite results → null; comparisons with null → null; `and/or/not` use Kleene logic; at a section boundary (`where`, `when`, rank score) null ⇒ false / not a candidate. Never signal on null (M1 invariant).
- **Staleness (P-3):** a node with window w bars over a sid is null at t unless the sid's w-th most recent bar (incl. t) has session index > `sidx(t) − ceil(1.5·w)`. A lag `x[n]` is a window of n+1 bars.
- **`of()` / benchmark:** the benchmark row's own staleness applies; ticker→sid uses the PIT ticker at t (identity map); if the ticker maps to different sids over time, each session uses its own sid (documented; the user sees it in `rule explain`).

## 7. Validation, lookahead check and warmup (`check.py`)

Phases (all errors collected, max 20, sorted by position; parse errors stop before semantic phases):

1. **Structure:** required sections, duplicate sections/keys, unknown keys (`E202` with suggestion), reserved features (`E305`).
2. **Names & signatures:** `E301`, `E302`, `E303`.
3. **Dimensions:** §4.2; `when`/`where` must be bool (`E308 entry condition must be true/false, got price`); `rank` must be number/price/dollars; `stop/target/trailing` must be number (fraction, 0 < c < 1 if constant) or price; `max_hold` sessions; `size target_vol … using` number.
4. **Lookahead (static):** lag constants ≥ 1 (`E401`); position state only in `exit.when` and never windowed (`E402`, `E403`); every registered function has `lookback_only=True` (registry assertion at import); cross-sectional functions are same-session; `of()` inner expression stateless and non-cross-sectional; no function may reference a fill-session value (none exist — the check asserts the AST contains no node kind outside the registry).
5. **Params:** §3.1 (`E501..E505`), warnings W101–W103.
6. **Warmup inference:** `L(node)` in bars: leaves 0; function = max over inputs `L(input)` + function warmup (§5 table) using the **maximum of the param's grid** when the window is a param (so every sweep point shares one warmup); `x[n]` → `L(x)+n`; cross-sectional/`of` → max over inner. Rule `warmup_bars = max L`; `warmup_sessions = max(cfg.feature_max_span_sessions − 1, ceil(1.5·(warmup_bars+1)))`.
7. **Warnings:** `W101` unused param, `W102` no `rank` (hash tie-break, P-6), `W103` param without range (not stability-tested; M3 criterion C8), `W104` event functions need M4 data, `W105` `of()` ticker never seen in identity map (checked only when data is available).

Diagnostic rendering (exact format, tested):
```
rules/x.trdl:3:18: error[E301]: unknown function 'smaa'
  3 | entry: close < smaa(20) * 0.95
    |                ^^^^
  hint: did you mean 'sma'?
```

## 8. Compilation (`compile.py`) and Strategy protocol v2 (`strategies/panel.py`)

### 8.1 Protocol v2

```python
PANEL_COLUMNS = {   # one row per (sid, session) of the chunk
  "sid": Utf8, "session": Date,
  "u": Boolean,          # universe member at t
  "u_excl": Utf8,        # null | one of EXCLUSION_REASONS (passed `where`, excluded by attrs)
  "c": Boolean,          # candidate at t: u ∧ entry.when (before top-N; rebalance mode ranks held sids among these)
  "e": Boolean,          # entry candidate at t: c ∧ within top-N by score
  "score": Float64,      # lower = better (asc: x, desc: −x; no rank: hash score P-6)
  "x": Boolean,          # stateless part of exit.when at t
  "stop_dist": Float64, "target_dist": Float64, "trail_dist": Float64,   # raw $ at t (price-form exits) or null
  "size_frac": Float64,  # target_vol fraction at t or null
  "max_hold": Int32,     # per-row override (null = use ExitSpec.max_hold); used by M3 random baselines
}

@dataclass(frozen=True) class ExitSpec:  stop_pct, target_pct, trail_pct: float|None; uses_stop_dist, uses_target_dist,
                                          uses_trail_dist: bool; max_hold: int|None; uses_x: bool; has_state_exit: bool
@dataclass(frozen=True) class SizingSpec: kind: Literal["fixed","equal","risk","target_vol"]; fraction: float|None; risk: float|None
@dataclass(frozen=True) class PortfolioSpec: direction, max_positions, max_position, rebalance, top_n, hold_rank,
                                          max_new_per_day, max_gross, benchmark
@dataclass(frozen=True) class PanelContext: sessions: tuple[date, ...]; first_signal_session: date;
                                          event_provider: EventProvider | None

class PanelStrategy(Protocol):
    name: str; version: str; rule_text: str; warmup_sessions: int
    @property
    def params(self) -> Mapping[str, Any]: ...
    def validate(self, cfg: EngineConfig) -> None: ...
    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame: ...   # PANEL_COLUMNS, sorted (session, sid)
    def state_exit(self, held: pl.DataFrame) -> pl.Series | None: ...               # see 8.3
    def exit_spec(self) -> ExitSpec: ...
    def sizing_spec(self) -> SizingSpec: ...
    def portfolio_spec(self) -> PortfolioSpec: ...

def as_panel(strategy: Strategy) -> PanelStrategy   # adapter for M1 strategies (per-session calls; slow, exact)
```

`chunk` input = `bars.adjust(...).bars` joined with `bars.features(...)` columns, PIT security attributes (`type`, `identity_uncertain`), and `ticker` for (sid, session), for the year chunk plus its warmup sessions. Rows before `first_signal_session` must have `u = c = e = x = false` (warmup never signals). `prepare` must be pure, deterministic, and **row-count preserving**.

### 8.2 Compiler

1. Desugar (canonical AST, §11). Substitute resolved params.
2. Build a DAG of distinct nodes keyed by canonical sub-expression text (**CSE**: `sma(close, 20)` used in `when` and `rank` is computed once).
3. Evaluate in topological order as `with_columns` batches on the chunk: per-sid window nodes via `.over("sid")` on frames sorted `(sid, session)` with a precomputed session index `_sidx`; cross-sectional nodes via `.over("session")` with the base-set/universe mask (universe columns are computed first; cross-sectional nodes inside `where` use the base set); `of()` nodes by filtering the referenced sid's rows, computing the inner nodes, and joining on `session`.
4. Drop intermediate columns as soon as their last consumer is computed (refcount); keep only `PANEL_COLUMNS` in the output.
5. No Python loop over rows or sids; loops only over DAG nodes. Polars only; no `map_elements`/`apply`.
6. `explain()` returns the plan as text: nodes, dims, warmup per node, column names, price-space conversions.

### 8.3 Stateful exits

`exit.when` is split by the compiler into the maximal **stateless** sub-DAG (precomputed into panel columns, `x` when the whole condition is stateless) and a **stateful residual** compiled into a single `pl.Expr` over panel columns + state columns. Each session the engine builds `held` = panel rows of open positions with a bar at t plus state columns `gain, held, entry_price_adj` (entry price converted into the adjusted space of t: `entry_ref_raw/k(t)`), `peak_close_adj, trough_close_adj`; `state_exit(held)` returns a Boolean Series (null → false). Size of `held` ≤ `max_positions`, so this is cheap.

## 9. Engine extensions

All existing M1 timeline rules (§8 of M1) stay; additions are inserted at the named steps. Every new behaviour has an event type and a test.

### 9.1 Panel hook and signal mode
- `run_backtest` accepts `Strategy | PanelStrategy` (`as_panel` for legacy). Per chunk: `prepare(chunk, ctx)` once; per session the engine reads the session's slice.
- **Signal mode** (`rebalance: daily`): candidates at close t = rows with `e`, minus held/pending sids, sorted by (`score`, `sid`), capped by `max_new_per_day`, then slots (`select_entries`).
- Sizing `fixed`/`equal` at signal: `target_notional = fraction · equity(t)`, capped at `max_position · equity(t)`.

### 9.2 Exits v2 — step 4 (intrabar) and step 6 (close)
- **Frozen at signal:** price-form `stop/target/trail` distances are taken from the signal row (raw $ at t), converted to the fill session (divide by `r` if a split is effective at the fill session), and rescaled by splits during the hold like M1 levels (D-019b). Pct forms use `entry_ref` (raw open of fill session).
- **Trailing:** `peak_d = max(entry_ref, high of sessions entry..d−1)` (split-rescaled; today's high never raises today's level). `trail_level_d = peak_d·(1−pct)` or `peak_d − dist`. Effective stop = `max(stop, trail_level)` (long). Evaluation order and gap/same-bar rules exactly as M1 §8 step 4 with the effective stop; exit reason `trailing` when the trailing level is the binding one (`trailing_gap` on gap).
- **Close exits:** at close d, a position with `x` true or `state_exit` true gets a pending exit (reason `rule_exit`) for the next open; time exit uses per-row `max_hold` if not null, else `ExitSpec.max_hold`.
- **Sizing:** `risk`: at fill, `dist_raw` = pct stop × fill-session open or the frozen price distance; `shares = floor(risk·equity(t)/dist_raw)`, then M1 caps (volume, cash) and `max_position`; `target_vol`: `fraction = size_frac(t)`, capped. Events `size_unavailable`, `position_capped`.

### 9.3 Rebalance mode
- Rebalance sessions = sessions t whose previous session lies in a different ISO week (`weekly`) / calendar month (`monthly`) (P-7). Between rebalances no new entries.
- At rebalance close t: all rows with `c` are ranked by (`score`, `sid`); a held sid whose rank > `hold_rank` (or whose row has `c` false) gets pending exit `rebalance_out`; new entries = best-ranked `c` rows not held, until (held − exiting) + new = `min(top_n, max_positions)` (exits fill before entries at t+1 open, M1 step order).
- No re-weighting of continuing positions in M2 (documented turnover simplification). Stop/target/trailing/`when`/`max_hold` remain active between rebalances; a slot freed mid-period stays empty until the next rebalance.

### 9.4 Shorts
`direction: short`. Entry = short sale at open t+1 (sell-side costs), exit = buy to cover (buy-side costs); position shares negative; `gain = −(close/entry_ref − 1)`.
- Levels mirrored: `stop = entry_ref·(1+sl)`, `target = entry_ref·(1−tp)`; `open ≥ stop` → `stop_gap` at open; `high ≥ stop` → stop **first** when both touched; trailing uses the trough of lows.
- **Borrow fee** (`EngineConfig`, assumption, labelled in every report): annual rate by cost tier at signal: T1 0.5 %, T2 1 %, T3 3 %, T4 8 %; **T5/T6 or raw close < $5 ⇒ not shortable** (event `not_shortable`, no entry). Accrued daily at close on `|shares|·close / 252`; scaled by M3's `cost_multiplier`.
- Dividends: short pays `|shares|·c` on ex-date. Splits as for longs. No short-sale proceeds interest (cash earns 0).
- Exposure: `max_gross` applies to Σ|value|; if equity ≤ 0 or short value > 2 × equity at a close → forced cover of all shorts next open (`margin_call`).
- Delisting (D-011/D-019d mirrored): `cash_buyout`/`stock_merger` → cover at last close (haircut 0); confirmed `failure` → cover at 0; **unknown → cover at last close × 1.30** (pessimistic for shorts); sensitivity line uses × 2.0. Reported per reason like longs.

## 10. Events (interface only; data in M4)

```python
class EventProvider(Protocol):
    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series: ...
    # keys: (sid, session) rows; returns Boolean aligned to keys.
    # Contract: the flag at (sid, t) depends only on events whose `available_session` ≤ t,
    # where available_session is assigned by the provider from the EDGAR acceptance timestamp (data rule 4).
```
`NullEventProvider` raises `EventDataUnavailable("filed() needs SEC EDGAR data (milestone M4)")` at `prepare` time. `InMemoryEventProvider(events: DataFrame[sid, kind, available_session, attrs…])` is used by tests and documents the semantics (`within=Nd` window over the data calendar). The default availability cutoff (filing accepted at or before 16:00 ET of t ⇒ available at t; later ⇒ next session) is a proposal for M4 to confirm.

## 11. Canonical form and hashes (`canonical.py`)

- **Desugar:** bare forms → keyed forms; exit sugar → structured keys + `when`; aliases (`price` → `close`); default arguments explicit (`sma(20)` → `sma(close, 20)`, `days_since(c)` → `days_since(c, max=252)`); all §3 defaults explicit (`types: CS`, `include_uncertain: no`, `rebalance: daily`, `max_positions: 10`, …).
- **Print:** fixed section order (§3 table); 2-space indentation; one key per line; numbers as shortest round-trip decimal (`repr(float)`, integers without `.0`), sessions as `<n>d`; strings double-quoted; binary operators with single spaces; minimal parentheses from precedence (left-assoc; right operand of `-`/`/` parenthesised when same precedence); keyword args in signature order; params sorted by name; `rank: <expr> asc|desc top N`.
- **Properties (tested):** `fmt(fmt(s)) == fmt(s)`; `parse(fmt(s))` is AST-equal to `desugar(parse(s))`; comments/whitespace/section order/aliases/unit spelling (`10M` vs `10000000`) do not change the canonical **body**.
- **Body vs metadata:** `canonical_body` excludes `name`, `version`, `description`; `canonical_full` includes them (displayed, stored in run artifacts with the original source text).
- **Hashes:** `rule_body_hash = sha256(canonical_body)` (param-independent; default `research_family` = display name, informational only per D-023). `strategy_hash` = M1 `strategy_hash()` with P-5 fields and `params` = resolved param values (canonical JSON, sorted keys, plus `_off_grid` when set).

## 12. Example rules (`rules/examples/`)

```
# sma_dip.trdl — must reproduce M1 SmaDip trades exactly (acceptance test)
name: sma_dip
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > sl or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
```

```
# momentum_12_1.trdl — cross-sectional momentum, monthly rebalance, market regime filter
name: momentum_12_1
params:
  lookback = 252 range 189..315 step 21
  skip     = 21  range 0..42 step 21
  n        = 20  range 10..40 step 10
universe:
  where: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: of("SPY", close > sma(200))
  rank: return(lookback) - return(skip) desc top n
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 40
```

```
# rsi2_meanrev.trdl — short-term mean reversion in an uptrend, ATR stop, 1% risk sizing
name: rsi2_meanrev
params:
  lo   = 10  range 5..20 step 5
  hold = 10d range 5d..15d step 5d
universe: price > 10 and avg_dollar_volume(20) > 25M
entry: rsi(2) < lo and close > sma(200)
  rank by rsi(2) asc
exit:
  stop: 2 * atr(14)
  max_hold: hold
  when: close > sma(5)
size: risk 1% of equity
portfolio:
  max_positions: 10
  max_position: 20%
```

```
# gap_down_reversal.trdl — large gap down that closes strong; next-open entry
name: gap_down_reversal
params:
  g = -4% range -8%..-2% step 1%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: gap < g and close > open and close > lowest(low, 20)[1]
  rank by gap asc
exit: gain > 5% or loss > 4% or held >= 3d
size: 10% of equity
```

```
# event_8k_stub.trdl — grammar-valid; `rule check` passes with W104; backtest exits 2 until M4
name: event_8k_stub
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: filed("8-K", within=2d, items=["2.02"]) and gap > 2%
exit: gain > 8% or loss > 4% or held >= 5d
size: 10% of equity
```

`short_overextended.trdl` (shorts): `direction: short`, `entry: rsi(2) > 95 and close < sma(200)`, `exit: stop: 2 * atr(14); max_hold: 5d`, `size: risk 0.5% of equity`.

## 13. CLI

```
trdl rule check FILE [--param k=v ...]     # diagnostics; prints display name, rule_body_hash, strategy_hash, warmup, params grid sizes
trdl rule fmt FILE [--write]               # canonical_full to stdout (or rewrite file)
trdl rule hash FILE [--param k=v ...]
trdl rule explain FILE                      # compiled plan (§8.2.6)
trdl backtest --rule FILE [--param k=v ...] --period dev|val|holdout | --start D --end D [--family F] [--no-costs]
```
Exit codes per M1 §14; rule errors → 2 (usage) with diagnostics on stderr; `EventDataUnavailable` → 2.

## 14. Performance and memory targets

- `prepare` on a full-market year chunk (~10k sids × ~400 sessions incl. warmup) for a rule with ≤ 30 DAG nodes: < 20 s, peak RSS < 3 GB (8 GB machine). Measured by `scripts/bench_dsl.py` on a synthetic panel of the same shape (no real data needed).
- Float64 throughout; no Python per-row/per-sid loops (enforced by review; `prepare` is asserted to issue no `map_elements`).

## 15. Tests

| id | test |
|---|---|
| T-LEX-1 | every token kind, units (`10M` 1e7, `5%` 0.05, `25bp`, `3d`), spans exact; `10m`, tabs, unterminated string → right codes and columns |
| T-PAR-1 | precedence/associativity table (`a - b - c`, `a / b * c`, `not a and b`); chained comparison → E203 |
| T-PAR-2 | all section forms (bare/keyed/inline/block/continuation); exit sugar mapping incl. `held > 5d` → `max_hold: 6d`; duplicate `gain` → E306 |
| T-PAR-3 | error recovery: a file with 3 independent errors reports all 3 with correct line/col; golden rendering of §7 format |
| T-CHK-1 | dimension table: each allowed and disallowed combination (`close > 5%`, `close * close`, `price > adv`) |
| T-CHK-2 | lookahead static: `close[-1]`, `close[0]`, `close[n]` with float param, `gain` in `entry`, `sma(gain, 3)` → E401/E402/E403 |
| T-CHK-3 | warmup inference values for every function and nesting (`sma(rsi(14), 5)[2]`), uses param grid max |
| T-CHK-4 | params: off-grid default, mixed units, int detection, unused/no-range warnings, override validation |
| T-CAN-1 | fmt idempotent and round-trip AST-equal on all examples + a hypothesis-generated corpus |
| T-CAN-2 | body hash invariant to comments, whitespace, section order, aliases, `10M` vs `10000000`, `name`; changes with any semantic edit or param value |
| T-IND-1 | each time-series function vs a naive Python reference on a tiny panel with gaps, halts, splits, dividends (≤ 1e-12 rel) |
| T-IND-2 | staleness: window null when oldest bar too old; lag across a halt |
| T-IND-3 | price space: `close[1]` across a 2:1 split equals pre-split close / 2 (×dividend factor); `sma(20)` equals M1 `sma20` (D-025 `point_in_time`); `avg_dollar_volume(20)` == `adv20_usd`; `gap` on ex-div day ≈ 0 for an unchanged market |
| T-IND-4 | EW finite windows: `ema`, `rsi`, `atr` vs reference with the same finite weights; RSI of a monotone series = 100 |
| T-XS-1 | percentile/rank ties, nulls, single-member set; base set vs universe distinction; `of("SPY", …)` broadcast and ticker re-mapping |
| T-CAL-1 | calendar fields incl. `session_of_month` with a missing session and `days_to_month_end` at month end |
| T-EVT-1 | Null provider raises at prepare; InMemory provider honours `available_session` and `within` |
| T-LA-DSL | **truncation invariance**: for every registry function and every example rule, `prepare` on data truncated at c equals `prepare` on full data for all t ≤ c (D-026 tolerance; flips listed), with splits/dividends/new listings/spikes after c; also left-truncation (chunk with inferred warmup == full history) |
| T-CMP-1 | CSE: shared sub-expression computed once (plan inspection); intermediates dropped; output schema `PANEL_COLUMNS`, row count preserved, warmup rows never signal |
| T-EQ-1 | **sma_dip equivalence:** compiled `rules/examples/sma_dip.trdl` vs `as_panel(SmaDip())`: identical per-session `Signals`, and identical `trades.csv`/`equity.csv` on the M1 E2E fixture and on a random synthetic panel (≥ 200 sids, ≥ 300 sessions, splits, dividends, delistings), except tie flips within 1e-9 listed per D-026 |
| T-ENG-1 | rebalance: weekly/monthly first-session detection, `hold_rank` buffer, exits before entries, no entries between rebalances |
| T-ENG-2 | trailing stop: level uses highs through d−1 only; gap; same-bar with target → trailing first; split during hold |
| T-ENG-3 | frozen ATR stop distance; split between signal and fill; risk sizing share count; `max_position` cap; `size_unavailable` |
| T-ENG-4 | `when` exits: stateless (`x`) and stateful (`held >= 3d and gain < 0`) → pending exit next open |
| T-ENG-5 | no-rank hash tie-break is deterministic and not sid-sorted |
| T-SHORT-1 | short fills/costs, mirrored stop/target incl. gap and same-bar, borrow accrual by tier, not-shortable tiers, dividend paid, split, delist unknown ×1.30, margin call |
| T-CLI-1 | `rule check/fmt/hash/explain` outputs and exit codes; `backtest --rule` on synthetic fixture writes the same artifacts as M1 runs, with `canonical_full` + source text in the run dir |
| T-PERF-1 | `scripts/bench_dsl.py` runs (marked slow; not in default `pytest -q`) |

Lint: `ruff check`, `ruff format --check`. Whole suite stays < 90 s (`pytest -q`); property tests use bounded examples.
