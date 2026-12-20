"""`.trdl-ens` pre-registered ensemble files (spec M7 §7a.1, P-M7-7).

```
name: passers_equal
members:
  h04 = "rules/search/h04.trdl" hash "<64 hex>" params (n = 30, hr = 60)
  h06 = "rules/search/h06.trdl" hash "<64 hex>" params ()
weights: equal            # | inverse_vol using 63 | fixed (h04 = 60%, h06 = 40%)
rebalance: monthly        # | quarterly | never
```

Invariants.

* **No eval.** The file is tokenized by the rule lexer (`dsl.lexer.lex`) and read token by
  token; nothing is evaluated. Member rules are loaded with `dsl.strategy.load_rule`.
* **Nothing is swept** (E601). A ``range``/``step``/``..``/``[...]`` anywhere in ``params`` or
  ``weights``, or a member param value that is not on the member's param grid, is refused.
  Every member param must be listed (E603); an unknown one is E603 as well.
* **Member identity.** ``hash`` is the member's full `rule_body_hash`. At load time each member
  file is re-hashed; a mismatch is E602 (the run must abort).
* **Canonical form** is independent of member order, param order, whitespace, comments and
  number spelling within one unit kind (``4.0%`` = ``4%``; a param written ``0.04`` is not
  ``4%``): members sorted by id, params sorted by name, numbers in canonical literal form,
  fixed weights as percentages sorted by id. ``ensemble_hash = sha256(canonical text)``.
  The ensemble ``name`` is part of the canonical text (renaming registers a new ensemble).
* ``ensemble_strategy_hash(cfg) = sha256_json({ensemble_hash, capital model (D-075), member
  strategy_hashes in id order, engine_cfg_for_hash(cfg)})``; ``cfg.initial_cash`` is the
  sleeve capital (every sleeve runs at it, D-075).
* **Compile refusals** (L2): a member that checks but whose compile is refused is E604;
  ``ensemble_hash`` is still defined (``load_ensemble(compile_members=False)``).

Member paths are resolved against ``root`` (the project root) unless absolute; the path is kept
verbatim (as written) in the canonical text.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from trdl.dsl import ast as A
from trdl.dsl.canonical import format_number, format_string, rule_body_hash
from trdl.dsl.check import check
from trdl.dsl.errors import (
    E202,
    E204,
    E205,
    E206,
    E309,
    E502,
    E504,
    E505,
    E601,
    E602,
    E603,
    E604,
    NO_SPAN,
    Diagnostic,
    RuleError,
    RuleErrors,
    Span,
    diag,
)
from trdl.dsl.lexer import Token, decode_source, lex
from trdl.dsl.parser import parse
from trdl.hashing import sha256_bytes, sha256_json

WeightsKind = Literal["equal", "inverse_vol", "fixed"]
Rebalance = Literal["monthly", "quarterly", "never"]
REBALANCE = ("monthly", "quarterly", "never")
SECTIONS = ("name", "members", "weights", "rebalance")
FIXED_SUM_TOL = 1e-9
_SWEEP_TOKENS = frozenset({"range", "step", "..", "[", "]"})
_HEX = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class Member:
    """One member: ``id = "path" hash "<hex>" params (k = v, …)``; params sorted by name, each
    value as its canonical literal text (what `check` takes as an override)."""

    id: str
    path: str
    hash: str
    params: tuple[tuple[str, str], ...]
    span: Span = NO_SPAN


@dataclass(frozen=True)
class Weights:
    kind: WeightsKind
    lookback: int | None = None  # inverse_vol: N sessions
    fixed: tuple[tuple[str, float], ...] = ()  # fixed: (id, fraction) sorted by id


@dataclass(frozen=True)
class Ensemble:
    name: str
    members: tuple[Member, ...]  # sorted by id
    weights: Weights
    rebalance: Rebalance


# --------------------------------------------------------------------------------------------
# Parsing


class _Cursor:
    def __init__(self, toks: Sequence[Token], errs: list[Diagnostic]) -> None:
        self.toks = list(toks)
        self.i = 0
        self.errs = errs

    def peek(self) -> Token | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def at(self, text: str) -> bool:
        t = self.peek()
        return t is not None and t.kind in ("OP", "IDENT") and t.text == text

    def next(self) -> Token | None:
        t = self.peek()
        if t is not None:
            self.i += 1
        return t

    def fail(self, what: str, code: str = E204) -> None:
        t = self.peek()
        span = t.span if t is not None else (self.toks[-1].span if self.toks else NO_SPAN)
        got = f"got {t.text!r}" if t is not None else "got end of line"
        raise _Stop(diag(code, span, f"{what}, {got}"))

    def expect(self, text: str, what: str) -> Token:
        if not self.at(text):
            self.fail(f"expected {what}")
        t = self.next()
        assert t is not None
        return t

    def kind(self, kind: str, what: str) -> Token:
        t = self.peek()
        if t is None or t.kind != kind:
            self.fail(f"expected {what}")
        self.i += 1
        assert t is not None
        return t

    def end(self) -> None:
        if self.peek() is not None:
            self.fail("unexpected token")


class _Stop(Exception):
    def __init__(self, d: Diagnostic) -> None:
        self.diagnostic = d


def _sweep_check(toks: Sequence[Token], what: str) -> None:
    for t in toks:
        if t.kind in ("OP", "IDENT") and t.text in _SWEEP_TOKENS:
            raise _Stop(
                diag(
                    E601,
                    t.span,
                    f"ensemble {what} may not be swept ('{t.text}')",
                    "an ensemble lists one fixed value per param and weight",
                )  # fmt: skip
            )


def _number(c: _Cursor, what: str) -> tuple[A.Number, Span]:
    """An optional ``-`` then a number literal (units kept)."""
    neg = c.at("-")
    first = c.next() if neg else None
    t = c.kind("NUM", what)
    n = t.value
    assert isinstance(n, A.Number)
    span = t.span if first is None else first.span.merge(t.span)
    return (A.Number(-n.value, n.dim, n.unit) if neg else n), span


def _num_text(n: A.Number) -> str:
    if n.value < 0:
        return "-" + format_number(A.Number(-n.value, n.dim, n.unit))
    return format_number(n)


def _member(toks: Sequence[Token], errs: list[Diagnostic]) -> Member:
    span = toks[0].span.merge(toks[-1].span)
    c = _Cursor(toks, errs)
    mid = c.kind("IDENT", "a member id")
    c.expect("=", "'=' after the member id")
    path = c.kind("STR", "the member rule path as a string")
    c.expect("hash", "'hash'")
    h = c.kind("STR", "the member rule_body_hash as a string")
    hv = str(h.value)
    if len(hv) != 64 or not set(hv) <= _HEX:
        raise _Stop(diag(E309, h.span, "member hash must be the full 64-hex rule_body_hash"))
    c.expect("params", "'params (k = v, …)'")
    _sweep_check(toks[c.i :], "params")
    c.expect("(", "'('")
    params: dict[str, str] = {}
    while not c.at(")"):
        k = c.kind("IDENT", "a param name")
        c.expect("=", "'=' after the param name")
        n, _ = _number(c, "a number")
        if k.text in params:
            raise _Stop(diag(E206, k.span, f"param '{k.text}' given twice"))
        params[k.text] = _num_text(n)
        if not c.at(")"):
            c.expect(",", "',' or ')'")
    c.expect(")", "')'")
    c.end()
    return Member(mid.text, str(path.value), hv, tuple(sorted(params.items())), span)


def _weights(toks: Sequence[Token], member_ids: set[str], errs: list[Diagnostic]) -> Weights:
    _sweep_check(toks, "weights")
    c = _Cursor(toks, errs)
    head = c.kind("IDENT", "equal, inverse_vol or fixed")
    if head.text == "equal":
        c.end()
        return Weights("equal")
    if head.text == "inverse_vol":
        c.expect("using", "'using N'")
        n, span = _number(c, "N (sessions)")
        c.end()
        if n.dim not in (None, "sessions") or not float(n.value).is_integer() or n.value < 2:
            raise _Stop(diag(E309, span, "inverse_vol using N: N must be an integer >= 2"))
        return Weights("inverse_vol", lookback=int(n.value))
    if head.text != "fixed":
        raise _Stop(diag(E309, head.span, f"weights must be equal, inverse_vol or fixed, "
                         f"got {head.text!r}"))  # fmt: skip
    c.expect("(", "'('")
    out: dict[str, float] = {}
    while not c.at(")"):
        k = c.kind("IDENT", "a member id")
        c.expect("=", "'='")
        n, span = _number(c, "a weight (e.g. 40%)")
        if k.text in out:
            raise _Stop(diag(E206, k.span, f"weight for '{k.text}' given twice"))
        if k.text not in member_ids:
            raise _Stop(diag(E309, k.span, f"fixed weight for unknown member '{k.text}'"))
        if n.dim not in (None, "fraction") or not (math.isfinite(n.value) and n.value > 0):
            raise _Stop(diag(E309, span, "a fixed weight must be a positive fraction (40%)"))
        out[k.text] = float(n.value)
        if not c.at(")"):
            c.expect(",", "',' or ')'")
    close = c.expect(")", "')'")
    c.end()
    missing = sorted(member_ids - set(out))
    if missing:
        raise _Stop(diag(E309, head.span.merge(close.span),
                         f"fixed weights missing for: {', '.join(missing)}"))  # fmt: skip
    total = math.fsum(out[k] for k in sorted(out))
    if abs(total - 1.0) > FIXED_SUM_TOL:
        raise _Stop(diag(E309, head.span.merge(close.span),
                         f"fixed weights must sum to 100%, got {total * 100:.10g}%"))  # fmt: skip
    return Weights("fixed", fixed=tuple(sorted(out.items())))


def parse_ensemble(source: str | bytes) -> Ensemble:
    """Parse and statically validate an ensemble file; raises `RuleErrors`."""
    text = decode_source(source)
    res = lex(text)
    errs: list[Diagnostic] = list(res.diagnostics)
    if errs:
        raise RuleErrors(errs)
    sections: dict[str, tuple[Token, list[Token]]] = {}
    member_lines: list[tuple[Token, ...]] = []
    current: str | None = None
    for line in res.lines:
        toks = line.tokens
        if line.indent == 1:
            if len(toks) < 2 or toks[0].kind != "IDENT" or toks[1].text != ":":
                errs.append(diag(E204, toks[0].span, "expected 'section:'"))
                current = None
                continue
            name = toks[0].text
            if name not in SECTIONS:
                errs.append(diag(E202, toks[0].span, f"unknown ensemble section '{name}'",
                                 f"sections: {', '.join(SECTIONS)}"))  # fmt: skip
                current = None
                continue
            if name in sections:
                errs.append(diag(E206, toks[0].span, f"duplicate section '{name}'"))
                current = None
                continue
            sections[name] = (toks[0], list(toks[2:]))
            current = name
            continue
        if current == "members" and not sections["members"][1]:
            member_lines.append(toks)
        else:
            errs.append(diag(E204, toks[0].span, "unexpected indented line"))
    for name in SECTIONS:
        if name not in sections:
            errs.append(diag(E205, NO_SPAN, f"missing section '{name}:'"))
    if errs:
        raise RuleErrors(errs)

    def one(fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except _Stop as s:
            errs.append(s.diagnostic)
            return None

    name_tok, name_toks = sections["name"]
    ename = (
        name_toks[0].value if len(name_toks) == 1 and name_toks[0].kind in ("TEXT", "STR") else ""
    )
    if not isinstance(ename, str) or not ename.strip():
        errs.append(diag(E309, name_tok.span, "name: needs a non-empty name"))
        ename = ""
    members_tok, inline = sections["members"]
    if inline:
        errs.append(diag(E204, inline[0].span, "list members on indented lines below 'members:'"))
    members: dict[str, Member] = {}
    for toks in member_lines:
        m = one(_member, toks, errs)
        if m is None:
            continue
        if m.id in members:
            errs.append(diag(E206, toks[0].span, f"duplicate member id '{m.id}'"))
            continue
        members[m.id] = m
    if not member_lines and not inline:
        errs.append(diag(E205, members_tok.span, "an ensemble needs at least one member"))
    w_tok, w_toks = sections["weights"]
    weights = None
    if not w_toks:
        errs.append(diag(E309, w_tok.span, "weights: equal | inverse_vol using N | fixed (…)"))
    else:
        weights = one(_weights, w_toks, set(members), errs)
    r_tok, r_toks = sections["rebalance"]
    reb = r_toks[0].text if len(r_toks) == 1 and r_toks[0].kind == "IDENT" else None
    if reb not in REBALANCE:
        span = r_toks[0].span if r_toks else r_tok.span
        errs.append(diag(E309, span, f"rebalance must be one of {', '.join(REBALANCE)}"))
    if errs:
        raise RuleErrors(errs)
    assert weights is not None
    return Ensemble(
        ename.strip(),
        tuple(members[k] for k in sorted(members)),
        weights,
        reb,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------------------------
# Canonical form and hashes


def canonical_ensemble(ens: Ensemble) -> str:
    """Canonical text (order-independent; see module docstring); ends with a newline."""
    lines = [f"name: {ens.name}", "members:"]
    for m in sorted(ens.members, key=lambda m: m.id):
        ps = ", ".join(f"{k} = {v}" for k, v in sorted(m.params))
        lines.append(
            f"  {m.id} = {format_string(m.path)} hash {format_string(m.hash)} params ({ps})"
        )
    w = ens.weights
    if w.kind == "equal":
        lines.append("weights: equal")
    elif w.kind == "inverse_vol":
        lines.append(f"weights: inverse_vol using {w.lookback}")
    else:
        parts = ", ".join(
            f"{k} = {format_number(A.Number(v, 'fraction', '%'))}" for k, v in sorted(w.fixed)
        )
        lines.append(f"weights: fixed ({parts})")
    lines.append(f"rebalance: {ens.rebalance}")
    return "\n".join(lines) + "\n"


def ensemble_hash(ens: Ensemble) -> str:
    """``sha256(canonical ensemble text)``."""
    return sha256_bytes(canonical_ensemble(ens).encode("utf-8"))


# --------------------------------------------------------------------------------------------
# Loading (member files, E602/E603/E601)


@dataclass(frozen=True)
class LoadedMember:
    member: Member
    path: Path
    source: str
    strategy: Any  # dsl.strategy.CompiledStrategy; None iff loaded with compile_members=False


@dataclass(frozen=True)
class LoadedEnsemble:
    ensemble: Ensemble
    source: str
    members: tuple[LoadedMember, ...]  # id order

    @property
    def canonical_text(self) -> str:
        return canonical_ensemble(self.ensemble)

    @property
    def ensemble_hash(self) -> str:
        return ensemble_hash(self.ensemble)


CAPITAL_MODEL = "per_sleeve_full"
"""D-075: each sleeve gets the full initial capital; ensemble return = Σ w_k·r_k."""


def _load_member(
    m: Member, root: Path, *, compile_member: bool = True
) -> tuple[LoadedMember | None, list[Diagnostic]]:
    from trdl.dsl.compile import CompileError
    from trdl.dsl.strategy import load_rule

    p = Path(m.path)
    path = p if p.is_absolute() else root / p
    try:
        text = decode_source(path.read_bytes())
    except (OSError, RuleError) as e:
        return None, [diag(E602, m.span, f"member '{m.id}': cannot read {m.path}: {e}")]
    try:
        rule = parse(text)
    except RuleErrors as e:
        first = e.diagnostics[0] if e.diagnostics else None
        why = f"{first.code} {first.message}" if first else "parse error"
        return None, [diag(E602, m.span, f"member '{m.id}': {m.path} does not parse ({why})")]
    actual = rule_body_hash(rule, text)
    if actual != m.hash:
        return None, [diag(E602, m.span, f"member '{m.id}': rule_body_hash of {m.path} is "
                           f"{actual}, the ensemble declares {m.hash}")]  # fmt: skip
    declared = check(rule, source=text).params
    given = dict(m.params)
    errs: list[Diagnostic] = []
    for k in sorted(set(given) - set(declared)):
        errs.append(diag(E603, m.span, f"member '{m.id}': unknown param '{k}'"))
    for k in sorted(set(declared) - set(given)):
        errs.append(diag(E603, m.span, f"member '{m.id}': param '{k}' is missing "
                         f"(list every param; default {declared[k].value})"))  # fmt: skip
    if errs:
        return None, errs
    report = check(rule, source=text, overrides=given)
    bad = [d for d in report.errors if d.code in (E502, E504, E505)]
    if bad:
        hint = "ensemble params may not be swept or set off-grid"
        return None, [diag(E601, m.span, f"member '{m.id}': {d.message}", hint) for d in bad]
    if report.errors:
        d = report.errors[0]
        return None, [diag(E602, m.span, f"member '{m.id}': {m.path} fails check "
                           f"({d.code} {d.message})")]  # fmt: skip
    if not compile_member:
        return LoadedMember(m, path, text, None), []
    try:
        strat = load_rule(text, overrides=given)
    except CompileError as e:  # L2: a checked member the compiler refuses (e.g. pending)
        return None, [diag(E604, m.span, f"member '{m.id}': {m.path} compile refused ({e})")]
    return LoadedMember(m, path, text, strat), []


def load_ensemble(
    source: str | bytes, *, root: Path | str, compile_members: bool = True
) -> LoadedEnsemble:
    """Parse an ensemble file and load every member (re-hashed: E602; params: E603/E601;
    a member the compiler refuses: E604).

    Raises `RuleErrors` with every diagnostic found. ``root`` resolves relative member paths.
    ``compile_members=False`` runs every member validation except the final compile (member
    ``strategy`` is None): enough for ``ensemble_hash``, which never depends on the compile,
    but not for ``ensemble_strategy_hash`` or a run (L2).
    """
    text = decode_source(source)
    ens = parse_ensemble(text)
    loaded: list[LoadedMember] = []
    errs: list[Diagnostic] = []
    for m in ens.members:
        lm, es = _load_member(m, Path(root), compile_member=compile_members)
        errs.extend(es)
        if lm is not None:
            loaded.append(lm)
    if errs:
        raise RuleErrors(errs)
    return LoadedEnsemble(ens, text, tuple(loaded))


def ensemble_strategy_hash(loaded: LoadedEnsemble, cfg: Any) -> str:
    """``sha256_json({ensemble_hash, capital model, member strategy_hashes in id order,
    engine_cfg})``. Capital model (D-075): every sleeve runs at the full ``cfg.initial_cash``
    (the sleeve capital) and the ensemble return is the weighted sum of sleeve returns."""
    from trdl.strategies.base import engine_cfg_for_hash, strategy_hash

    if any(lm.strategy is None for lm in loaded.members):
        raise ValueError("ensemble_strategy_hash needs compiled members (compile_members=True)")
    return sha256_json(
        {
            "ensemble_hash": loaded.ensemble_hash,
            "capital": CAPITAL_MODEL,
            "members": [
                [lm.member.id, strategy_hash(lm.strategy, cfg)]
                for lm in sorted(loaded.members, key=lambda lm: lm.member.id)
            ],
            "engine_cfg": engine_cfg_for_hash(cfg),
        }
    )


def member_params(loaded: LoadedEnsemble) -> Mapping[str, Mapping[str, Any]]:
    """Resolved param values per member id (for reports)."""
    return {lm.member.id: dict(lm.strategy.params) for lm in loaded.members}


__all__ = [
    "CAPITAL_MODEL",
    "Ensemble",
    "LoadedEnsemble",
    "LoadedMember",
    "Member",
    "Weights",
    "canonical_ensemble",
    "ensemble_hash",
    "ensemble_strategy_hash",
    "load_ensemble",
    "member_params",
    "parse_ensemble",
]
