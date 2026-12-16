"""D-047: `results_hash_of` is invariant to float noise below 10 significant digits."""

from __future__ import annotations

from trdl.safeguards.runlog import canonical_results_csv, results_hash_of

TRADES = b'trade_id,sid,ticker,shares,entry_fill,note\n1,FIGI:X,AAA,100,20.05,"a,b"\n'
EQUITY = b"session,cash,positions_value,equity,n_positions\n2020-01-02,100000.0,0.0,1e-05,0\n"


def test_canonical_rounds_floats_only() -> None:
    raw = b"a,b,c,d,e,f,g,h\n0.1234567890123,42,2020-01-02,AAA,-0.0,1.5e-300,inf,\n"
    assert (
        canonical_results_csv(raw)
        == b"a,b,c,d,e,f,g,h\n0.123456789,42,2020-01-02,AAA,0,1.5e-300,inf,\n"
    )


def test_ulp_noise_does_not_change_hash() -> None:
    h = results_hash_of(TRADES, EQUITY)
    noisy_t = TRADES.replace(b"20.05", b"20.050000000000004")
    noisy_e = EQUITY.replace(b"100000.0", b"99999.99999999999")
    assert results_hash_of(noisy_t, noisy_e) == h


def test_real_differences_change_hash() -> None:
    h = results_hash_of(TRADES, EQUITY)
    assert results_hash_of(TRADES.replace(b"20.05", b"20.06"), EQUITY) != h
    assert results_hash_of(TRADES.replace(b",100,", b",101,"), EQUITY) != h  # integer shares
    assert results_hash_of(TRADES, EQUITY.replace(b"2020-01-02", b"2020-01-03")) != h
    assert results_hash_of(TRADES.replace(b"AAA", b"AAB"), EQUITY) != h
    # trades and equity are not interchangeable
    assert results_hash_of(EQUITY, TRADES) != h


def test_quoted_text_cells_preserved() -> None:
    assert canonical_results_csv(TRADES).endswith(b'"a,b"\n')
