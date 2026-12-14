"""T-CFG-1, T-CFG-2 and scaffold acceptance tests (config, hashing, paths, CLI)."""

from __future__ import annotations

import datetime as dt
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from trdl import cli
from trdl.config import (
    DEFAULT_SEC_USER_AGENT,
    ConfigError,
    EngineConfig,
    RawRootWriteError,
    Secret,
    Settings,
    ensure_writable,
    load_settings,
)
from trdl.data.paths import DataPaths, atomic_write_bytes, utc_stamp
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json

SENTINEL = "SENTINEL-s3cr3t-9f8e7d"
SENTINEL_FILE = "FILESENTINEL-a1b2c3"


def _env_file(tmp_path: Path, raw_root: Path, **extra: str) -> Path:
    lines = [f"TRDL_RAW_ROOT={raw_root}"] + [f"{k}={v}" for k, v in extra.items()]
    p = tmp_path / "test.env"
    p.write_text("\n".join(lines) + "\n")
    return p


# ---- T-CFG-1: secrets -----------------------------------------------------------------------


def test_secret_never_rendered() -> None:
    s = Secret(SENTINEL)
    for text in (repr(s), str(s), f"{s}", f"{s!r}", format(s), f"{s:>40}", repr([s])):
        assert SENTINEL not in text
    assert s.reveal() == SENTINEL
    with pytest.raises(TypeError) as ei:
        pickle.dumps(s)
    assert SENTINEL not in str(ei.value)
    with pytest.raises(AttributeError):
        s._value = "x"  # type: ignore[misc]


def test_env_file_parsed_and_not_injected(tmp_path: Path, raw_root: Path) -> None:
    env_file = _env_file(tmp_path, raw_root, MASSIVE_API_KEY=SENTINEL_FILE, SEC_USER_AGENT="ua x")
    before = dict(os.environ)
    s = load_settings(env_file=env_file, environ={})
    assert dict(os.environ) == before
    assert "MASSIVE_API_KEY" not in os.environ
    assert s.massive_api_key is not None and s.massive_api_key.reveal() == SENTINEL_FILE
    assert s.raw_root == raw_root.resolve()
    assert s.sec_user_agent == "ua x"


def test_env_overrides_env_file(tmp_path: Path, raw_root: Path) -> None:
    other = tmp_path / "other_raw"
    other.mkdir()
    env_file = _env_file(tmp_path, raw_root, MASSIVE_API_KEY=SENTINEL_FILE)
    s = load_settings(
        env_file=env_file, environ={"MASSIVE_API_KEY": SENTINEL, "TRDL_RAW_ROOT": str(other)}
    )
    assert s.massive_api_key is not None and s.massive_api_key.reveal() == SENTINEL
    assert s.raw_root == other.resolve()


def test_settings_repr_describe_hide_secrets(tmp_path: Path, raw_root: Path) -> None:
    env_file = _env_file(
        tmp_path,
        raw_root,
        MASSIVE_API_KEY=SENTINEL,
        MASSIVE_S3_ACCESS_KEY=SENTINEL + "A",
        MASSIVE_S3_SECRET_KEY=SENTINEL + "B",
    )
    s = load_settings(env_file=env_file, environ={})
    d = s.describe()
    for text in (repr(s), str(s), repr(d), canonical_json(d)):
        assert SENTINEL not in text
    assert d["massive_api_key"] == "set"
    assert d["massive_s3_secret_key"] == "set"


def test_describe_missing_and_defaults(settings: Settings) -> None:
    d = settings.describe()
    assert d["massive_api_key"] == "missing"
    assert d["sec_user_agent"] == DEFAULT_SEC_USER_AGENT
    assert settings.api_sources == (
        settings.data_dir / "raw_api",
        settings.raw_root / "legacy/massive-api",
    )


def test_errors_never_contain_secrets(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(ConfigError) as e1:
        load_settings(env_file=tmp_path / "none.env", environ={"MASSIVE_API_KEY": SENTINEL})
    with pytest.raises(ConfigError) as e2:
        load_settings(
            env_file=tmp_path / "none.env",
            environ={"MASSIVE_API_KEY": SENTINEL, "TRDL_RAW_ROOT": str(missing)},
        )
    for e in (e1, e2):
        assert SENTINEL not in str(e.value) and SENTINEL not in repr(e.value)


def test_cli_config_show_hides_secrets(
    tmp_path: Path, raw_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    env_file = _env_file(tmp_path, raw_root, MASSIVE_S3_SECRET_KEY=SENTINEL_FILE)
    monkeypatch.setenv("TRDL_ENV_FILE", str(env_file))
    monkeypatch.setenv("MASSIVE_API_KEY", SENTINEL)
    monkeypatch.setenv("TRDL_DATA_DIR", str(tmp_path / "d"))
    assert cli.main(["config", "show"]) == 0
    out, err = capsys.readouterr()
    assert SENTINEL not in out + err and SENTINEL_FILE not in out + err
    assert "massive_api_key: set" in out
    assert "massive_s3_secret_key: set" in out
    assert "massive_s3_access_key: missing" in out
    assert str(raw_root.resolve()) in out


def test_cli_entrypoint_subprocess(tmp_path: Path, raw_root: Path) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRDL_", "MASSIVE_"))}
    env.update(
        TRDL_ENV_FILE=str(_env_file(tmp_path, raw_root)),
        MASSIVE_API_KEY=SENTINEL,
        TRDL_DATA_DIR=str(tmp_path / "d"),
    )
    r = subprocess.run(
        [sys.executable, "-m", "trdl.cli", "config", "show"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert SENTINEL not in r.stdout + r.stderr
    assert "massive_api_key: set" in r.stdout


def test_cli_config_error_exit_1(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["config", "show"]) == 1  # no TRDL_RAW_ROOT in isolated env
    assert "TRDL_RAW_ROOT" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["ingest", "bars", "--year", "2020"],
        ["ingest", "reference"],
        ["build", "all"],
        ["build", "identity"],
        ["quality", "report"],
        ["backtest", "sma-dip", "--period", "dev"],
        ["strategy", "hash", "sma-dip"],
        ["holdout", "unlock", "--strategy-hash", "abc", "--reason", "r"],
        ["holdout", "status"],
        ["runs", "list"],
        ["runs", "show", "X"],
    ],
)
def test_cli_stubs_exit_2(argv: list[str], capsys: pytest.CaptureFixture) -> None:
    assert cli.main(argv) == 2
    assert "not implemented" in capsys.readouterr().err


def test_cli_usage_error_exit_2(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["nonsense"]) == 2
    assert cli.main([]) == 2


# ---- T-CFG-2: raw-root write guard ----------------------------------------------------------


def test_ensure_writable_rejects_raw_root(raw_root: Path, tmp_path: Path) -> None:
    for p in (raw_root, raw_root / "a.csv", raw_root / "x" / "y" / "z.parquet"):
        with pytest.raises(RawRootWriteError):
            ensure_writable(p, raw_root)
    with pytest.raises(RawRootWriteError):
        ensure_writable(tmp_path / "elsewhere" / ".." / "raw_root" / "f", raw_root)
    assert ensure_writable(tmp_path / "ok" / "f", raw_root) == (tmp_path / "ok" / "f").resolve()
    # sibling with a shared name prefix is not "under" raw_root
    assert ensure_writable(tmp_path / "raw_root2" / "f", raw_root)


def test_ensure_writable_follows_symlinks(raw_root: Path, tmp_path: Path) -> None:
    link_dir = tmp_path / "innocent"
    link_dir.symlink_to(raw_root, target_is_directory=True)
    with pytest.raises(RawRootWriteError):
        ensure_writable(link_dir / "file.parquet", raw_root)
    (raw_root / "existing.csv").write_text("x")
    link_file = tmp_path / "f.csv"
    link_file.symlink_to(raw_root / "existing.csv")
    with pytest.raises(RawRootWriteError):
        ensure_writable(link_file, raw_root)
    # raw_root itself given via a symlink
    raw_link = tmp_path / "raw_link"
    raw_link.symlink_to(raw_root, target_is_directory=True)
    with pytest.raises(RawRootWriteError):
        ensure_writable(raw_root / "f", raw_link)


def test_atomic_write_guarded(settings: Settings) -> None:
    with pytest.raises(RawRootWriteError):
        atomic_write_bytes(settings.raw_root / "sub" / "x.bin", b"data", settings)
    assert list(settings.raw_root.iterdir()) == []
    out = atomic_write_bytes(DataPaths.from_settings(settings).manifest, b"{}", settings)
    assert out.read_bytes() == b"{}"
    assert not out.with_name(out.name + ".part").exists()


def test_data_dir_inside_raw_root_rejected(raw_root: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(
            env_file=tmp_path / "none.env",
            environ={"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(raw_root / "d")},
        )


# ---- data dir / api sources overrides -------------------------------------------------------


def test_data_dir_override(settings: Settings, data_dir: Path) -> None:
    assert settings.data_dir == data_dir.resolve()
    paths = DataPaths.from_settings(settings)
    assert paths.bars_raw_year(2017) == data_dir / "parquet/bars_raw/year=2017/data.parquet"
    assert paths.reference("splits") == data_dir / "parquet/reference/splits.parquet"
    assert paths.identity("ticker_map") == data_dir / "parquet/identity/ticker_map.parquet"
    assert paths.runlog == data_dir / "runs/runlog.duckdb"
    assert paths.manifest == data_dir / "parquet/_manifest.json"
    stamp = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
    assert paths.quality_report_dir(stamp) == data_dir / "reports/quality/20260102T030405Z"
    with pytest.raises(ValueError):
        paths.reference("nope")
    with pytest.raises(ValueError):
        paths.run_dir("../x")


def test_default_data_dir_is_project_data(raw_root: Path, tmp_path: Path) -> None:
    s = load_settings(env_file=tmp_path / "none.env", environ={"TRDL_RAW_ROOT": str(raw_root)})
    assert s.data_dir == s.project_root / "data"
    assert (s.project_root / "pyproject.toml").is_file()


def test_api_sources_override(raw_root: Path, tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    s = load_settings(
        env_file=tmp_path / "none.env",
        environ={"TRDL_RAW_ROOT": str(raw_root), "TRDL_API_SOURCES": f"{a}{os.pathsep}{b}"},
    )
    assert s.api_sources == (a.resolve(), b.resolve())


def test_utc_stamp_requires_aware() -> None:
    with pytest.raises(ValueError):
        utc_stamp(dt.datetime(2026, 1, 1))


# ---- hashing --------------------------------------------------------------------------------


def test_canonical_json_sorted_compact_repr_floats() -> None:
    a = {"b": 1, "a": [0.1, 1e-7, 1 / 3, 2.0], "c": {"z": None, "y": True}}
    b = {"c": {"y": True, "z": None}, "a": [0.1, 1e-7, 1 / 3, 2.0], "b": 1}
    out = canonical_json(a)
    assert out == canonical_json(b)
    assert out == ('{"a":[0.1,1e-07,0.3333333333333333,2.0],"b":1,"c":{"y":true,"z":null}}')
    assert " " not in out
    assert sha256_json(a) == sha256_json(b)


def test_canonical_json_types_and_rejects() -> None:
    obj = {"d": dt.date(2020, 1, 2), "t": (1, 2), "p": Path("a/b"), "s": {3, 1}}
    assert canonical_json(obj) == '{"d":"2020-01-02","p":"a/b","s":[1,3],"t":[1,2]}'
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(TypeError):
        canonical_json({"x": object()})


def test_canonical_json_stable_across_processes() -> None:
    code = (
        "from trdl.config import EngineConfig; from trdl.hashing import sha256_json;"
        "print(sha256_json(EngineConfig().to_dict()))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert outs == {sha256_json(EngineConfig().to_dict())}


def test_sha256_helpers(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    data = os.urandom(3 * (1 << 20) + 17)
    f.write_bytes(data)
    assert sha256_file(f) == sha256_bytes(data)
    assert sha256_bytes(b"") == ("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")


# ---- EngineConfig ---------------------------------------------------------------------------


def test_engine_config_defaults() -> None:
    c = EngineConfig()
    assert c.initial_cash == 100_000.0
    assert c.max_participation == 0.01
    assert c.stale_exit_sessions == 10
    assert [t.name for t in c.cost_tiers] == ["T1", "T2", "T3", "T4", "T5", "T6"]
    assert c.cost_tiers[2].min_mdv20_usd == 10e6 and c.cost_tiers[2].half_spread_bps == 12.0
    assert c.delist_haircut("unknown") == 0.30
    assert c.delist_haircut("failure") == 1.0
    assert c.delist_haircut("cash_buyout") == 0.0
    assert c.haircut_unknown_sensitivity == 1.0
    with pytest.raises(ValueError):
        c.delist_haircut("bogus")
    assert sha256_json(c.to_dict()) != sha256_json(EngineConfig(sell_fee_bps=0.4).to_dict())
    hash(c)  # frozen + hashable
