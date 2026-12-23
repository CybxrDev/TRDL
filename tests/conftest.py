"""Shared fixtures. Tests never read the real `.env` or the real raw root."""

from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from trdl.config import Settings, load_settings

ISOLATED_VARS = (
    "TRDL_RAW_ROOT",
    "TRDL_DATA_DIR",
    "TRDL_API_SOURCES",
    "TRDL_ENV_FILE",
    "TRDL_PERIODS_OVERRIDE",
    "MASSIVE_API_KEY",
    "MASSIVE_S3_ACCESS_KEY",
    "MASSIVE_S3_SECRET_KEY",
    "SEC_USER_AGENT",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Strip real TRDL/Massive settings and point `.env` lookup at an empty temp file."""
    for var in ISOLATED_VARS:
        monkeypatch.delenv(var, raising=False)
    empty = tmp_path_factory.mktemp("envfile") / ".env"
    empty.write_text("")
    monkeypatch.setenv("TRDL_ENV_FILE", str(empty))


_DiskUsage = namedtuple("_DiskUsage", "total used free")


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report 100 GiB free, so the free-disk floor does not depend on the machine running this."""
    usage = _DiskUsage(200 * 2**30, 100 * 2**30, 100 * 2**30)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage)


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    p = tmp_path / "raw_root"
    p.mkdir()
    return p


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def settings(raw_root: Path, data_dir: Path, tmp_path: Path) -> Settings:
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    return load_settings(
        env_file=env_file,
        environ={"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(data_dir)},
    )
