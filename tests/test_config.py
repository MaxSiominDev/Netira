import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from netira.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith("NETIRA_"):
            monkeypatch.delenv(key)


def test_defaults_without_dotenv() -> None:
    settings = Settings()

    assert settings.log_level == "INFO"
    assert settings.data_dir == Path("data")
    assert not settings.data_dir.exists()


def test_dotenv_only_reads_netira_settings() -> None:
    Path(".env").write_text(
        'NETIRA_DATA_DIR="café reports"\nLOG_LEVEL=DEBUG\nOTHER_APP_KEY=unused\n',
        encoding="utf-8",
    )

    settings = Settings()

    assert settings.data_dir == Path("café reports")
    assert settings.log_level == "INFO"


def test_settings_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("NETIRA_LOG_LEVEL=WARNING\n", encoding="utf-8")
    assert Settings().log_level == "WARNING"

    monkeypatch.setenv("NETIRA_LOG_LEVEL", "ERROR")
    assert Settings().log_level == "ERROR"
    assert Settings(log_level="DEBUG").log_level == "DEBUG"


@pytest.mark.parametrize("value", ["", "  \t"])
def test_rejects_blank_data_dir(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("NETIRA_DATA_DIR", value)

    with pytest.raises(ValidationError, match="data_dir"):
        Settings()


def test_rejects_empty_data_dir_in_dotenv() -> None:
    Path(".env").write_text("NETIRA_DATA_DIR=\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="data_dir"):
        Settings()


def test_rejects_blank_path_argument() -> None:
    with pytest.raises(ValidationError, match="data_dir"):
        Settings(data_dir=Path("   "))


@pytest.mark.parametrize("value", [".", " reports "])
def test_preserves_nonblank_data_dir(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("NETIRA_DATA_DIR", value)

    assert Settings().data_dir == Path(value)


def test_invalid_level_reports_field_without_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NETIRA_LOG_LEVEL", "sensitive-value")

    with pytest.raises(ValidationError, match="log_level") as exc:
        Settings()

    assert "sensitive-value" not in str(exc.value)
