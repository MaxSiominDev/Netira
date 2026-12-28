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
    assert settings.telegram_request_limit == 60
    with pytest.raises(ValueError, match="NETIRA_TELEGRAM_API_ID"):
        settings.telegram_credentials()


def test_offline_settings_accept_example_env_file() -> None:
    example = Path(__file__).resolve().parents[1] / ".env.example"
    Path(".env").write_bytes(example.read_bytes())
    settings = Settings()
    assert settings.telegram_request_limit == 60
    assert settings.llm_model == Settings.model_fields["llm_model"].default
    with pytest.raises(ValueError):
        settings.telegram_credentials()


def test_live_credentials_and_custom_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NETIRA_TELEGRAM_API_ID", "123")
    monkeypatch.setenv("NETIRA_TELEGRAM_API_HASH", "test-token")
    monkeypatch.setenv("NETIRA_TELEGRAM_REQUEST_LIMIT", "72")
    settings = Settings()
    assert settings.telegram_credentials() == (123, "test-token")
    assert settings.telegram_request_limit == 72
    assert "test-token" not in repr(settings)
    assert "test-token" not in settings.model_dump_json()


@pytest.mark.parametrize("value", ["-1", "0", "hello"])
def test_invalid_request_limit(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("NETIRA_TELEGRAM_REQUEST_LIMIT", value)
    with pytest.raises(ValidationError):
        Settings()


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


def test_model_defaults_do_not_require_live_access() -> None:
    settings = Settings()
    assert settings.llm_api == "responses"
    assert settings.llm_model == "gpt-6.1-terra"
    assert settings.llm_request_limit == 40
    assert settings.llm_tool_round_limit == 6
    assert settings.llm_timeout_seconds == 60
    assert settings.llm_max_output_tokens == 32768
    assert settings.classification_batch_size == 50
    with pytest.raises(ValueError, match="NETIRA_OPENAI_API_KEY"):
        settings.llm_credentials()


def test_explicit_keys_are_isolated_by_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid/v1")
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "official-token")
    monkeypatch.setenv("NETIRA_LLM_API_KEY", "custom-token")
    monkeypatch.setenv("NETIRA_LLM_BASE_URL", "")
    assert Settings().llm_credentials() == (
        "https://api.openai.com/v1",
        "official-token",
    )

    monkeypatch.setenv("NETIRA_LLM_API", "chat_completions")
    monkeypatch.setenv("NETIRA_LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("NETIRA_LLM_MODEL", "local-model")
    settings = Settings()
    assert settings.llm_api == "chat_completions"
    assert settings.llm_model == "local-model"
    assert settings.llm_credentials() == ("http://localhost:11434/v1", "custom-token")
    for secret in ("official-token", "custom-token"):
        assert secret not in repr(settings)
        assert secret not in settings.model_dump_json()


def test_custom_host_needs_its_own_model_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "official-token")
    monkeypatch.setenv("NETIRA_LLM_BASE_URL", "https://other.invalid/v1")
    with pytest.raises(ValueError, match="NETIRA_LLM_MODEL"):
        Settings().llm_credentials()
    monkeypatch.setenv("NETIRA_LLM_MODEL", "other-model")
    monkeypatch.setenv("NETIRA_LLM_API_KEY", "   ")
    with pytest.raises(ValueError, match="NETIRA_LLM_API_KEY"):
        Settings().llm_credentials()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("API", "unsupported"),
        ("MODEL", "  "),
        ("REQUEST_LIMIT", "0"),
        ("TOOL_ROUND_LIMIT", "-1"),
        ("TIMEOUT_SECONDS", "0"),
        ("MAX_OUTPUT_TOKENS", "0"),
        ("BASE_URL", "   "),
        ("BASE_URL", "ftp://example.com"),
        ("BASE_URL", "https://user:pass@example.com"),
        ("BASE_URL", "https://example.com/v1?key=secret"),
        ("BASE_URL", "https://example.com/v1#path"),
    ],
)
def test_invalid_model_settings(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NETIRA_LLM_" + name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_classification_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NETIRA_CLASSIFICATION_BATCH_SIZE", "12")
    assert Settings().classification_batch_size == 12
    monkeypatch.setenv("NETIRA_CLASSIFICATION_BATCH_SIZE", "0")
    with pytest.raises(ValidationError, match="classification_batch_size"):
        Settings()


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6.2-sol"])
def test_tool_capabilities_are_specific_to_the_endpoint_and_model(model: str) -> None:
    Settings(llm_api="responses", llm_model=model).check_tool_support()
    Settings(llm_api="chat_completions", llm_model="gpt-6-luna").check_tool_support()
    Settings.model_validate(
        {
            "llm_api": "chat_completions",
            "llm_model": model,
            "llm_base_url": "https://custom.example/v1",
        }
    ).check_tool_support()
