import re
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class ConfigurationError(ValueError):
    """A configuration problem with a message safe to display in the CLI"""


class OutputSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NETIRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        dotenv_filtering="only_existing",
        hide_input_in_errors=True,
    )

    log_level: LogLevel = "INFO"
    data_dir: Path = Path("data")
    report_language: str = "en"

    @field_validator("report_language")
    @classmethod
    def normalize_language(cls, value: str) -> str:
        # Also used as a filename component for translated reports
        if not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8}){0,3}", value):
            raise ValueError("Expected a language code such as en, he or pt-BR")
        return value.lower()

    @field_validator("data_dir", mode="before")
    @classmethod
    def reject_blank_data_dir(cls, value: object) -> object:
        if isinstance(value, (str, Path)) and not str(value).strip():
            raise ValueError("Data directory must not be blank")
        return value


class Settings(OutputSettings):
    telegram_api_id: PositiveInt | None = Field(default=None, repr=False)
    telegram_api_hash: SecretStr | None = Field(default=None, repr=False, exclude=True)
    telegram_request_limit: PositiveInt = 60

    llm_api: Literal["responses", "chat_completions"] = "responses"
    llm_model: str = "gpt-6.1-terra"
    llm_base_url: HttpUrl | None = None
    openai_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    llm_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    llm_request_limit: PositiveInt = 40
    llm_tool_round_limit: PositiveInt = 6
    llm_timeout_seconds: PositiveInt = 60
    llm_max_output_tokens: PositiveInt = 32768
    classification_batch_size: PositiveInt = 50

    @field_validator("llm_model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not value.strip() or not value.isprintable():
            raise ValueError("Invalid model name")
        return value.strip()

    @field_validator("llm_base_url")
    @classmethod
    def validate_endpoint(cls, url: HttpUrl | None) -> HttpUrl | None:
        if url and any(
            part is not None
            for part in (url.username, url.password, url.query, url.fragment)
        ):
            raise ValueError(
                "Model endpoint cannot contain credentials, query or fragment"
            )
        return url

    @property
    def llm_endpoint(self) -> str:
        return (
            str(self.llm_base_url) if self.llm_base_url else "https://api.openai.com/v1"
        )

    def check_tool_support(self) -> None:
        if (
            self.llm_api == "chat_completions"
            and self.llm_model in {"gpt-6.1-terra", "gpt-6.2-sol"}
            and self.llm_endpoint.rstrip("/") == "https://api.openai.com/v1"
        ):
            raise ConfigurationError(
                f"OpenAI {self.llm_model} requires NETIRA_LLM_API=responses for tool calls. "
                "For Chat Completions use NETIRA_LLM_MODEL=gpt-6-luna."
            )

    def llm_credentials(self) -> tuple[str, str]:
        if self.llm_base_url is None:
            key = self.openai_api_key
            setting = "NETIRA_OPENAI_API_KEY"
        else:
            if "llm_model" not in self.model_fields_set:
                raise ConfigurationError("Set NETIRA_LLM_MODEL for a custom endpoint")
            key = self.llm_api_key
            setting = "NETIRA_LLM_API_KEY"

        secret = key.get_secret_value().strip() if key else ""
        if not secret:
            raise ConfigurationError(f"Set {setting} for model access")
        return self.llm_endpoint, secret

    @field_validator("telegram_api_id", "llm_base_url", mode="before")
    @classmethod
    def empty_setting_as_none(cls, value: object) -> object:
        return None if value == "" else value

    def telegram_credentials(self) -> tuple[int, str]:
        api_hash = self.telegram_api_hash
        if (
            self.telegram_api_id is None
            or not api_hash
            or not api_hash.get_secret_value().strip()
        ):
            raise ConfigurationError(
                "Set NETIRA_TELEGRAM_API_ID and NETIRA_TELEGRAM_API_HASH for live access"
            )
        return self.telegram_api_id, api_hash.get_secret_value().strip()
