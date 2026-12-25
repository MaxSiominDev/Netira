from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NETIRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        dotenv_filtering="only_existing",
        hide_input_in_errors=True,
    )

    log_level: LogLevel = "INFO"
    data_dir: Path = Path("data")
    telegram_api_id: PositiveInt | None = Field(default=None, repr=False)
    telegram_api_hash: SecretStr | None = Field(default=None, repr=False, exclude=True)
    telegram_request_limit: PositiveInt = 60

    @field_validator("telegram_api_id", mode="before")
    @classmethod
    def allow_empty_api_id(cls, value: object) -> object:
        return None if value == "" else value

    def telegram_credentials(self) -> tuple[int, str]:
        api_hash = self.telegram_api_hash
        if (
            self.telegram_api_id is None
            or not api_hash
            or not api_hash.get_secret_value().strip()
        ):
            raise ValueError(
                "Set NETIRA_TELEGRAM_API_ID and NETIRA_TELEGRAM_API_HASH for live access"
            )
        return self.telegram_api_id, api_hash.get_secret_value().strip()

    @field_validator("data_dir", mode="before")
    @classmethod
    def reject_blank_data_dir(cls, value: object) -> object:
        if isinstance(value, (str, Path)) and not str(value).strip():
            raise ValueError("Data directory must not be blank")
        return value
