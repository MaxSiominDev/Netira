from pathlib import Path
from typing import Literal

from pydantic import field_validator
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

    @field_validator("data_dir", mode="before")
    @classmethod
    def reject_blank_data_dir(cls, value: object) -> object:
        if isinstance(value, (str, Path)) and not str(value).strip():
            raise ValueError("Data directory must not be blank")
        return value
