from typing import Literal, Self

from pydantic import BaseModel, PositiveInt

from netira.analysis import RULES_VERSION
from netira.config import ConfigurationError, Settings
from netira.taxonomy import Taxonomy

from .prompts import prompt_hashes

type DemoMode = Literal["demo_offline", "demo_live_llm"]


class AnalysisConfig(BaseModel, frozen=True, extra="forbid"):
    taxonomy: Taxonomy
    batch_size: PositiveInt
    model: str
    api: Literal["responses", "chat_completions"]
    endpoint: str
    prompt_hashes: dict[str, str]
    rules_version: int
    tool_round_limit: PositiveInt
    max_output_tokens: PositiveInt
    demo_mode: DemoMode | None = None

    @classmethod
    def capture(
        cls,
        settings: Settings,
        taxonomy: Taxonomy,
        *,
        demo_mode: DemoMode | None = None,
    ) -> Self:
        return cls(
            taxonomy=taxonomy,
            demo_mode=demo_mode,
            batch_size=settings.classification_batch_size,
            model=settings.llm_model,
            api=settings.llm_api,
            endpoint=settings.llm_endpoint,
            prompt_hashes=prompt_hashes(),
            rules_version=RULES_VERSION,
            tool_round_limit=settings.llm_tool_round_limit,
            max_output_tokens=settings.llm_max_output_tokens,
        )

    def check_resume(self, settings: Settings, taxonomy: Taxonomy | None) -> None:
        current = self.capture(settings, taxonomy or self.taxonomy)
        if "classification_batch_size" not in settings.model_fields_set:
            current = current.model_copy(update={"batch_size": self.batch_size})
        for name in type(self).model_fields:
            if getattr(self, name) != getattr(current, name):
                raise ConfigurationError(f"Cannot resume with different {name}")
