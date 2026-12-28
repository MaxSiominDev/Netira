import json
from collections.abc import Iterator
from functools import partial
from importlib.resources import files
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import BaseModel

from netira.ai.agent import Agent
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.ai.tools import ToolRegistry
from netira.analysis.evidence import Nonblank
from netira.config import ConfigurationError, Settings
from netira.storage import BudgetExhaustedError, RunStore

from .store import load_translation, save_translation, translation_key

if TYPE_CHECKING:
    from netira.analysis.pipeline import ClientFactory


# Keep each field intact even when it exceeds this soft limit
_BATCH_BYTES = 7 * 1024


def _batches(fields: dict[str, str]) -> Iterator[dict[str, str]]:
    batch: dict[str, str] = {}
    size = 0
    for key, text in fields.items():
        cost = len(json.dumps({key: text}, ensure_ascii=False).encode())
        if batch and size + cost > _BATCH_BYTES:
            yield batch
            batch = {}
            size = 0
        batch[key] = text
        size += cost
    if batch:
        yield batch


class TranslatedField(BaseModel, extra="forbid"):
    id: str
    text: Nonblank


class Translation(BaseModel, extra="forbid"):
    fields: tuple[TranslatedField, ...]


def _complete(fields: dict[str, str], result: Translation) -> bool:
    return (
        len(result.fields) == len(fields)
        and {item.id for item in result.fields} == fields.keys()
    )


async def translate(
    store: RunStore,
    run_id: UUID,
    settings: Settings,
    client_factory: "ClientFactory",
    language: str,
    fields: dict[str, str],
    *,
    skip_error: str | None = None,
) -> dict[str, str]:
    if language == "en" or not fields:
        return fields
    prompt = files("netira.reporting") / "prompts" / "translation.md"
    instructions = prompt.read_text(encoding="utf-8")
    translations: dict[str, str] = {}
    pending = []
    for batch in _batches(fields):
        key = translation_key(store, run_id, batch, instructions)
        saved = load_translation(store, run_id, language, key)
        if saved is None:
            pending.append((key, batch))
        else:
            translations.update(saved)
    if not pending:
        return translations
    if skip_error:
        raise ModelError(skip_error)

    config = store.analysis.load_config(run_id)
    if config and (config.endpoint, config.api, config.model) != (
        settings.llm_endpoint,
        settings.llm_api,
        settings.llm_model,
    ):
        raise ModelError("MODEL_CONFIG_CHANGED")

    executor = LLMRequestExecutor(
        store,
        timeout_seconds=settings.llm_timeout_seconds,
        reserve=store.reserve_translation_request,
    )
    agent = Agent(executor, tool_round_limit=settings.llm_tool_round_limit)
    for index, (key, batch) in enumerate(pending):
        run = store.get_run(run_id)
        remaining = run.llm_request_limit - run.llm_requests_used
        needed = len(pending) - index
        if needed > remaining:
            raise BudgetExhaustedError(
                f"Translation batches remaining: {needed}. Model requests available: {remaining}."
            )
        try:
            async with client_factory(settings) as client:
                response = await agent.run(
                    client,
                    instructions=instructions,
                    prompt=json.dumps(
                        {"language": language, "fields": batch}, ensure_ascii=False
                    ),
                    tools=ToolRegistry(run_id),
                    output_type=Translation,
                    validate=partial(_complete, batch),
                )
        except ConfigurationError:
            raise ModelError("MODEL_CREDENTIALS") from None
        values = {item.id: item.text for item in response.fields}
        save_translation(store, run_id, language, key, values)
        translations.update(values)
    return translations
