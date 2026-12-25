from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from openai import AsyncOpenAI, Omit

from netira.ai.client import LLMClient
from netira.ai.errors import ModelError
from netira.config import Settings

from .chat import ChatCompletionsClient
from .responses import ResponsesClient

MAX_REQUEST_BYTES = 256 * 1024


class _EndpointClient(AsyncOpenAI):
    @property
    def default_headers(self) -> dict[str, str | Omit]:
        # SDK defaults inherit custom headers and account identifiers from the environment.
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }


async def _check_size(request: httpx2.Request) -> None:
    if len(request.content) > MAX_REQUEST_BYTES:
        raise ModelError("MODEL_REQUEST_TOO_LARGE")


@asynccontextmanager
async def open_client(
    settings: Settings, *, transport: httpx2.AsyncBaseTransport | None = None
) -> AsyncIterator[LLMClient]:
    url, key = settings.llm_credentials()
    async with httpx2.AsyncClient(
        transport=transport,
        follow_redirects=False,
        trust_env=False,
        event_hooks={"request": [_check_size]},
    ) as http:
        sdk = _EndpointClient(
            api_key=key,
            base_url=url,
            http_client=http,
            max_retries=0,
            timeout=settings.llm_timeout_seconds,
        )
        adapter = (
            ResponsesClient
            if settings.llm_api == "responses"
            else ChatCompletionsClient
        )
        yield adapter(sdk, settings.llm_model, settings.llm_max_output_tokens)
