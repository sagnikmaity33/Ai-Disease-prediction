from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from backend.app.config import Settings
from backend.app.utils.exceptions import LLMAvailabilityError

T = TypeVar("T", bound=BaseModel)

DEFAULT_LLM_MODEL = "openai/gpt-4o-mini"


class OpenRouterClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.openrouter_api_key)

    def complete(
        self, agent_name: str, system: str, payload: dict[str, object], response_model: type[T]
    ) -> T:
        if not self.enabled:
            raise LLMAvailabilityError("No OpenRouter API key configured")
        model = self.settings.llm_models.get(agent_name) or DEFAULT_LLM_MODEL
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Return only JSON matching the requested schema."},
                {"role": "user", "content": _json_dumps(payload)},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(base_url=self.settings.openrouter_base_url, timeout=30.0) as client:
                response = client.post("/chat/completions", json=body, headers=headers)
            if response.status_code != 200:
                raise LLMAvailabilityError(f"OpenRouter returned HTTP {response.status_code}")
            content = response.json()["choices"][0]["message"]["content"]
            return response_model.model_validate_json(content)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValidationError) as exc:
            raise LLMAvailabilityError(
                f"Invalid OpenRouter response: {type(exc).__name__}"
            ) from exc


def _json_dumps(payload: dict[str, object]) -> str:
    import json

    return json.dumps(payload, sort_keys=True, default=str)
