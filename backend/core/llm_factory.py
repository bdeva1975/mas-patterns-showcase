"""LLM provider factory.

One place to construct chat models. Every pattern asks this factory for a
model instead of importing a provider package directly — so switching
between OpenAI and Anthropic (or adding a third provider later) touches
exactly one file.
"""

import truststore

truststore.inject_into_ssl()

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

Provider = Literal["openai", "anthropic"]

DEFAULT_MODELS: dict[Provider, str] = {
    "openai": os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"),
    "anthropic": os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-3-5-haiku-latest"),
}


@lru_cache(maxsize=None)
def get_llm(
    provider: Provider | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Return a chat model for the requested provider.

    Args:
        provider: "openai" or "anthropic". Defaults to env LLM_PROVIDER,
            falling back to "openai".
        model: Model name override. Defaults per provider.
        temperature: Sampling temperature; 0.0 for deterministic demos.
    """
    provider = provider or os.getenv("LLM_PROVIDER", "openai")  # type: ignore[assignment]

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or DEFAULT_MODELS["openai"], temperature=temperature)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model or DEFAULT_MODELS["anthropic"], temperature=temperature)

    raise ValueError(f"Unknown LLM provider: {provider!r}. Use 'openai' or 'anthropic'.")