"""Swappable chat-model providers: the Strategy pattern.

    Strategy interface   ModelProvider    (protocol: name, default_model, create())
    Concrete strategies  BedrockProvider, OpenRouterProvider, ...
    Context              get_chat_model() (picks a strategy at runtime)

Every strategy returns the same LangChain type, ``BaseChatModel``, so agents,
graphs and ``create_agent`` never need to know which provider is behind it.

    from langgraph_bedrock.llm_providers import get_chat_model

    llm = get_chat_model()                                # provider from $LLM_PROVIDER (default: bedrock)
    llm = get_chat_model("openrouter")                    # choose a provider explicitly
    llm = get_chat_model("openrouter", "openai/gpt-5.2")  # ...and a specific model
    llm = get_chat_model("bedrock", max_tokens=512)       # extra kwargs go to the model class

    agent = create_agent(model=get_chat_model(), tools=[...])

Adding a provider: write a class with ``name``, ``default_model`` and
``create(model, **kwargs)``, and decorate it with ``@register_provider``.
Nothing else changes.

Environment:
    LLM_PROVIDER         default provider name ("bedrock" if unset)
    LLM_MODEL            default model id, used only when LLM_PROVIDER picks the provider
    AWS_REGION           Bedrock region (default us-east-1)
    OPENROUTER_API_KEY   required for the openrouter provider

Try it:  uv run python -m langgraph_bedrock.llm_providers [provider] [model]
"""

from __future__ import annotations

import os
import sys
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel


# --- Strategy interface --------------------------------------------------------


class ModelProvider(Protocol):
    """What every provider strategy must offer."""

    name: str
    default_model: str

    def create(self, model: str, **kwargs: Any) -> BaseChatModel: ...


_REGISTRY: dict[str, ModelProvider] = {}


def register_provider(cls: type) -> type:
    """Class decorator: make a strategy selectable by its ``name``."""
    instance = cls()
    _REGISTRY[instance.name] = instance
    return cls


def available_providers() -> list[str]:
    return sorted(_REGISTRY)


# --- Concrete strategies ---------------------------------------------------------
# Each imports its LangChain integration inside create(), so using one provider
# never requires the others' packages or credentials.


@register_provider
class BedrockProvider:
    """Models on AWS Bedrock. Credentials come from the EC2 instance role."""

    name = "bedrock"
    # Bedrock needs inference-profile IDs (us./global. prefix) for these models.
    default_model = "us.anthropic.claude-sonnet-5"

    def create(self, model: str, **kwargs: Any) -> BaseChatModel:
        from langchain_aws import ChatBedrockConverse

        kwargs.setdefault("region_name", os.getenv("AWS_REGION", "us-east-1"))
        return ChatBedrockConverse(model=model, **kwargs)


@register_provider
class OpenRouterProvider:
    """Any model on OpenRouter: one API key, many vendors."""

    name = "openrouter"
    default_model = "z-ai/glm-5.2"

    def create(self, model: str, **kwargs: Any) -> BaseChatModel:
        from langchain_openrouter import ChatOpenRouter

        if not (kwargs.get("api_key") or os.getenv("OPENROUTER_API_KEY")):
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        return ChatOpenRouter(model=model, **kwargs)


# --- Context: the only function callers use ------------------------------------------


def get_chat_model(
    provider: str | None = None, model: str | None = None, **kwargs: Any
) -> BaseChatModel:
    """Build a chat model with the chosen provider strategy.

    provider: registry name; falls back to $LLM_PROVIDER, then "bedrock".
    model:    model id; falls back to $LLM_MODEL (only when the provider also came
              from the environment, so a model id never leaks to another
              provider), then the provider's default.
    kwargs:   passed straight to the provider's model class (max_tokens, ...).
    """
    from_env = provider is None
    name = (provider or os.getenv("LLM_PROVIDER", "bedrock")).lower()
    try:
        strategy = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown provider {name!r}; available: {', '.join(available_providers())}"
        ) from None

    model = model or (os.getenv("LLM_MODEL") if from_env else None) or strategy.default_model
    return strategy.create(model, **kwargs)


if __name__ == "__main__":
    llm = get_chat_model(*sys.argv[1:3])
    print(f"[{type(llm).__name__}]", llm.invoke("In one sentence: what is the Strategy pattern?").text)
