"""
LLM Client - Unified interface for different LLM providers

This module provides a clean abstraction over different LLM APIs,
making it easy to switch between providers.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMResponse:
    """Standardized response from any LLM"""
    content: str
    model: str
    usage: dict | None = None


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients"""

    @abstractmethod
    def complete(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        """Send a prompt and get a completion"""
        pass

    @abstractmethod
    def chat(self, messages: list[dict]) -> LLMResponse:
        """Send a conversation and get a response"""
        pass


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic's Claude models"""

    def __init__(self, api_key: str | None = None, model: str = "claude-sonnet-4-20250514"):
        from anthropic import Anthropic

        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not found. Set it in .env or pass directly.")

        self.client = Anthropic(api_key=self.api_key)
        self.model = model

    def complete(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        """Simple completion with optional system prompt"""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt or "You are a helpful medical analysis assistant.",
            messages=[{"role": "user", "content": prompt}]
        )

        return LLMResponse(
            content=message.content[0].text,
            model=self.model,
            usage={
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens
            }
        )

    def chat(self, messages: list[dict], system_prompt: str | None = None) -> LLMResponse:
        """Multi-turn conversation"""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt or "You are a helpful medical analysis assistant.",
            messages=messages
        )

        return LLMResponse(
            content=message.content[0].text,
            model=self.model,
            usage={
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens
            }
        )


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI's GPT models (also works with GitHub Models)"""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4-turbo-preview",
        base_url: str | None = None
    ):
        from openai import OpenAI

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found. Set it in .env or pass directly.")

        # Support custom base URLs (for GitHub Models, Azure, etc.)
        client_kwargs = {"api_key": self.api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        self.model = model

    def complete(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        """Simple completion with optional system prompt"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            usage={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens
            }
        )

    def chat(self, messages: list[dict], system_prompt: str | None = None) -> LLMResponse:
        """Multi-turn conversation"""
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            max_tokens=4096
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            usage={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens
            }
        )


class GitHubModelsClient(BaseLLMClient):
    """
    Client for GitHub Models - FREE with GitHub Copilot subscription!

    Available models include:
    - gpt-4o, gpt-4o-mini (OpenAI)
    - claude-3.5-sonnet (Anthropic) - Coming soon
    - Mistral, Llama, and more

    Get your token at: https://github.com/settings/tokens
    Create a token with no special scopes needed.
    """

    GITHUB_MODELS_URL = "https://models.inference.ai.azure.com"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o"
    ):
        from openai import OpenAI

        self.api_key = api_key or os.getenv("GITHUB_TOKEN")
        if not self.api_key:
            raise ValueError(
                "GITHUB_TOKEN not found. Get one at https://github.com/settings/tokens "
                "(no special scopes needed). Set it in .env or pass directly."
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.GITHUB_MODELS_URL
        )
        self.model = model

    def complete(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        """Simple completion with optional system prompt"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            usage={
                "input_tokens": getattr(response.usage, 'prompt_tokens', None),
                "output_tokens": getattr(response.usage, 'completion_tokens', None)
            } if response.usage else None
        )

    def chat(self, messages: list[dict], system_prompt: str | None = None) -> LLMResponse:
        """Multi-turn conversation"""
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            max_tokens=4096
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            usage={
                "input_tokens": getattr(response.usage, 'prompt_tokens', None),
                "output_tokens": getattr(response.usage, 'completion_tokens', None)
            } if response.usage else None
        )


def create_llm_client(provider: str = "anthropic", **kwargs) -> BaseLLMClient:
    """
    Factory function to create an LLM client

    Args:
        provider: "anthropic", "openai", or "github" (free with Copilot!)
        **kwargs: Additional arguments passed to the client constructor

    Returns:
        An LLM client instance

    Example:
        # Use GitHub Models (FREE with Copilot subscription)
        client = create_llm_client("github", model="gpt-4o")

        # Use Anthropic directly
        client = create_llm_client("anthropic", model="claude-sonnet-4-20250514")

        response = client.complete("Analyze this symptom...")
    """
    providers = {
        "anthropic": AnthropicClient,
        "openai": OpenAIClient,
        "github": GitHubModelsClient,
    }

    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Choose from: {list(providers.keys())}")

    return providers[provider](**kwargs)
