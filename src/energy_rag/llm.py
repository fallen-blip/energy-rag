"""Answer generators. 'none' needs no key and returns the retrieved passages."""

from __future__ import annotations

from typing import Protocol

import requests

from .config import Settings


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


class NoLLM:
    """Retrieval-only mode: free, offline, used in CI."""

    name = "none (retrieval only)"

    def generate(self, system: str, prompt: str) -> str:
        return ""


class ClaudeLLM:
    def __init__(self, model: str, effort: str = "low"):
        import anthropic  # optional dependency

        # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.name = f"Claude ({model})"

    def generate(self, system: str, prompt: str) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if this model declines, the API retries on a fallback model
            output_config={"effort": self.effort},
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(block.text for block in response.content if block.type == "text").strip()


class OllamaLLM:
    """Free local model through Ollama (https://ollama.com)."""

    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.name = f"Ollama ({model})"

    def generate(self, system: str, prompt: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def get_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "anthropic":
        return ClaudeLLM(settings.anthropic_model, settings.anthropic_effort)
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings.ollama_model, settings.ollama_url)
    return NoLLM()
