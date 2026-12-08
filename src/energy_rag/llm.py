"""Answer generators. 'none' needs no key and returns the retrieved passages."""

from __future__ import annotations

import os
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


class OpenAICompatibleLLM:
    """Any server that speaks the OpenAI chat completions API.

    Works with hosted APIs (OpenAI, Groq, Together, GitHub Models) and local servers
    (vLLM, LM Studio, llama.cpp). Only `requests` is needed, no vendor SDK.
    """

    def __init__(self, model: str, base_url: str, api_key: str | None = None, temperature: float = 0.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.temperature = temperature
        self.name = f"{model} via {self.base_url}"

    def generate(self, system: str, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            timeout=300,
        )
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"]["content"] or "").strip()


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
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(settings.llm_model, settings.llm_base_url)
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings.ollama_model, settings.ollama_url)
    return NoLLM()
