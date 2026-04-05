"""
llm.py – Provider-agnostic LLM client
======================================
Supports free/local providers in priority order:

  1. GitHub Models  – FREE with any GitHub account (needs GITHUB_TOKEN)
                      Endpoint: https://models.inference.ai.azure.com
                      Models: gpt-4o-mini, Meta-Llama-3.1-70B, Phi-4, Mistral-Large ...
                      Perfect if you already have GitHub Copilot.

  2. Ollama         – FREE, fully local, no internet needed
                      Install: https://ollama.com  then  `ollama pull llama3.2`
                      Endpoint: http://localhost:11434

  3. Groq           – FREE tier (generous rate limits, very fast)
                      Models: llama-3.3-70b-versatile, mixtral-8x7b ...

  4. Google Gemini  – FREE tier (gemini-1.5-flash)

  5. OpenAI         – Fallback if you add a key later

All providers use the OpenAI-compatible API so one client handles everything.

Set ONE of these in your .env:
  GITHUB_TOKEN=ghp_...          # GitHub personal access token (Copilot users already have this)
  OLLAMA_MODEL=llama3.2         # triggers local Ollama
  GROQ_API_KEY=gsk_...
  GEMINI_API_KEY=...
  OPENAI_API_KEY=sk-...         # fallback
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

log = logging.getLogger("mcp-gcloud.llm")


@dataclass
class Provider:
    name: str
    client: OpenAI
    model: str


def get_provider() -> Provider:
    """
    Auto-detect the best available free provider from environment variables.
    Returns a configured Provider ready to call.
    """

    # ── 1. GitHub Models (best if you have Copilot) ──────────────────────────
    github_token = os.environ.get("GITHUB_TOKEN", "")
    github_model = os.environ.get("GITHUB_MODEL", "gpt-4o-mini")
    if github_token:
        log.info("Provider: GitHub Models (%s)", github_model)
        client = OpenAI(
            base_url="https://models.inference.ai.azure.com",
            api_key=github_token,
        )
        return Provider(name="github_models", client=client, model=github_model)

    # ── 2. Ollama (local, fully offline) ─────────────────────────────────────
    ollama_model = os.environ.get("OLLAMA_MODEL", "")
    if ollama_model:
        ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")
        log.info("Provider: Ollama local (%s @ %s)", ollama_model, ollama_url)
        client = OpenAI(base_url=ollama_url, api_key="ollama")
        return Provider(name="ollama", client=client, model=ollama_model)

    # ── 3. Groq (free tier, extremely fast) ──────────────────────────────────
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if groq_key:
        groq_model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        log.info("Provider: Groq (%s)", groq_model)
        client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
        )
        return Provider(name="groq", client=client, model=groq_model)

    # ── 4. Google Gemini (free tier) ─────────────────────────────────────────
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    if gemini_key:
        gemini_model = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        log.info("Provider: Google Gemini (%s)", gemini_model)
        client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=gemini_key,
        )
        return Provider(name="gemini", client=client, model=gemini_model)

    # ── 5. OpenAI (paid, last resort) ────────────────────────────────────────
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if openai_key:
        openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        log.info("Provider: OpenAI (%s)", openai_model)
        client = OpenAI(api_key=openai_key)
        return Provider(name="openai", client=client, model=openai_model)

    raise RuntimeError(
        "No LLM provider configured.\n\n"
        "Quickest free option (GitHub Copilot users):\n"
        "  1. Go to https://github.com/settings/tokens → Generate new token (classic)\n"
        "  2. No scopes needed – just create it\n"
        "  3. Add to .env:  GITHUB_TOKEN=ghp_...\n\n"
        "Local option (no internet):\n"
        "  1. Install Ollama: https://ollama.com\n"
        "  2. Run: ollama pull llama3.2\n"
        "  3. Add to .env:  OLLAMA_MODEL=llama3.2\n\n"
        "Free cloud option:\n"
        "  Sign up at groq.com → API Keys → Add to .env: GROQ_API_KEY=gsk_...\n"
    )


def chat(provider: Provider, system: str, user: str, max_tokens: int = 2048) -> str:
    """Simple single-turn chat. Returns assistant text."""
    resp = provider.client.chat.completions.create(
        model=provider.model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.1,  # low temp = more deterministic commands
    )
    return resp.choices[0].message.content or ""


def chat_messages(
    provider: Provider,
    system: str,
    messages: list[dict],
    max_tokens: int = 1024,
) -> str:
    """Multi-turn chat. Returns assistant text."""
    all_messages = [{"role": "system", "content": system}] + messages
    resp = provider.client.chat.completions.create(
        model=provider.model,
        max_tokens=max_tokens,
        messages=all_messages,
        temperature=0.1,
    )
    return resp.choices[0].message.content or ""


# ─── Available free models reference ─────────────────────────────────────────
FREE_MODELS = {
    "github_models": [
        "gpt-4o-mini",                    # best balance
        "gpt-4o",                         # more capable
        "Meta-Llama-3.1-70B-Instruct",    # open source, strong
        "Meta-Llama-3.1-8B-Instruct",     # lighter/faster
        "Phi-4",                           # Microsoft, very good at code
        "Phi-3.5-MoE-instruct",
        "Mistral-Large",
        "Mistral-Nemo",
    ],
    "ollama": [
        "llama3.2",       # 3B – fast, good for commands
        "llama3.1:8b",    # 8B – better reasoning
        "qwen2.5-coder",  # excellent at CLI/code tasks
        "mistral",
        "phi3.5",
        "gemma2:2b",      # very small, runs anywhere
    ],
    "groq": [
        "llama-3.3-70b-versatile",   # best free model on Groq
        "llama-3.1-8b-instant",      # fastest
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
}
