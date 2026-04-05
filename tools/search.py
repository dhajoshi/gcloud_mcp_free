"""
search.py – gcloud doc search using free tools only.

Search strategy:
  1. DuckDuckGo (duckduckgo_search library) – free, no API key, scrapes DDG
     → searches cloud.google.com/sdk/gcloud/reference
  2. Feed top snippets to the local/free LLM to synthesise the best command
  3. Fallback: LLM generates from training knowledge alone (no search)
"""

import logging
from typing import Optional

from tools.llm import Provider, chat

log = logging.getLogger("mcp-gcloud.search")

_SYSTEM_PROMPT = """\
You are a Google Cloud CLI expert.

Given a task in plain English (and optionally some reference snippets from the gcloud docs):
1. Generate the BEST, most complete gcloud command for the task.
2. Explain each flag briefly (one line each).
3. List any prerequisites: APIs to enable, IAM roles needed.
4. If the operation is destructive, add a clear ⚠️ WARNING.

Always output in this exact format:

## Command
```
<complete gcloud command here>
```

## Explanation
<flag-by-flag explanation>

## Prerequisites
<APIs, IAM roles, one-time setup>

## Notes
<warnings, alternatives, or tips>
"""


def _ddg_search(query: str, max_results: int = 5) -> list[str]:
    """
    Search DuckDuckGo for gcloud documentation snippets.
    Returns a list of text snippets. Falls back gracefully if unavailable.
    """
    try:
        from duckduckgo_search import DDGS

        site_query = f"site:cloud.google.com/sdk/gcloud/reference {query}"
        snippets = []

        with DDGS() as ddgs:
            for r in ddgs.text(site_query, max_results=max_results):
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                if body:
                    snippets.append(f"[{title}]\n{body}\nSource: {href}")

        # Also search general Cloud docs
        general_query = f"site:cloud.google.com {query} gcloud command"
        with DDGS() as ddgs:
            for r in ddgs.text(general_query, max_results=3):
                body = r.get("body", "")
                if body:
                    snippets.append(body)

        log.info("DDG search returned %d snippets", len(snippets))
        return snippets

    except ImportError:
        log.warning("duckduckgo_search not installed – skipping web search")
        return []
    except Exception as exc:
        log.warning("DDG search failed: %s – using LLM knowledge only", exc)
        return []


async def search_gcloud_docs(
    provider: Provider,
    query: str,
    project: Optional[str] = None,
) -> str:
    """
    Search gcloud docs and generate a command.
    Uses DuckDuckGo for free doc snippets, then LLM for command synthesis.
    """
    log.info("search_gcloud: %s (provider=%s)", query, provider.name)

    # Step 1: Gather free doc snippets
    snippets = _ddg_search(query)

    # Step 2: Build prompt
    user_parts = [f"Task: {query}"]
    if project:
        user_parts.append(f"GCP Project: {project}")

    if snippets:
        user_parts.append("\n--- Reference snippets from gcloud docs ---")
        # Keep it under context limits: max 3000 chars of snippets
        combined = "\n\n".join(snippets)[:3000]
        user_parts.append(combined)
        user_parts.append("--- End of snippets ---")
    else:
        user_parts.append("\n(No web snippets available – generating from training knowledge)")

    user_message = "\n".join(user_parts)

    # Step 3: Generate command with LLM
    result = chat(provider, _SYSTEM_PROMPT, user_message, max_tokens=1500)
    log.info("search complete – %d chars", len(result))
    return result
