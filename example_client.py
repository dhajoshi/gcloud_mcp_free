#!/usr/bin/env python3
"""
example_client.py  –  Test the MCP server tools directly from the terminal.

Usage:
  python example_client.py provider          # show which LLM is active
  python example_client.py search "list all Cloud Run services in us-central1"
  python example_client.py execute "gcloud run services list --region=us-central1"
  python example_client.py react "Find the largest GCS bucket"
  python example_client.py models            # show available free models
"""

import asyncio
import sys

from dotenv import load_dotenv
load_dotenv()

from tools.llm import get_provider, FREE_MODELS
from tools.auth import get_auth_status
from tools.search import search_gcloud_docs
from tools.execute import execute_gcloud_command, validate_command_safety
from server import _handle_react_loop


async def cmd_provider():
    try:
        p = get_provider()
        print(f"✅ Provider : {p.name}")
        print(f"   Model    : {p.model}")
    except RuntimeError as e:
        print(f"❌ No provider configured:\n{e}")


async def cmd_models():
    print("\n📋 Available free models by provider:\n")
    for provider, models in FREE_MODELS.items():
        print(f"  [{provider}]")
        for m in models:
            print(f"    • {m}")
        print()


async def cmd_search(query: str):
    p = get_provider()
    print(f"\n🔍 Searching with {p.name}/{p.model}…\n{'─'*60}")
    result = await search_gcloud_docs(p, query)
    print(result)


async def cmd_execute(command: str):
    print(f"\n⚙️  Executing: {command}\n{'─'*60}")
    from tools.auth import ensure_authenticated
    auth_ok, auth_msg = await ensure_authenticated()
    if not auth_ok:
        print(f"❌ Auth: {auth_msg}"); return

    safe, msg = validate_command_safety(command, confirm_destructive=False)
    if not safe:
        print(f"⛔ Safety: {msg}"); return

    out, err, rc = await execute_gcloud_command(command, timeout=60)
    print(f"Exit: {rc}")
    if out: print("STDOUT:\n", out)
    if err: print("STDERR:\n", err)


async def cmd_react(goal: str):
    p = get_provider()
    print(f"\n🤖 ReAct loop with {p.name}/{p.model}\n{'─'*60}")
    result = await _handle_react_loop({"goal": goal, "dry_run": True, "max_steps": 5})
    for block in result.content:
        print(block.text)


async def cmd_status():
    import json
    status = await get_auth_status()
    print(json.dumps(status, indent=2))
    try:
        p = get_provider()
        print(f"\nLLM provider: {p.name} / {p.model}")
    except RuntimeError as e:
        print(f"\n❌ LLM: {e}")


async def main():
    if len(sys.argv) < 2:
        print(__doc__); return

    sub = sys.argv[1]
    arg = " ".join(sys.argv[2:])

    match sub:
        case "provider": await cmd_provider()
        case "models":   await cmd_models()
        case "search":   await cmd_search(arg)
        case "execute":  await cmd_execute(arg)
        case "react":    await cmd_react(arg)
        case "status":   await cmd_status()
        case _:
            print(f"Unknown: {sub}")
            print(__doc__)

if __name__ == "__main__":
    asyncio.run(main())
