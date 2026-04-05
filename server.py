"""
GCloud MCP Server  (free-model edition)
----------------------------------------
Providers supported (auto-detected from env):
  • GitHub Models  – FREE with GITHUB_TOKEN  ← best if you have Copilot
  • Ollama         – FREE local models
  • Groq           – FREE cloud tier
  • Google Gemini  – FREE tier
  • OpenAI         – paid fallback

Tools:
  search_gcloud  – DuckDuckGo doc search + LLM command generation
  execute_gcloud – secure gcloud subprocess execution
  react_loop     – agentic Reason→Act→Observe loop
"""

import asyncio
import json
import logging
import sys

from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from tools.auth import ensure_authenticated
from tools.llm import get_provider, chat_messages, Provider
from tools.search import search_gcloud_docs
from tools.execute import execute_gcloud_command, validate_command_safety

load_dotenv()  # loads .env file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
log = logging.getLogger("mcp-gcloud")

app = Server("gcloud-mcp")

# Provider is resolved once at startup
_provider: Provider | None = None


def _get_provider() -> Provider:
    global _provider
    if _provider is None:
        _provider = get_provider()
    return _provider


# ─────────────────────────────────────────────────────────────────────────────
@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_gcloud",
            description=(
                "Search gcloud / Google Cloud docs and generate a complete, "
                "ready-to-run gcloud command. Call this before execute_gcloud."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What you want to do in plain English"},
                    "project": {"type": "string", "description": "GCP project ID (optional)"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="execute_gcloud",
            description=(
                "Run a gcloud command securely. Safety-validated before execution. "
                "Destructive operations require confirm_destructive=true."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Full gcloud command to run"},
                    "confirm_destructive": {
                        "type": "boolean",
                        "description": "Allow delete/destroy operations",
                        "default": False,
                    },
                    "timeout_seconds": {"type": "integer", "default": 60},
                },
                "required": ["command"],
            },
        ),
        Tool(
            name="react_loop",
            description=(
                "Agentic ReAct loop: search docs → generate command → execute → "
                "observe result → repeat until goal is achieved. Use for multi-step GCP tasks."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "High-level GCP task in plain English"},
                    "project": {"type": "string"},
                    "max_steps": {"type": "integer", "default": 5},
                    "dry_run": {
                        "type": "boolean",
                        "description": "Plan only, do not execute",
                        "default": True,
                    },
                },
                "required": ["goal"],
            },
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
@app.call_tool()
async def call_tool(name: str, arguments: dict) -> CallToolResult:
    try:
        if name == "search_gcloud":
            return await _handle_search(arguments)
        elif name == "execute_gcloud":
            return await _handle_execute(arguments)
        elif name == "react_loop":
            return await _handle_react_loop(arguments)
        else:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Unknown tool: {name}")],
                isError=True,
            )
    except Exception as exc:
        log.exception("Tool %s failed", name)
        return CallToolResult(
            content=[TextContent(type="text", text=f"Error: {exc}")],
            isError=True,
        )


# ── search_gcloud ─────────────────────────────────────────────────────────────
async def _handle_search(args: dict) -> CallToolResult:
    provider = _get_provider()
    result = await search_gcloud_docs(provider, args["query"], args.get("project", ""))
    header = f"🔍 **Provider:** `{provider.name}` / `{provider.model}`\n\n"
    return CallToolResult(content=[TextContent(type="text", text=header + result)])


# ── execute_gcloud ────────────────────────────────────────────────────────────
async def _handle_execute(args: dict) -> CallToolResult:
    command = args["command"].strip()
    confirm_destructive = args.get("confirm_destructive", False)
    timeout = args.get("timeout_seconds", 60)

    auth_ok, auth_msg = await ensure_authenticated()
    if not auth_ok:
        return CallToolResult(
            content=[TextContent(type="text", text=f"❌ Auth failed: {auth_msg}")],
            isError=True,
        )

    safe, safety_msg = validate_command_safety(command, confirm_destructive)
    if not safe:
        return CallToolResult(
            content=[TextContent(type="text", text=f"⛔ Safety check: {safety_msg}")],
            isError=True,
        )

    output, error, exit_code = await execute_gcloud_command(command, timeout)
    status = "✅ Success" if exit_code == 0 else f"❌ Exit {exit_code}"
    text = f"{status}\n\n**Command:** `{command}`\n\n**Output:**\n```\n{output}\n```"
    if error:
        text += f"\n\n**Stderr:**\n```\n{error}\n```"

    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        isError=(exit_code != 0),
    )


# ── react_loop ────────────────────────────────────────────────────────────────
async def _handle_react_loop(args: dict) -> CallToolResult:
    goal = args["goal"]
    project = args.get("project", "")
    max_steps = min(args.get("max_steps", 5), 10)
    dry_run = args.get("dry_run", True)

    provider = _get_provider()
    log.info("react_loop goal=%s provider=%s dry_run=%s", goal, provider.name, dry_run)

    auth_ok, auth_msg = await ensure_authenticated()
    if not auth_ok:
        return CallToolResult(
            content=[TextContent(type="text", text=f"❌ Auth: {auth_msg}")],
            isError=True,
        )

    system_prompt = """\
You are a GCP automation expert running a ReAct (Reason+Act+Observe) loop.

Respond ONLY with valid JSON — no markdown, no explanation outside the JSON:
{
  "thought": "what I know and what I need to do next",
  "action": "search_docs | run_command | done",
  "search_query": "...",    // only when action=search_docs
  "command": "gcloud ...",  // only when action=run_command
  "answer": "..."           // only when action=done
}

Rules:
- Always search_docs first to confirm the right command
- Prefer read operations (list, describe) before writes
- Keep commands minimal — no extra flags unless needed
- Set action=done when the goal is achieved or not achievable
"""

    messages = [
        {
            "role": "user",
            "content": (
                f"Goal: {goal}\n"
                f"Project: {project or '<active>'}\n"
                f"Dry run: {dry_run}\n"
                "Start the ReAct loop."
            ),
        }
    ]

    steps_log: list[dict] = []

    for step in range(1, max_steps + 1):
        # Get next action from LLM
        raw = chat_messages(provider, system_prompt, messages, max_tokens=512)
        clean = raw.strip().replace("```json", "").replace("```", "").strip()

        try:
            plan = json.loads(clean)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            import re
            m = re.search(r"\{.*\}", clean, re.DOTALL)
            if m:
                try:
                    plan = json.loads(m.group())
                except Exception:
                    steps_log.append({"step": step, "error": "Bad JSON", "raw": raw[:200]})
                    break
            else:
                steps_log.append({"step": step, "error": "No JSON found", "raw": raw[:200]})
                break

        thought = plan.get("thought", "")
        action = plan.get("action", "done")
        steps_log.append({"step": step, "thought": thought, "action": action})

        if action == "done":
            steps_log[-1]["answer"] = plan.get("answer", "Goal completed.")
            break

        elif action == "search_docs":
            q = plan.get("search_query", goal)
            steps_log[-1]["search_query"] = q
            search_result = await search_gcloud_docs(provider, q, project)
            # Truncate to avoid context overflow (important for smaller models)
            obs = search_result[:1500]
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Search result:\n{obs}"})
            steps_log[-1]["observation"] = obs[:200] + "..."

        elif action == "run_command":
            cmd = plan.get("command", "").strip()
            steps_log[-1]["command"] = cmd

            if not cmd:
                obs = "No command provided"
            elif dry_run:
                obs = f"[DRY RUN] Would execute: `{cmd}`"
            else:
                safe, smsg = validate_command_safety(cmd, confirm_destructive=False)
                if not safe:
                    obs = f"⛔ Safety blocked: {smsg}"
                else:
                    out, err, rc = await execute_gcloud_command(cmd, timeout=60)
                    obs = (out[:800] if rc == 0 else f"Error (exit {rc}):\n{err[:400]}")

            steps_log[-1]["observation"] = obs
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation:\n{obs}"})

        else:
            steps_log.append({"step": step, "error": f"Unknown action: {action}"})
            break

    # Format output
    lines = [
        f"# 🤖 ReAct Loop\n",
        f"**Goal:** {goal}",
        f"**Provider:** `{provider.name}` / `{provider.model}`",
        f"**Dry run:** {dry_run}\n",
    ]
    for s in steps_log:
        lines.append(f"---\n## Step {s['step']} — {s.get('action','?').upper()}")
        if s.get("thought"):
            lines.append(f"💭 **Thought:** {s['thought']}")
        if s.get("search_query"):
            lines.append(f"🔍 **Search:** `{s['search_query']}`")
        if s.get("command"):
            lines.append(f"⚙️ **Command:** `{s['command']}`")
        if s.get("observation"):
            lines.append(f"👁️ **Observation:**\n```\n{s['observation']}\n```")
        if s.get("answer"):
            lines.append(f"\n✅ **Result:** {s['answer']}")
        if s.get("error"):
            lines.append(f"❌ **Error:** {s['error']}")

    return CallToolResult(content=[TextContent(type="text", text="\n".join(lines))])


# ─────────────────────────────────────────────────────────────────────────────
async def main():
    log.info("Starting GCloud MCP server …")
    try:
        provider = _get_provider()
        log.info("LLM provider: %s / %s", provider.name, provider.model)
    except RuntimeError as e:
        log.error("Provider config error:\n%s", e)
        sys.exit(1)

    auth_ok, msg = await ensure_authenticated()
    log.info("GCP auth: %s – %s", "OK" if auth_ok else "WARN", msg)

    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
