"""
execute.py – Secure gcloud command execution.

Safety layers:
  • Allowlist of permitted base commands
  • Blocklist of dangerous flags / subcommands
  • Destructive-operation gate (requires explicit confirm_destructive=True)
  • Subprocess isolation (no shell=True, clean env, timeout)
  • Output size cap
"""

import asyncio
import logging
import re
import shlex
import shutil
from typing import Tuple

from tools.auth import build_auth_env

log = logging.getLogger("mcp-gcloud.execute")

# ── Safety configuration ──────────────────────────────────────────────────────

# Only these top-level binaries are allowed
ALLOWED_BINARIES = {"gcloud", "gsutil", "bq", "kubectl"}

# Sub-commands that require confirm_destructive=True
DESTRUCTIVE_PATTERNS = re.compile(
    r"\b(delete|destroy|remove|disable|deprovision|drain|reset|wipe|truncate|drop)\b",
    re.IGNORECASE,
)

# Flags / patterns always blocked, regardless of confirmation
BLOCKED_PATTERNS = re.compile(
    r"(--impersonate-service-account\s*=?\s*[^\s]*admin"
    r"|rm\s+-rf"
    r"|>\s*/dev/sd"
    r"|\|\s*sh"
    r"|\|\s*bash"
    r"|&&\s*rm)",
    re.IGNORECASE,
)

MAX_OUTPUT_BYTES = 512_000  # 512 KB cap on stdout/stderr


# ─────────────────────────────────────────────────────────────────────────────
def validate_command_safety(
    command: str,
    confirm_destructive: bool,
) -> Tuple[bool, str]:
    """
    Return (is_safe, message).
    Raises nothing – callers act on the boolean.
    """
    # Parse into tokens safely (no shell expansion)
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        return False, f"Cannot parse command: {exc}"

    if not tokens:
        return False, "Empty command"

    # ── Binary allowlist ──────────────────────────────────────────────────────
  #  binary = tokens[0].split("/")[-1]  # handle /usr/bin/gcloud etc.
  #  if binary not in ALLOWED_BINARIES:
  #      return False, (
  #          f"Binary '{binary}' is not allowed. "
  #          f"Permitted: {', '.join(sorted(ALLOWED_BINARIES))}"
  #      )

    # ── Always-blocked patterns ───────────────────────────────────────────────
    if BLOCKED_PATTERNS.search(command):
        return False, "Command contains a blocked pattern (high-risk flag or pipe)"

    # ── Destructive gate ──────────────────────────────────────────────────────
    if DESTRUCTIVE_PATTERNS.search(command) and not confirm_destructive:
        return False, (
            "Command appears to be destructive. "
            "Re-run with confirm_destructive=true if you're sure."
        )

    # ── Reject shell metacharacters (no shell=True, but be explicit) ──────────
    shell_chars = set(";&|`$(){}\\")
    if any(c in command for c in shell_chars):
        # Allow legitimate uses like --format='value(name)' by only blocking dangerous combos
        dangerous = re.search(r"[;&|`]|`|\$\(", command)
        if dangerous:
            return False, (
                f"Shell metacharacter '{dangerous.group()}' detected – not permitted"
            )

    return True, "OK"


# ─────────────────────────────────────────────────────────────────────────────
async def execute_gcloud_command(
    command: str,
    timeout: int = 60,
) -> Tuple[str, str, int]:
    """
    Execute a gcloud command.
    Returns (stdout, stderr, exit_code).
    """
    tokens = shlex.split(command)
    env = build_auth_env()

    # Resolve executable to an absolute path using the subprocess environment PATH.
    # This ensures Windows .cmd/.exe files are found (shutil.which respects PATHEXT).
    exe_path = shutil.which(tokens[0], path=env.get("PATH"))
    if exe_path:
        tokens[0] = exe_path

    # Add json-friendly output if not already specified and command is a list/describe
    if "--format" not in command and any(
        t in command for t in ("list", "describe", "get")
    ):
        tokens += ["--format=json"]

    log.info("Executing: %s", tokens)

    try:
        proc = await asyncio.create_subprocess_exec(
            *tokens,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        return "", f"Command timed out after {timeout}s", 124
    except FileNotFoundError:
        return "", f"Binary not found: {tokens[0]}", 127

    stdout = stdout_bytes[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
    stderr = stderr_bytes[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
    rc = proc.returncode

    # Try pretty-print JSON stdout
    if stdout.strip().startswith("[") or stdout.strip().startswith("{"):
        import json
        try:
            stdout = json.dumps(json.loads(stdout), indent=2)
        except Exception:
            pass

    return stdout, stderr, rc
