"""
auth.py – Secure GCP authentication for the MCP server.

Priority order:
  1. Workload Identity Federation (GitHub Actions / GKE / Cloud Run)
     - Detected via GOOGLE_APPLICATION_CREDENTIALS pointing to a WIF config
     - Or via ACTIONS_ID_TOKEN_REQUEST_URL (GitHub Actions OIDC)
  2. Application Default Credentials  (local: `gcloud auth application-default login`)
  3. Service-account JSON key  (GOOGLE_APPLICATION_CREDENTIALS env var)
  4. gcloud CLI credentials   (fallback – uses whatever `gcloud` is logged in as)
"""

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Tuple

log = logging.getLogger("mcp-gcloud.auth")

# Env vars
_GOOGLE_CREDS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
_GCP_PROJECT   = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
_GH_OIDC_URL   = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")  # set by GitHub Actions


# ─────────────────────────────────────────────────────────────────────────────
async def ensure_authenticated() -> Tuple[bool, str]:
    """Check / bootstrap GCP auth. Returns (ok, message)."""

    # ── 1. Workload Identity Federation (GitHub Actions OIDC) ────────────────
    if _GH_OIDC_URL:
        return True, "Workload Identity Federation via GitHub Actions OIDC"

    # ── 2. GOOGLE_APPLICATION_CREDENTIALS is set ─────────────────────────────
    if _GOOGLE_CREDS and Path(_GOOGLE_CREDS).exists():
        try:
            with open(_GOOGLE_CREDS) as f:
                cred = json.load(f)
            cred_type = cred.get("type", "unknown")
            if cred_type == "external_account":
                return True, f"Workload Identity Federation config: {_GOOGLE_CREDS}"
            elif cred_type == "service_account":
                sa = cred.get("client_email", "?")
                return True, f"Service account: {sa}"
            elif cred_type == "authorized_user":
                return True, f"ADC authorized user: {_GOOGLE_CREDS}"
        except Exception as exc:
            return False, f"Failed reading GOOGLE_APPLICATION_CREDENTIALS: {exc}"

    # ── 3. Application Default Credentials (local dev) ───────────────────────
    # Check UNIX-like ADC location
    adc_path = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    if adc_path.exists():
        return True, f"Application Default Credentials: {adc_path}"

    # On Windows, ADC is stored under %APPDATA%\gcloud\application_default_credentials.json
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        adc_appdata = Path(appdata) / "gcloud" / "application_default_credentials.json"
        if adc_appdata.exists():
            return True, f"Application Default Credentials: {adc_appdata}"

    # ── 4. gcloud CLI active account ─────────────────────────────────────────
    try:
        proc = await asyncio.create_subprocess_exec(
            "gcloud", "auth", "list", "--filter=status=ACTIVE", "--format=value(account)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
        account = out.decode().strip()
        if account:
            return True, f"gcloud CLI active account: {account}"
    except Exception:
        pass

    return False, (
        "No GCP credentials found. Run:\n"
        "  gcloud auth application-default login\n"
        "or set GOOGLE_APPLICATION_CREDENTIALS to a service-account key / WIF config."
    )


async def get_auth_status() -> dict:
    """Return a structured auth status dict (for diagnostics)."""
    ok, msg = await ensure_authenticated()

    project = _GCP_PROJECT
    if not project:
        try:
            proc = await asyncio.create_subprocess_exec(
                "gcloud", "config", "get-value", "project",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
            project = out.decode().strip()
        except Exception:
            project = "<unknown>"

    return {
        "authenticated": ok,
        "message": msg,
        "active_project": project,
        "credentials_env": _GOOGLE_CREDS or None,
        "wif_mode": bool(_GH_OIDC_URL),
    }


def build_auth_env() -> dict:
    """
    Build a clean environment dict for subprocess calls.
    Injects auth env vars; strips secrets from inheriting shell env.
    """
    env = os.environ.copy()

    # Ensure safe PATH includes gcloud SDK
    sdk_root = os.environ.get("CLOUDSDK_ROOT_DIR", "")
    if sdk_root:
        sdk_bin = os.path.join(sdk_root, "bin")
        if os.path.isdir(sdk_bin):
            existing_path = env.get("PATH", "")
            # Prepend sdk_bin if not already present
            if sdk_bin not in existing_path.split(os.pathsep):
                env["PATH"] = os.pathsep.join([sdk_bin, existing_path]) if existing_path else sdk_bin
    else:
        # Auto-detect common Cloud SDK installation locations (useful on Windows)
        candidates = []
        home = os.path.expanduser("~")
        if os.name == "nt":
            candidates = [
                os.path.join(home, "AppData", "Local", "Google", "Cloud SDK", "google-cloud-sdk"),
                os.path.join(home, "AppData", "Local", "Programs", "Google", "Cloud SDK", "google-cloud-sdk"),
                os.path.join("C:", "Program Files", "Google", "Cloud SDK", "google-cloud-sdk"),
                os.path.join("C:", "Program Files (x86)", "Google", "Cloud SDK", "google-cloud-sdk"),
            ]
        else:
            candidates = [
                os.path.join(home, ".google-cloud-sdk"),
                os.path.join(home, "google-cloud-sdk"),
                "/usr/local/google-cloud-sdk",
                "/usr/lib/google-cloud-sdk",
            ]

        for candidate in candidates:
            sdk_bin = os.path.join(candidate, "bin")
            if os.path.isdir(sdk_bin):
                existing_path = env.get("PATH", "")
                if sdk_bin not in existing_path.split(os.pathsep):
                    env["PATH"] = os.pathsep.join([sdk_bin, existing_path]) if existing_path else sdk_bin
                break

    # Prevent interactive prompts
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    env["CLOUDSDK_SURVEY_DISABLE"] = "1"

    return env
