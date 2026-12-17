"""Google setup with the official ``gcloud`` CLI (plan §3.1, decision D9).

Every step is a plain gcloud command that the dashboard shows before running
it. Nothing here handles a password: ``gcloud auth login`` and
``application-default login`` open Google's own sign-in page in the browser.

What ends up on disk is the gcloud "application default credentials" file
(``%APPDATA%\\gcloud\\application_default_credentials.json``); the Colab
backend reads it and only ever mints tokens limited to Colab + your email.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..logging_setup import redact

ADC_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/colaboratory",
)
COLAB_API = "colaboratory.googleapis.com"
DRIVE_API = "drive.googleapis.com"
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"  # files this app created, nothing else
WINGET_ID = "Google.CloudSDK"


def gcloud_config_dir() -> Path:
    if override := os.environ.get("CLOUDSDK_CONFIG"):
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "gcloud"
    return Path.home() / ".config" / "gcloud"


def adc_path() -> Path:
    return gcloud_config_dir() / "application_default_credentials.json"


def find_gcloud() -> str | None:
    found = shutil.which("gcloud")
    if found:
        return found
    if sys.platform == "win32":  # winget installs here; PATH only updates for new terminals
        for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
            if base:
                candidate = Path(base) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd"
                if candidate.exists():
                    return str(candidate)
    return None


# Google's rules for project IDs, plus the legacy "example.com:my-project" form.
PROJECT_ID = re.compile(r"(?:[a-z0-9.-]+:)?[a-z][a-z0-9-]{4,28}[a-z0-9]")

@dataclass(frozen=True)
class AdcStatus:
    present: bool
    kind: str | None = None  # "authorized_user" from application-default login
    quota_project: str | None = None
    has_refresh_token: bool = False

    @property
    def usable(self) -> bool:
        return self.present and self.kind == "authorized_user" and self.has_refresh_token


def read_adc(path: Path | None = None) -> AdcStatus:
    path = path or adc_path()
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return AdcStatus(False)
    return AdcStatus(True, data.get("type"), data.get("quota_project_id"), bool(data.get("refresh_token")))


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    why: str
    args: tuple[str, ...]  # without the leading "gcloud"; empty for winget
    opens_browser: bool = False
    program: str = "gcloud"

    def command_line(self) -> str:
        # Quote spaces, and commas too: PowerShell splits an unquoted a,b into separate arguments.
        return " ".join([self.program, *(f'"{a}"' if " " in a or "," in a else a for a in self.args)])


@dataclass
class StepResult:
    ok: bool
    output: str


Runner = Callable[[list[str], float], AsyncIterator[str]]


def no_window() -> dict[str, Any]:
    """On Windows, start a command without a console window.

    The app runs under pythonw, which has no console, so Windows gives each console program it starts
    (gcloud.cmd runs in cmd.exe) a new window of its own. Output is read through pipes, so the window
    shows nothing useful. CREATE_NO_WINDOW gives the program a hidden console instead, which the
    programs it starts in turn (gcloud's own python.exe) share.
    """
    if sys.platform != "win32":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


async def run_process(argv: list[str], timeout_s: float) -> AsyncIterator[str]:
    """Run ``argv``, yielding output lines as they appear; the last line is ``"[exit N]"``."""
    proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT,
                                                stdin=asyncio.subprocess.DEVNULL, **no_window())
    assert proc.stdout is not None
    try:
        async with asyncio.timeout(timeout_s):
            async for raw in proc.stdout:
                yield raw.decode("utf-8", "replace").rstrip()
            code = await proc.wait()
    except TimeoutError:
        await stop_process(proc)
        yield "[timed out]"
        code = -1
    finally:
        if proc.returncode is None:  # the page stopped reading: don't leave the command running
            await stop_process(proc)
    yield f"[exit {code}]"


async def stop_process(proc: asyncio.subprocess.Process) -> None:
    """End ``proc`` and, on Windows, what it started.

    ``kill`` ends only cmd.exe there, and gcloud's python.exe under it would run on, with no window
    left to close it from.
    """
    if sys.platform == "win32":
        with suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/T", "/F", "/PID", str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, **no_window())
            await killer.wait()
    with suppress(ProcessLookupError):
        proc.kill()
    with suppress(ProcessLookupError):
        await proc.wait()


def new_project_id() -> str:
    return f"gc-labs-{secrets.token_hex(3)}"


class GcloudWizard:
    def __init__(self, runner: Runner = run_process, gcloud: str | None = None):
        self.runner = runner
        self._gcloud = gcloud

    @property
    def gcloud(self) -> str | None:
        if self._gcloud is None:
            self._gcloud = find_gcloud()
        return self._gcloud

    def steps(self, project: str, *, create_project: bool = True, drive: bool = False) -> list[Step]:
        """The setup commands in order. ``drive`` adds what the model cache on Google Drive needs."""
        if not PROJECT_ID.fullmatch(project):
            # The ID ends up on gcloud.cmd's command line, and cmd.exe reads & | < > ^ itself.
            raise ValueError("A project ID is 6-30 lowercase letters, digits and hyphens, starting with a letter "
                             "and not ending with a hyphen.")
        steps = []
        if not self.gcloud:
            steps.append(Step("install", "Install the Google Cloud CLI",
                              "Google's official command-line tool, from the Windows package manager.",
                              ("install", "-e", "--id", WINGET_ID, "--accept-source-agreements",
                               "--accept-package-agreements"), program="winget"))
        steps.append(Step("login", "Sign in to gcloud",
                          "Opens Google's sign-in page in your browser. Use the account with your Google AI Pro "
                          "plan.", ("auth", "login"), opens_browser=True))
        if create_project:
            steps.append(Step("project", "Create a project for the app",
                              "The Colab API is called through a Google Cloud project. It's free and holds "
                              "nothing else.",
                              ("projects", "create", project, "--name=GC-Labs", "--set-as-default",
                               "--quiet")))
        steps.append(Step("enable", "Turn on the Colab API", "Lets the project start and stop Colab runtimes.",
                          ("services", "enable", COLAB_API, f"--project={project}", "--quiet")))
        if drive:
            steps.append(Step("drive_api", "Turn on the Drive API", "For the model cache: lets the GPU machine keep "
                              "downloaded models in a folder on your Google Drive.",
                              ("services", "enable", DRIVE_API, f"--project={project}", "--quiet")))
        scopes = (*ADC_SCOPES, DRIVE_FILE_SCOPE) if drive else ADC_SCOPES
        steps += [
            Step("adc", "Allow this app to use Colab and Drive" if drive else "Allow this app to use Colab",
                 "Opens the browser again to approve access. The app only ever uses this to manage Colab "
                 "runtimes and read your email address"
                 + (", and to read and write the files it creates on your Drive (the model cache folder), "
                    "not your other files." if drive else "."),
                 ("auth", "application-default", "login", f"--scopes={','.join(scopes)}"), opens_browser=True),
            Step("quota", "Bill API calls to the project", "Required by Google for API calls; there's no charge.",
                 ("auth", "application-default", "set-quota-project", project, "--quiet")),
        ]
        return steps

    def signout_step(self) -> Step:
        return Step("revoke", "Sign out and revoke access",
                    "Deletes the app's Google credential from this PC and revokes it at Google.",
                    ("auth", "application-default", "revoke", "--quiet"))

    async def run(self, step: Step, timeout_s: float = 900) -> AsyncIterator[str]:
        """Yield the step's output (redacted). The last line is ``[ok]`` or ``[failed: ...]``."""
        if step.program == "gcloud":
            if not self.gcloud:
                yield "[failed: gcloud not found. Install it first, then reopen this page.]"
                return
            argv = [self.gcloud, *step.args]
        else:
            exe = shutil.which(step.program)
            if not exe:
                yield f"[failed: {step.program} not found]"
                return
            argv = [exe, *step.args]
        code = None
        async for line in self.runner(argv, timeout_s):
            if line.startswith("[exit "):
                code = int(line[6:-1])
                continue
            yield redact(line)
        if code == 0:
            yield "[ok]"
        else:
            yield f"[failed: exit code {code}]"
        if step.key == "install":
            self._gcloud = None  # look again

    async def current_account(self) -> str | None:
        if not self.gcloud:
            return None
        lines = [line async for line in self.runner([self.gcloud, "config", "get-value", "account"], 30)]
        value = next((x.strip() for x in lines if x.strip() and not x.startswith("[")), "")
        return value if "@" in value else None

    async def current_project(self) -> str | None:
        if not self.gcloud:
            return None
        lines = [line async for line in self.runner([self.gcloud, "config", "get-value", "project"], 30)]
        value = next((x.strip() for x in lines
                      if x.strip() and x.strip()[0] not in "[(" and " " not in x.strip()), "")
        return value or None
