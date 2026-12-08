"""Guard hooks that stop AI coding agents before risky tool calls.

Usage: python guard.py CHECK AGENT < payload.json

CHECK is git, destructive, secret or dep. AGENT is claude, codex, cursor or gemini.
Agents send different payloads, so every field falls back through the known names.
Gap: commands hidden in scripts or aliases are not caught.
"""

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# git, then global options such as -C dir or -c key=val, then the subcommand
GIT = r"\bgit(\s+-[Cc]\s+\S+|\s+--?\S+)*\s+"


def git(directory, *args):
    result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)
    return result.stdout.strip()


def check_git(command, cwd):
    if re.search(GIT + r"push\b", command):
        reason = "Pushes are the user's job. Do not retry or work around this. Give the user the exact push command."
        return "deny", reason

    pr = r"\bgh\s+(pr\s+(create|ready|merge)|repo\s+sync)\b|markPullRequestReadyForReview|mergePullRequest"
    if re.search(pr, command):
        reason = "The user opens pull requests, marks them ready for review and merges them. Do not work around this."
        return "deny", reason

    if not re.search(GIT + r"commit\b", command):
        return None

    directory = cwd
    for pattern in (r"^\s*cd\s+([^\s;&|]+)", r"git\s+-C\s+([^\s;&|]+)"):
        match = re.search(pattern, command)
        if match:
            directory = cwd / Path(match[1].strip("\"'")).expanduser()

    branch = git(directory, "branch", "--show-current")
    if branch in ("dev", "main"):
        return "deny", f"Never commit on {branch}. Work on a feature branch and open a pull request into dev."

    # a linked worktree has its own git dir, distinct from the common one
    dirs = git(directory, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir").splitlines()
    if len(dirs) == 2 and dirs[0] != dirs[1]:
        return None

    return "ask", (
        "Direct commit outside a worktree. Allowed for edits of at most 50 lines in at most 3 files. "
        "Larger edits belong in a worktree."
    )


def check_destructive(command, cwd):
    reason = "Destructive command ({}). It can destroy uncommitted or untracked work."
    end = r"(\s|$|[;&|)])"
    patterns = [
        GIT + r"reset\b[^;&|]*--hard",
        GIT + r"clean\b[^;&|]*\s-[a-zA-Z]*f",
        GIT + r"checkout\s+(--\s+)?\." + end,
        GIT + r"restore\b[^;&|]*\s\." + end,
        GIT + r"branch\b[^;&|]*\s-[a-zA-Z]*D",
        GIT + r"stash\s+(drop|clear)\b",
        GIT + r"worktree\s+remove\b[^;&|]*\s(--force|-f)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, command)
        if match:
            return "ask", reason.format(match[0].strip())

    # rm -r: every target must resolve inside the cwd (not the cwd itself) or the temp dir
    roots = [cwd, Path(tempfile.gettempdir()).resolve()]
    base = cwd
    for segment in re.split(r"&&|\|\||[;&|]", command):
        tokens = re.sub("[\"']", "", segment).split()
        if tokens[:1] == ["sudo"]:
            tokens = tokens[1:]

        if len(tokens) > 1 and tokens[0] == "cd":
            base = (base / Path(tokens[1]).expanduser()).resolve()
            continue

        if tokens[:1] != ["rm"]:
            continue

        flags = [t for t in tokens[1:] if t.startswith("-")]
        recursive = "--recursive" in flags or any(not f.startswith("--") and "r" in f.lower() for f in flags)
        if not recursive:
            continue

        for target in tokens[1:]:
            if target.startswith("-"):
                continue
            if "$" in target:
                return "ask", reason.format(f"rm -r {target}")

            resolved = (base / Path(target).expanduser()).resolve()
            if not any(resolved != root and resolved.is_relative_to(root) for root in roots):
                return "ask", reason.format(f"rm -r {resolved}")

    return None


def check_secret(command, path, glob):
    reason = (
        "Blocked: secret-like file ({}). Block is intended. Do not work around it. "
        "To check auth, run the command that needs it."
    )
    names = [".env", ".env.*", "*.pem", "*.key", "*.p12", "id_rsa*", "id_ed25519*", ".netrc", ".git-credentials"]
    names += ["credentials*.json"]
    paths = [".ssh/*", "*/.ssh/*", "*/.aws/credentials", "*/.config/gh/hosts.yml"]

    for candidate in [path, glob, *re.split(r"[\s;|&<>()=\"'`]+", command)]:
        candidate = candidate.replace("\\", "/")
        name = candidate.rsplit("/", 1)[-1]
        if name.endswith((".example", ".sample")):
            continue
        if any(fnmatch.fnmatchcase(name, p) for p in names) or any(fnmatch.fnmatchcase(candidate, p) for p in paths):
            return "deny", reason.format(f"name: {candidate}")

    # content layer only for single-file reads, not for commands or searches
    file = Path(path)
    if command or glob or not path or not file.is_file() or not shutil.which("gitleaks"):
        return None
    if file.stat().st_size > 5_000_000 or b"\0" in file.read_bytes()[:8192]:
        return None

    fd, report = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        args = ["gitleaks", "dir", "--no-banner", "--redact", "--exit-code", "1", "--log-level", "error"]
        args += ["--report-format", "json", "--report-path", report, path]
        if subprocess.run(args, capture_output=True).returncode == 0:
            return None
        findings = json.loads(Path(report).read_text(encoding="utf-8") or "[]")
    finally:
        os.remove(report)

    rules = ", ".join(sorted({finding["RuleID"] for finding in findings})) or "unknown rule"
    return "deny", reason.format(f"gitleaks: {rules}")


def check_dep(command, path, tool_input):
    reason = (
        "Edit to dependency pins or lockfile ({}). New or changed dependencies need explicit discussion "
        "in the issue or pull request. If this works around a failure, stop. Find the root cause, or report it "
        "and let the user decide. Use package manager commands (e.g. `uv add`), not manual pin edits."
    )
    locks = ["uv.lock", "requirements*.txt", "environment.yml", "environment.yaml", "cuda.yaml", ".python-version"]

    # codex edits through patches, which name their files in "*** Update File: <path>" lines
    files = [path, *re.findall(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", command, re.MULTILINE)]
    for file in files:
        name = file.replace("\\", "/").rsplit("/", 1)[-1]
        if any(fnmatch.fnmatchcase(name, lock) for lock in locks):
            return "ask", reason.format(name)
        if name == "pyproject.toml" and command:
            return "ask", reason.format("pyproject.toml patch")

    file = Path(path)
    if file.name != "pyproject.toml":
        return None

    before = file.read_text(encoding="utf-8") if file.exists() else ""
    if "content" in tool_input:
        after = tool_input["content"]
    elif "old_string" in tool_input:
        count = -1 if tool_input.get("replace_all") else 1
        after = before.replace(tool_input["old_string"], tool_input["new_string"], count)
    else:
        return "ask", reason.format("pyproject.toml")

    try:
        import tomllib
    except ImportError:
        # python < 3.11 cannot compare the dependency tables
        return "ask", reason.format("pyproject.toml")

    # compare only the dependency tables of the file before and after the edit
    tables = []
    for text in (before, after):
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return None
        project = data.get("project", {})
        keys = ("dependencies", "optional-dependencies", "requires-python")
        picked = [project.get(key) for key in keys]
        picked += [data.get("dependency-groups"), data.get("build-system", {}).get("requires")]
        picked += [data.get("tool", {}).get("uv")]
        tables.append(picked)

    if tables[0] != tables[1]:
        return "ask", reason.format("pyproject.toml")
    return None


def main():
    check, agent = sys.argv[1:3]
    payload = json.loads(sys.stdin.buffer.read())
    tool_input = payload.get("tool_input", payload)
    command = tool_input.get("command") or ""
    path = tool_input.get("file_path") or tool_input.get("absolute_path") or tool_input.get("path") or ""
    glob = tool_input.get("glob") or ""
    cwd = Path(payload.get("cwd") or (payload.get("workspace_roots") or [os.getcwd()])[0]).resolve()

    checks = {
        "git": lambda: check_git(command, cwd),
        "destructive": lambda: check_destructive(command, cwd),
        "secret": lambda: check_secret(command, path, glob),
        "dep": lambda: check_dep(command, path, tool_input),
    }
    result = checks[check]()
    if result is None:
        return

    # claude and cursor support ask. codex and gemini do not, so ask blocks there, which is the safe side.
    decision, reason = result
    if agent == "claude":
        output = {"hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason}
        print(json.dumps({"hookSpecificOutput": output}))
    elif agent == "cursor":
        print(json.dumps({"permission": decision, "user_message": reason, "agent_message": reason}))
    else:
        print(reason, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
