#!/usr/bin/env bash
# Before file edits: ask before edits to dependency pins, lockfiles or the Python version.
source "$(dirname "$0")/lib.sh"

ask() {
  decide ask "Edit to dependency pins or lockfile ($1). New or changed dependencies need explicit discussion in the issue or pull request. If this works around a failure, stop. Find the root cause, or report it and let the user decide. Use package manager commands (e.g. \`uv add\`), not manual pin edits."
}

# codex edits through patches, which name their files in "*** Update File: <path>" lines
files=$(printf '%s\n' "$path"; sed -nE 's/^\*\*\* (Add|Update|Delete) File: //p' <<<"$cmd")
while IFS= read -r f; do
  case ${f##*/} in
    uv.lock | requirements*.txt | environment.yml | environment.yaml | cuda.yaml | .python-version) ask "${f##*/}" ;;
    pyproject.toml) [[ -n $cmd ]] && ask "pyproject.toml patch" ;;
  esac
done <<<"$files"

[[ ${path##*/} == pyproject.toml ]] || exit 0

# compare only the dependency tables of the file before and after the edit
changed=$(python3 -I -c '
import json, sys, tomllib
from pathlib import Path

inp = json.load(sys.stdin)
ti = inp.get("tool_input", inp)
path = Path(ti["file_path"])
before = path.read_text() if path.exists() else ""
if "content" in ti:
    after = ti["content"]
elif "old_string" in ti:
    count = -1 if ti.get("replace_all") else 1
    after = before.replace(ti["old_string"], ti["new_string"], count)
else:
    print("unknown")
    sys.exit()

def deps(text):
    d = tomllib.loads(text)
    p = d.get("project", {})
    keys = ("dependencies", "optional-dependencies", "requires-python")
    picked = {k: p.get(k) for k in keys}
    picked["dependency-groups"] = d.get("dependency-groups")
    picked["build-system"] = d.get("build-system", {}).get("requires")
    picked["tool.uv"] = d.get("tool", {}).get("uv")
    return picked

try:
    print("yes" if deps(before) != deps(after) else "no")
except Exception:
    print("no")
' <<<"$in")
[[ $changed == no ]] || ask "pyproject.toml"
exit 0
