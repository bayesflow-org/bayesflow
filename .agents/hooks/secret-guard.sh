#!/usr/bin/env bash
# Before shell commands and file reads: block access to secret-like files.
# Name layer for commands and paths (best effort for commands), gitleaks content layer for file reads.
# Gaps: searches over a directory that holds a secret file, and commands that hide the path.
source "$(dirname "$0")/lib.sh"

deny() {
  decide deny "Blocked: secret-like file ($1). Block is intended. Do not work around it. To check auth, run the command that needs it."
}

secret_name() {
  local p=$1 b=${1##*/}
  case $b in
    *.example | *.sample) return 1 ;;
    .env | .env.* | *.pem | *.key | *.p12 | id_rsa* | id_ed25519* | .netrc | .git-credentials | credentials*.json) return 0 ;;
  esac
  case $p in
    .ssh/* | */.ssh/* | */.aws/credentials | */.config/gh/hosts.yml) return 0 ;;
  esac
  return 1
}

glob=$(jq -r '.tool_input.glob // ""' <<<"$in")
paths=$(printf '%s\n%s\n' "$path" "$glob"; tr -s " \t;|&<>()=\"'\`" '\n' <<<"$cmd")
while IFS= read -r p; do
  [[ -n $p ]] && secret_name "$p" && deny "name: $p"
done <<<"$paths"

# content layer only for single-file reads, not for commands or searches
[[ -z $cmd && -z $glob && -f $path ]] || exit 0
command -v gitleaks >/dev/null || exit 0
[[ $(stat -c %s "$path") -le 5000000 ]] || exit 0
# skip binaries: grep -I treats them as non-matching
grep -Iq . "$path" || exit 0

report=$(mktemp)
if ! gitleaks dir --no-banner --redact --exit-code 1 --log-level error \
  --report-format json --report-path "$report" "$path" >/dev/null 2>&1; then
  rule=$(jq -r '[.[].RuleID] | unique | join(", ")' "$report" 2>/dev/null)
  rm -f "$report"
  deny "gitleaks: ${rule:-unknown rule}"
fi
rm -f "$report"
