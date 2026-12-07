#!/usr/bin/env bash
# Shared input parsing and output for the guard hooks. Each guard sources this file and gets the agent
# name (claude, codex, cursor, gemini) as its first argument. Payload fields differ per agent, so every
# field falls back through the known names.
agent=${1:-claude}
in=$(cat)
cmd=$(jq -r '.tool_input.command // .command // ""' <<<"$in")
path=$(jq -r '.tool_input.file_path // .tool_input.absolute_path // .tool_input.path // .file_path // ""' <<<"$in")
cwd=$(jq -r '.cwd // .workspace_roots[0] // ""' <<<"$in")
cwd=${cwd:-$PWD}

# decide allow|ask|deny reason
# claude and cursor support ask. codex and gemini do not, so ask blocks there, which is the safe side.
decide() {
  case $agent in
    claude)
      jq -n --arg d "$1" --arg r "$2" \
        '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: $d, permissionDecisionReason: $r}}'
      ;;
    cursor) jq -n --arg d "$1" --arg r "$2" '{permission: $d, user_message: $r, agent_message: $r}' ;;
    *)
      echo "$2" >&2
      exit 2
      ;;
  esac
  exit 0
}
