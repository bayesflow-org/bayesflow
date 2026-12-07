#!/usr/bin/env bash
# Before shell commands: block pushes and pull request state changes, block commits on dev and main,
# and ask before commits outside a linked worktree.
# Gap: commands hidden in scripts or aliases are not caught.
source "$(dirname "$0")/lib.sh"

# git, then global options such as -C dir or -c key=val, then the subcommand
git_re='\bgit(\s+-[Cc]\s+\S+|\s+--?\S+)*\s+'

if grep -Eq "${git_re}push\b" <<<"$cmd"; then
  decide deny "Pushes are the user's job. Do not retry or work around this. Give the user the exact push command instead."
fi

if grep -Eq '\bgh\s+(pr\s+(create|ready|merge)|repo\s+sync)\b|markPullRequestReadyForReview|mergePullRequest' <<<"$cmd"; then
  decide deny "The user opens pull requests, marks them ready for review and merges them. Do not work around this."
fi

grep -Eq "${git_re}commit\b" <<<"$cmd" || exit 0

dir=$cwd
if [[ $cmd =~ ^[[:space:]]*cd[[:space:]]+([^[:space:]\;\&\|]+) ]]; then dir=${BASH_REMATCH[1]}; fi
if [[ $cmd =~ git[[:space:]]+-C[[:space:]]+([^[:space:]\;\&\|]+) ]]; then dir=${BASH_REMATCH[1]}; fi
dir=${dir//[\"\']/}
dir=${dir/#\~/$HOME}
[[ $dir == /* ]] || dir="$cwd/$dir"

branch=$(git -C "$dir" branch --show-current 2>/dev/null)
if [[ $branch == dev || $branch == main ]]; then
  decide deny "Never commit on $branch. Work on a feature branch and open a pull request into dev."
fi

# a linked worktree has its own git dir, distinct from the common one
mapfile -t dirs < <(git -C "$dir" rev-parse --path-format=absolute --git-dir --git-common-dir 2>/dev/null)
if [[ ${#dirs[@]} -eq 2 && ${dirs[0]} != "${dirs[1]}" ]]; then exit 0; fi

decide ask "Direct commit outside a worktree. Allowed for edits of at most 50 lines in at most 3 files. Larger edits belong in a worktree."
