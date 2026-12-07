#!/usr/bin/env bash
# Before shell commands: ask before commands that can destroy uncommitted or untracked work.
source "$(dirname "$0")/lib.sh"
scratch="/tmp/claude-$(id -u)"

ask() {
  decide ask "Destructive command ($1). It can destroy uncommitted or untracked work."
}

git_re='\bgit(\s+-[Cc]\s+\S+|\s+--?\S+)*\s+'
end='(\s|$|[;&|)])'
patterns=(
  "${git_re}reset\b[^;&|]*--hard"
  "${git_re}clean\b[^;&|]*\s-[a-zA-Z]*f"
  "${git_re}checkout\s+(--\s+)?\.${end}"
  "${git_re}restore\b[^;&|]*\s\.${end}"
  "${git_re}branch\b[^;&|]*\s-[a-zA-Z]*D"
  "${git_re}stash\s+(drop|clear)\b"
  "${git_re}worktree\s+remove\b[^;&|]*\s(--force|-f)\b"
)
for re in "${patterns[@]}"; do
  m=$(grep -Eo "$re" <<<"$cmd" | head -1)
  [[ -n $m ]] && ask "$m"
done

# rm -r: every target must resolve inside the cwd (not the cwd itself) or the claude scratchpad
base=$cwd
while IFS= read -r seg; do
  read -ra tok <<<"${seg//[\"\']/}"
  [[ ${tok[0]} == sudo ]] && tok=("${tok[@]:1}")
  if [[ ${tok[0]} == cd && -n ${tok[1]} ]]; then
    d=${tok[1]/#\~/$HOME}
    [[ $d == /* ]] || d="$base/$d"
    base=$(realpath -m "$d")
    continue
  fi
  [[ ${tok[0]} == rm ]] || continue
  rec=0 targets=()
  for t in "${tok[@]:1}"; do
    case $t in
      --recursive) rec=1 ;;
      --*) ;;
      -*) [[ $t == *[rR]* ]] && rec=1 ;;
      *) targets+=("$t") ;;
    esac
  done
  ((rec)) || continue
  for t in "${targets[@]}"; do
    [[ $t == *'$'* ]] && ask "rm -r $t"
    t=${t/#\~/$HOME}
    [[ $t == /* ]] || t="$base/$t"
    r=$(realpath -m "$t")
    [[ $r == "$scratch"/* ]] && continue
    [[ $r == "$cwd"/* ]] && continue
    ask "rm -r $r"
  done
done < <(sed -E 's/(&&|\|\||[;&|])/\n/g' <<<"$cmd")
exit 0
