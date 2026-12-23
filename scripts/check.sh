#!/usr/bin/env bash
# Run the project checks. Two uses:
#   scripts/check.sh          run the checks now
#   scripts/check.sh --hook   Claude Code Stop hook: run them only when code changed
#                             since the last pass, and send Claude back on failure
# Hook exit codes: 0 = pass or nothing to check, 2 = failed (Claude continues),
# 1 = shown to the user only (tools missing, or still failing after one more try).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.venv/bin:$PATH"

CHECK="make check"
NEEDS="make ruff mypy pytest python"
CODE='\.(py|sql|toml)$'

if [ "${1:-}" != "--hook" ]; then eval "$CHECK"; exit; fi

input="$(cat)"
# Changed code files and their content. A deleted file counts as a change.
fingerprint() {
  { git diff --name-only HEAD; git ls-files --others --exclude-standard; } |
    grep -v node_modules/ | grep -E "$CODE" | sort -u |
    while IFS= read -r f; do
      printf '%s ' "$f"
      if [ -f "$f" ]; then git hash-object "$f"; else echo deleted; fi
    done
}
now="$(fingerprint)"
[ -z "$now" ] && exit 0
stamp="$(git rev-parse --absolute-git-dir)/claude-check-passed"
[ -f "$stamp" ] && [ "$now" = "$(cat "$stamp")" ] && exit 0

for tool in $NEEDS; do
  if ! command -v "$tool" >/dev/null 2>&1 && [ ! -e "$tool" ]; then
    echo "Checks were not run: $tool is not installed." >&2
    exit 1
  fi
done

if output="$(eval "$CHECK" 2>&1)"; then
  printf '%s' "$now" > "$stamp"
  exit 0
fi
echo "$CHECK failed:" >&2
printf '%s\n' "$output" | tail -n 60 >&2
# One more try per turn; after that, let Claude stop and show the failure.
if printf '%s' "$input" | grep -Eq '"stop_hook_active" *: *true'; then exit 1; fi
exit 2
