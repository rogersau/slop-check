#!/usr/bin/env bash
# Create only the specified NEW private repository; never reuse another repo.
set -Eeuo pipefail

OWNER='rogersau'
NAME='image-provenance'
TARGET="$OWNER/$NAME"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }

if [[ $# -eq 1 && "$1" == '--dry-run' ]]; then
  printf 'Would create NEW PRIVATE GitHub repository %s, verify privacy, and push the specification from:\n%s\nNo changes made.\n' "$TARGET" "$ROOT"
  exit 0
fi
[[ $# -eq 0 ]] || fail 'Usage: bash scripts/create-private-repo.sh [--dry-run]'

command -v git >/dev/null 2>&1 || fail 'Git is required.'
command -v gh >/dev/null 2>&1 || fail 'Install the GitHub CLI, then authenticate with gh auth login.'
[[ -z "${GIT_DIR:-}" && -z "${GIT_WORK_TREE:-}" ]] || fail 'Unset GIT_DIR/GIT_WORK_TREE before running this script.'

# Refuse any existing or parent working tree. Nothing is written before this check.
if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  fail 'Extract the package outside an existing Git repository. Existing repositories are never reused.'
fi

FILES=(
  README.md AGENTS.md .gitignore
  docs/MVP.md docs/ARCHITECTURE.md docs/PROVIDERS.md docs/IMPLEMENTATION.md
  docs/PACKAGE-VALIDATION.md
  scripts/create-private-repo.sh
)
for path in "${FILES[@]}"; do
  [[ -f "$ROOT/$path" && ! -L "$ROOT/$path" ]] || fail "Missing file or unsafe symlink: $path"
done

# Force github.com rather than inheriting a different configured enterprise host.
export GH_HOST='github.com'
login="$(gh api user --jq '.login')" || fail 'GitHub authentication failed. Run gh auth login and retry.'
[[ "$login" == "$OWNER" ]] || fail "Authenticated as $login, but this package targets $OWNER. No repository created."
[[ -n "$(git -C "$ROOT" config user.name || true)" ]] || fail 'Configure your Git author name before running this script.'
[[ -n "$(git -C "$ROOT" config user.email || true)" ]] || fail 'Configure your Git author email before running this script.'

on_error() {
  local code=$?
  printf '\nStopped without deleting or overwriting repositories. A private repository or local commit may already exist; inspect %s before retrying.\n' "$TARGET" >&2
  exit "$code"
}
trap on_error ERR

# This command fails if the repository already exists; there is no reuse fallback.
gh repo create "$TARGET" --private --disable-wiki \
  --description 'Client-first image provenance checker: MVP specification for browser analysis and optional provider checks on Cloudflare.'

privacy="$(gh repo view "$TARGET" --json isPrivate --jq '.isPrivate')"
[[ "$privacy" == 'true' ]] || fail 'Repository privacy could not be confirmed. No files have been pushed.'

git init --initial-branch=main "$ROOT"
git -C "$ROOT" add -- "${FILES[@]}"
git -C "$ROOT" commit -m 'docs: specify client-first image provenance MVP'
git -C "$ROOT" remote add origin "https://github.com/$TARGET.git"

# Use the authenticated CLI for this push only; do not change global Git config.
git -C "$ROOT" -c credential.helper= \
  -c 'credential.helper=!gh auth git-credential' push --set-upstream origin main

local_sha="$(git -C "$ROOT" rev-parse HEAD)"
remote_sha="$(gh api "repos/$TARGET/commits/main" --jq '.sha')"
[[ "$local_sha" == "$remote_sha" ]] || fail 'Push completed but remote commit verification did not match. Inspect the repository.'
privacy="$(gh repo view "$TARGET" --json isPrivate --jq '.isPrivate')"
[[ "$privacy" == 'true' ]] || fail 'Final repository privacy verification failed. Inspect GitHub immediately.'
printf '\nCreated and verified PRIVATE repository: https://github.com/%s\nCommit: %s\n' "$TARGET" "$local_sha"
