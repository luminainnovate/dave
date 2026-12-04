#!/usr/bin/env bash
# Give a bound conversation a git worktree of its own to build in.
#
#   ./bind_worktree.sh <conversation-dir-name> [--no-install]
#   ./bind_worktree.sh veriform-ui_e6b3b8906f60
#
# A conversation is bound by `conversations/<name>`. When that is a symlink to
# the developer's own checkout, every build runs in the same folder people merge
# and pull in: a `git checkout main && git pull` there mid-build moves the
# build's uncommitted edits onto `main`, and the ship step finds no build branch
# to ship (KAN-327, 2026-12-04 - a verified fix was left on `main`).
#
# This replaces the symlink with a linked worktree of the same repository,
# detached at origin's default branch. The worktree shares the repository's
# objects and remote, but has its own HEAD, index and files, so nothing done in
# the developer's checkout can move it. The orchestrator mounts the repository's
# .git into the build container (a worktree's .git is a pointer to it), and
# between builds ship.py parks the worktree on a detached origin/<base>, since
# git will not check out `main` in two worktrees at once.
#
# Carried across from the old checkout: the pipeline's own state
# (.cline_context, .cline_logs). Not carried: .env files - builds run without
# them, as CI does (docker-compose.ephemeral-*.yml masks Backend/.env). Then
# `npm ci` for each package-lock.json, unless --no-install; the builder would
# otherwise do it on its first iteration.
#
# Safe to re-run: an already-converted binding is reported and left alone.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:-}"
INSTALL=1
[ "${2:-}" = "--no-install" ] && INSTALL=0

if [ -z "$NAME" ]; then
    echo "usage: $0 <conversation-dir-name> [--no-install]" >&2
    ls -1 "$HERE/conversations" >&2 2>/dev/null || true
    exit 2
fi

CONV="$HERE/conversations/$NAME"

if [ ! -L "$CONV" ]; then
    if [ -d "$CONV" ] && [ -f "$CONV/.git" ]; then
        echo "✓ $NAME is already a linked worktree of $(git -C "$CONV" rev-parse --path-format=absolute --git-common-dir)"
        exit 0
    fi
    echo "❌ $CONV is not a symlink to a checkout; nothing to convert." >&2
    exit 1
fi

REPO="$(readlink -f "$CONV")"
if ! git -C "$REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "❌ $CONV points at $REPO, which is not a git checkout." >&2
    exit 1
fi

# A build mounts this path; replacing it under a running container would strand it.
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^cline-builder-'; then
    echo "❌ A build container is running. Wait for it to finish, then run this again." >&2
    docker ps --format '  {{.Names}}  ({{.Status}})' | grep cline-builder- >&2 || true
    exit 1
fi

git -C "$REPO" fetch -q origin
BASE="$(git -C "$REPO" symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')"
BASE="${BASE:-main}"

echo "Converting conversations/$NAME"
echo "  from: symlink -> $REPO"
echo "  to:   linked worktree of $REPO, detached at origin/$BASE"

rm "$CONV"
if ! git -C "$REPO" worktree add -q --detach "$CONV" "origin/$BASE"; then
    ln -s "$REPO" "$CONV"
    echo "❌ git worktree add failed; the symlink is restored." >&2
    exit 1
fi

for STATE in .cline_context .cline_logs; do
    if [ -d "$REPO/$STATE" ]; then
        cp -a "$REPO/$STATE" "$CONV/"
        echo "  copied $STATE"
    fi
done

if [ "$INSTALL" = 1 ]; then
    while IFS= read -r LOCK; do
        DIR="$(dirname "$LOCK")"
        REL="${DIR#"$CONV"}"; REL="${REL#/}"
        echo "  npm ci in ${REL:-.}"
        (cd "$DIR" && npm ci --no-audit --no-fund --loglevel=error) \
            || echo "  ⚠ npm ci in ${REL:-.} failed; the build will retry it."
    done < <(find "$CONV" -name package-lock.json -not -path '*/node_modules/*' -not -path '*/.claude/*')
fi

echo "✓ conversations/$NAME is now its own worktree."
echo "  The old checkout's .cline_context/.cline_logs were copied, not moved; delete them"
echo "  from $REPO when you no longer need them."
