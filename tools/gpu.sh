#!/bin/sh
# Copies the tree to the machine with a GPU, builds it there and runs its tests.
#
#   THIN_GPU=host tools/gpu.sh [arguments of pytest]     or, after --, another command
#
# What was built there stays, so a second run takes seconds. Launches kept in ~/.cache/thin-next go too.
set -e
: "${THIN_GPU:?names the machine, as ssh knows it}"
cd "$(dirname "$0")/.."
to=.cache/thin-next
# (Each branch has its own: several may be at it.)
tree=$to/$(git branch --show-current | tr / -)
[ "$1" = -- ] && shift || set -- pytest -q tests/hw "$@"
rsync -a --mkpath --delete --filter=':- .gitignore' --exclude=.git ./ "$THIN_GPU:$tree/"
[ ! -d ~/$to/hw ] || rsync -a --delete ~/$to/hw/ "$THIN_GPU:$to/hw/"
quoted=$(printf " '%s'" "$@")
exec ssh -tt "$THIN_GPU" "cd $tree && uv sync -q && exec uv run --no-sync $quoted" </dev/null
