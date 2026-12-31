#!/bin/sh
# Copies the tree to the machine with a GPU, builds it there and runs its tests.
#
#   THIN_GPU=host tools/gpu.sh [arguments of pytest]     or, after --, another command
#
# What was built there stays, so a second run takes seconds. One run at a time has the GPU, for 15
# minutes at most (LIMIT=seconds); another waits for it.
set -e
: "${THIN_GPU:?names the machine, as ssh knows it}"
cd "$(dirname "$0")/.."
to=.cache/thin-tests
# (Each branch has its own: several may be at it.)
tree=$to/$(git branch --show-current | tr / -)
[ "$1" = -- ] && shift || set -- pytest -q tests/hw "$@"
rsync -a --mkpath --delete --filter=':- .gitignore' --exclude=.git ./ "$THIN_GPU:$tree/"
[ ! -d ~/$to/hw ] || rsync -a --delete ~/$to/hw/ "$THIN_GPU:$to/hw/"
quoted=$(printf " '%s'" "$@")
alone="flock -w 1800 /tmp/thin-gpu-run.lock timeout -k 5 ${LIMIT:-900}"
exec ssh -tt "$THIN_GPU" "cd $tree && uv sync -q && exec $alone uv run --no-sync $quoted" </dev/null
