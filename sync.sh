#!/usr/bin/env bash
# Push the project to LZ DA and sync its uv environment there.
set -euo pipefail
cd "$(dirname "$0")"
REMOTE=ec2-incorta
DEST='~/Projects/langgraph-bedrock'
ssh "$REMOTE" "mkdir -p $DEST"
rsync -az --delete --exclude-from=.gitignore --exclude=.git ./ "$REMOTE:$DEST/"
ssh "$REMOTE" "cd $DEST && ~/.local/bin/uv sync"
