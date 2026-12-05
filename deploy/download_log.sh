#!/usr/bin/env bash
# Download the Guandan server log (and its rotated copies) from the server.
#   deploy/download_log.sh ubuntu@1.2.3.4
set -euo pipefail

REMOTE_DIR=/var/lib/guandan                                              # where the service writes server.log
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DIR="$REPO_ROOT/data/server_logs"                                  # where the copy goes, relative to the repo root

[ $# -eq 1 ] || { echo "usage: $0 <username>@<server>" >&2; exit 1; }

mkdir -p "$LOCAL_DIR"
# The files belong to the "guandan" user, so read them with sudo and stream them back as a tar (nothing is left on the server).
ssh "$1" "sudo sh -c 'cd $REMOTE_DIR && tar cf - server.log*'" | tar xf - -C "$LOCAL_DIR"
echo "saved to $LOCAL_DIR:"
ls -l "$LOCAL_DIR"
