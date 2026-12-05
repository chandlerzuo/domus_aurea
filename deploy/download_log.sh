#!/usr/bin/env bash
# Download the Guandan server log from the server.
#   deploy/download_log.sh ubuntu@1.2.3.4
# The systemd install (deploy/setup.sh) sends the service's output to the journal, not to a file, so this saves the journal of
# guandan.service as a text file.
set -euo pipefail

REMOTE_UNIT=guandan                                                      # systemd unit on the server
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DIR="$REPO_ROOT/data/server_logs"                                  # where the copy goes, relative to the repo root

[ $# -eq 1 ] || { echo "usage: $0 <username>@<server>" >&2; exit 1; }

mkdir -p "$LOCAL_DIR"
OUT="$LOCAL_DIR/${REMOTE_UNIT}_$(date +%Y%m%d_%H%M%S).log"
ssh "$1" "sudo journalctl -u $REMOTE_UNIT --no-pager -o short-iso" > "$OUT"
echo "saved $(wc -l < "$OUT") lines to $OUT"
