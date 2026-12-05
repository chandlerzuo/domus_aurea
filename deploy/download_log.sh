#!/usr/bin/env bash
# Download the hands log (every recorded deal: hands, plays, results, reviews) from the server.
#   deploy/download_log.sh ubuntu@1.2.3.4
# It is the SQLite database /var/lib/guandan/games.db. The copy replaces data/games.db in the repo (the file the analysis scripts
# use, e.g. --db games.db); the previous local copy is kept as data/games.db.prev.
set -euo pipefail

REMOTE_DB=/var/lib/guandan/games.db                                      # the database on the server (owned by the "guandan" user)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DB="$REPO_ROOT/data/games.db"                                      # where the copy goes, relative to the repo root

[ $# -eq 1 ] || { echo "usage: $0 <username>@<server>" >&2; exit 1; }

mkdir -p "$(dirname "$LOCAL_DB")"
TMP="$LOCAL_DB.download"
trap 'rm -f "$TMP"' EXIT
ssh "$1" "sudo cat $REMOTE_DB" > "$TMP"
python3 -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); assert c.execute('pragma integrity_check').fetchone()[0]=='ok'; print(c.execute('select count(*) from deals').fetchone()[0], 'deals')" "$TMP"
[ ! -f "$LOCAL_DB" ] || mv "$LOCAL_DB" "$LOCAL_DB.prev"
mv "$TMP" "$LOCAL_DB"
echo "saved to $LOCAL_DB"
