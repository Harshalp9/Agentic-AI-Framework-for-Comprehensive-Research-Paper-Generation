#!/usr/bin/env sh
set -eu

if [ "$#" -ne 2 ]; then
  echo "Usage: scripts/restore.sh <database.dump> <files.tar.gz>" >&2
  exit 2
fi
db_backup=$1
files_backup=$2
if [ ! -f "$db_backup" ] || [ ! -f "$files_backup" ]; then
  echo "Both backup files must exist." >&2
  exit 2
fi

docker compose stop --timeout 1800 api web

docker compose exec -T db sh -c 'pg_restore --clean --if-exists --no-owner -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < "$db_backup"
docker compose run --rm --no-deps api tar -C /app -xzf - < "$files_backup"
docker compose start api web
printf 'Restored database and uploaded/generated files.\n'
