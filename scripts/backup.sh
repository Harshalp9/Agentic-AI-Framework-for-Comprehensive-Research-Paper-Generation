#!/usr/bin/env sh
set -eu
umask 077

backup_dir=${1:-backups}
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$backup_dir"
db_backup="$backup_dir/paperforge-db-$timestamp.dump"
files_backup="$backup_dir/paperforge-files-$timestamp.tar.gz"

restart_app() {
  docker compose start api web >/dev/null
}
trap restart_app EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker compose stop --timeout 1800 api web

docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$db_backup"
docker compose run --rm --no-deps api tar -C /app -czf - uploads outputs > "$files_backup"
printf 'Created %s and %s\n' "$db_backup" "$files_backup"
