#!/usr/bin/env bash
# Uploads docs/public (run docs/build.sh first) to demaudio.com/doc/caroli/ over SFTP, as
# LinFIR's `just upload-doc`: the folder on the server becomes a copy of docs/public.
#
#   docs/publish.sh             upload
#   docs/publish.sh --dry-run   say what would be uploaded or deleted, change nothing
#
# Needs FTP_SERVER, FTP_USERNAME and FTP_PASSWORD, in the environment or in docs/.env (ignored
# by git: never commit it, the repository is public), and lftp.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi
: "${FTP_SERVER:?Set FTP_SERVER (in the environment or docs/.env)}"
: "${FTP_USERNAME:?Set FTP_USERNAME (in the environment or docs/.env)}"
: "${FTP_PASSWORD:?Set FTP_PASSWORD (in the environment or docs/.env)}"
command -v lftp > /dev/null || { echo "lftp not found (brew install lftp, apt install lftp)"; exit 1; }
if [ ! -f public/index.html ] || [ ! -f public/api/caroli/index.html ]; then
    echo "docs/public is incomplete: run docs/build.sh first"
    exit 1
fi

dry=""
[ "${1:-}" = "--dry-run" ] && dry="--dry-run"
lftp -u "$FTP_USERNAME","$FTP_PASSWORD" "sftp://$FTP_SERVER" -e "
    set sftp:auto-confirm yes; set net:timeout 30; set net:max-retries 2;
    mirror --reverse --delete --parallel=4 $dry public www/doc/caroli; bye"
[ -z "$dry" ] && echo "Published: https://demaudio.com/doc/caroli/"
