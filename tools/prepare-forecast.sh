#!/bin/sh
# Local Ubuntu package extraction only. Never alter the host R installation.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/.venv/r-local"
test -d "$root/.venv" && test ! -e "$dest" || { echo "Expected an existing venv without r-local" >&2; exit 1; }
dir=$(mktemp -d)
echo "Download directory: $dir"
cd "$dir"
xargs apt-get download < "$root/tools/forecast-packages.txt"
sha256sum -c "$root/tools/forecast-sha256.txt"
mkdir -p "$dest"
while read -r hash file; do dpkg-deb -x "$file" "$dest"; done < "$root/tools/forecast-sha256.txt"
etc="$dest/usr/lib/R/etc"
for name in Makeconf Renviron.site Rprofile.site ldpaths repositories; do
    ln -sfn "$dest/etc/R/$name" "$etc/$name"
done
ln -sfn Renviron.ucf "$etc/Renviron"
