#!/usr/bin/env bash
# Lossless: tar.gz the pool round directories of a finished split, verify the archive lists them, then remove the originals.
set -euo pipefail
d="$1"; cd "$d"
dirs=$(ls -d *round_[0-9][0-9] 2>/dev/null || true)
[ -z "$dirs" ] && exit 0
tar -czf POOLS.tar.gz $dirs
n_files=$(find $dirs -type f | wc -l); n_tar=$(tar -tzf POOLS.tar.gz | grep -cv '/$')
[ "$n_files" = "$n_tar" ] || { echo "MISMATCH $d"; rm -f POOLS.tar.gz; exit 1; }
find $dirs -type f -name window.csv -exec sha256sum {} + > POOLS_WINDOW_SHA256.txt
rm -rf $dirs
