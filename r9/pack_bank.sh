#!/usr/bin/env bash
set -euo pipefail
d="$1"; cd "$d"
[ -d bank ] || exit 0
sha256sum bank/*.csv > BANK_SHA256.txt
tar -czf BANK.tar.gz bank
[ "$(ls bank/*.csv | wc -l)" = "$(tar -tzf BANK.tar.gz | grep -c '\.csv$')" ] || { echo "MISMATCH $d"; rm -f BANK.tar.gz; exit 1; }
rm -rf bank
