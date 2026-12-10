#!/usr/bin/env bash
# Compile the compact C++ time-dependent routing core into tidalnet/_tncore.so.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/tidalnet/native/tncore.cpp"
OUT="$ROOT/tidalnet/_tncore.so"

CXX="${CXX:-g++}"
if ! command -v "$CXX" >/dev/null 2>&1; then
  CXX="c++"
fi

"$CXX" -O3 -std=c++17 -shared -fPIC -o "$OUT" "$SRC"
echo "native core built: $OUT"
