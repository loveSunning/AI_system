#!/usr/bin/env bash
# Run inside the CoreX container with the repository mounted.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
sdk=${COREX_HOME:-${COREX_SDK_DIR:-/usr/local/corex}}
arch=${COREX_ARCH:-ivcore11}
python=${PYTHON:-python3}
build="build/corex-$arch"

[[ -x "$sdk/bin/clang++" ]] || {
  echo "Missing $sdk/bin/clang++. Set COREX_HOME to the CoreX SDK root." >&2
  exit 1
}
"$sdk/bin/clang++" --version
cmake -S . -B "$build" -DILU_BACKEND=corex -DCOREX_HOME="$sdk" \
  -DCOREX_ARCH="$arch" -DPython3_EXECUTABLE="$(command -v "$python")"
cmake --build "$build" --target ilu_add_rms --verbose
"$python" experiments/01_add_rms/check.py \
  --library "$build/experiments/01_add_rms/libilu_add_rms.so" "$@"
