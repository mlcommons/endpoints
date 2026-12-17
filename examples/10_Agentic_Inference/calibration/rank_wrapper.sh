#!/bin/bash
# Usage: torchrun ... --no-python bash rank_wrapper.sh <script.py> <args...>
# Gives every rank its own tilelang kernel cache: ranks compiling the same kernel otherwise race on
# ~/.tilelang/cache/<hash> and crash with FileExistsError.
export TILELANG_CACHE_DIR=${TL_CACHE_ROOT:-/tmp/tilelang_cache_$USER}/rank${RANK}
mkdir -p "$TILELANG_CACHE_DIR"
exec python "$@"
