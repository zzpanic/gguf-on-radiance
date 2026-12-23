#!/bin/sh
# tests/rerank_gpu_check.cpp on a finished plugin, for: SO=PLUGIN.so python3 tests/rerank_ref_test.py --gpu tests/rerank_so_check.sh
exec "$(dirname "$0")/so_tests.sh" rerank_gpu_check "$@"
