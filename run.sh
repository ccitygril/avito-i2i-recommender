#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname)" = Darwin ]; then
    omp=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/sklearn/.dylibs")')
    if [ -f "$omp/libomp.dylib" ]; then
        export DYLD_LIBRARY_PATH="$omp:${DYLD_LIBRARY_PATH:-}"
    fi
fi
python3 predict.py "$@"
