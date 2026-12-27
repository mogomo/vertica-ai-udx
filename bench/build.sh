#!/bin/bash
# Usage: build.sh ORT_DIR OUT_DIR   (ORT_DIR: the unpacked onnxruntime-linux-x64 release)
# -march=x86-64-v3 allows AVX2 and FMA for the static model loop; ONNX Runtime chooses its own kernels at run time.
set -e
S=$(cd "$(dirname "$0")" && pwd); mkdir -p "$2"
F="-std=c++17 -O3 -Wall -Wextra"
g++ $F -I"$1/include" "$S/ort_bench.cpp" -o "$2/ort_bench" -L"$1/lib" -lonnxruntime -Wl,-rpath,"$1/lib" -pthread
g++ $F -ffast-math -march=x86-64-v3 "$S/static_bench.cpp" -o "$2/static_bench_v3" -pthread
g++ $F -ffast-math "$S/static_bench.cpp" -o "$2/static_bench_base" -pthread
