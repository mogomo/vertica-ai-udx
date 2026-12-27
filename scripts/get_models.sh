#!/usr/bin/env bash
# Gets ONNX Runtime and the models, checks them, and prepares them in third_party/.
#
#   scripts/get_models.sh [--download_only] [--from=DIR] [NAME ...]
#
#   NAME             a description models/NAME.model (default: e5-small)
#   --download_only  only download and check. Needs no compiler, so it works on another machine
#   --from=DIR       no network: take the files from DIR
#
#   NAME classify    the model of the optional function vai.classify, 1.1 GB. Its ONNX file was exported for this
#                    project (tools/classify) and comes from a release of this repository on GitHub
#
#   NAME rerank      the model of the optional function vai.rerank, 270 MB
#
# Without a network on the Vertica node:
#   on a machine with a network:  scripts/get_models.sh --download_only
#   copy its folder third_party/download to the node, then there:
#                                 scripts/get_models.sh --from=DIR
# If that machine has another processor type, set ARCH=x86_64 or ARCH=aarch64 on it.
#
# Every file is checked with SHA-256. Files that are already there are not loaded again.
set -euo pipefail
cd "$(dirname "$0")/.."

ORT=1.32.0
ARCH="${ARCH:-$(uname -m)}"
case "$ARCH" in
    x86_64)  ORT_FILE=onnxruntime-linux-x64-$ORT.tgz
             ORT_SHA=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;;
    aarch64) ORT_FILE=onnxruntime-linux-aarch64-$ORT.tgz
             ORT_SHA=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
    *) echo "get_models.sh: no ONNX Runtime for $ARCH. Set ARCH=x86_64 or ARCH=aarch64" >&2; exit 2 ;;
esac

FROM=""
DOWNLOAD_ONLY=no
MODELS=()
for arg in "$@"; do
    case "$arg" in
        --download_only) DOWNLOAD_ONLY=yes ;;
        --from=*)  FROM="${arg#--from=}" ;;
        -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
        -*) echo "get_models.sh: unknown argument: $arg" >&2; exit 2 ;;
        *)  MODELS+=("$arg") ;;
    esac
done
[ ${#MODELS[@]} -gt 0 ] || MODELS=(e5-small)

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
value() { sed -n "s/^$2 *= *//p" "models/$1.model"; }

# get FILE URL SHA256: FILE is the name in third_party/download
get() {
    local file="third_party/download/$1"
    if [ -f "$file" ] && [ "$(sha "$file")" = "$3" ]; then return; fi
    echo "get $1"
    if [ -n "$FROM" ]; then
        [ -f "$FROM/$1" ] || { echo "get_models.sh: $FROM/$1 not found" >&2; exit 1; }
        cp "$FROM/$1" "$file.part"
    else
        curl -fL --retry 3 -sS -o "$file.part" "$2" || { rm -f "$file.part"; echo "get_models.sh: cannot get $2" >&2; exit 1; }
    fi
    if [ "$(sha "$file.part")" != "$3" ]; then
        rm -f "$file.part"
        echo "get_models.sh: $1 has a wrong checksum" >&2
        exit 1
    fi
    mv "$file.part" "$file"
}

CLASSIFY=no
RERANK=no
NAMES=()
for m in "${MODELS[@]}"; do
    if [ "$m" = classify ]; then CLASSIFY=yes; continue; fi
    if [ "$m" = rerank ]; then RERANK=yes; continue; fi
    NAMES+=("$m")
    [ -f "models/$m.model" ] || { echo "get_models.sh: models/$m.model not found" >&2; exit 1; }
done
mkdir -p third_party/download third_party/models
get "$ORT_FILE" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT/$ORT_FILE" "$ORT_SHA"
if [ $CLASSIFY = yes ]; then
    mkdir -p third_party/download/classify
    # fastino/gliner2-multi-v1, Apache-2.0
    url="${CLASSIFY_URL:-https://github.com/mogomo/vertica-ai-udx/releases/download/classify-model-1}"
    get classify/model.onnx "$url/classify-model.onnx" eb1d0372a373fce996a27b553a44e289640ef2c74ee5cbeedcd9c84054b8761a
    get classify/model.onnx.data "$url/classify-model.onnx.data" da8353700865bc6de55d21018d729ee71ff47b72b737648e3c91bb2bbe2494a4
    get classify/tokenizer.json https://huggingface.co/fastino/gliner2-multi-v1/resolve/ce747d79a8e362d3dee0b0b26d1201f7f1a8615a/tokenizer.json \
        a1c7ccb287623cccb7c03150953b6d2a09dd95122933393c9151c3a60095c97e
fi
if [ $RERANK = yes ]; then
    # Apache-2.0
    url=https://huggingface.co/Horizon-Labs/multilingual-reranker-small/resolve/71cee4be46041e0d204350b57189e5903fe735e1
    get rerank.original.onnx $url/onnx/model_quantized.onnx f913154682468bfe92d6a7e02ed4e994e548c112fddc74452b573b17c949046e
    get rerank.tokenizer.json $url/tokenizer.json 7925f638b5444897efe3b4608eed56c1652f0ed39c2662c8302de1bc264c6088
fi
for m in ${NAMES[@]+"${NAMES[@]}"}; do
    get "$m.original.onnx" "$(value "$m" source_url)/$(value "$m" source_onnx)" "$(value "$m" source_onnx_sha256)"
    get "$m.tokenizer.json" "$(value "$m" source_url)/$(value "$m" source_tokenizer)" "$(value "$m" source_tokenizer_sha256)"
done
if [ "$DOWNLOAD_ONLY" = yes ]; then echo "Ready: $PWD/third_party/download"; exit 0; fi

if [ "$(cat third_party/onnxruntime/VERSION_NUMBER 2>/dev/null)" != "$ORT" ]; then
    rm -rf third_party/onnxruntime
    mkdir third_party/onnxruntime
    tar -xzf "third_party/download/$ORT_FILE" -C third_party/onnxruntime --strip-components=1 --no-same-owner
fi
make --no-print-directory build/tools/prepare_model
if [ $CLASSIFY = yes ]; then
    rm -rf third_party/classify
    mkdir third_party/classify
    # Links to the same files, or copies if the file system has no links.
    for f in model.onnx model.onnx.data; do
        ln "third_party/download/classify/$f" third_party/classify/ 2>/dev/null || cp "third_party/download/classify/$f" third_party/classify/
    done
    build/tools/prepare_model third_party/download/classify/tokenizer.json third_party/classify/classify
    chmod a+r third_party/classify/*
    echo "Ready: classify (Apache-2.0)"
fi
# prepare NAME DIR: in a folder of its own, so a stopped run leaves no half file behind.
prepare() {
    rm -rf "$2/tmp"
    mkdir -p "$2/tmp"
    build/tools/prepare_model third_party/onnxruntime/lib/libonnxruntime.so.1 "third_party/download/$1.original.onnx" \
        "third_party/download/$1.tokenizer.json" "$2/tmp/$1"
    chmod a+r "$2"/tmp/*
    mv "$2"/tmp/* "$2/"
    rmdir "$2/tmp"
}
if [ $RERANK = yes ]; then
    prepare rerank third_party/rerank
    echo "Ready: rerank (Apache-2.0)"
fi
for m in ${NAMES[@]+"${NAMES[@]}"}; do
    prepare "$m" third_party/models
    cp "models/$m.model" third_party/models/
    echo "Ready: $m ($(value "$m" source_license))"
done
