#!/usr/bin/env bash
# Installs or removes the library. Used by make deploy and make undeploy.
#
#   scripts/deploy.sh NAME ...     install with these models (see models/)
#   scripts/deploy.sh --undeploy            remove everything
#   scripts/deploy.sh --classify            install the optional library with vai.classify
#   scripts/deploy.sh --undeploy_classify   remove only that
#   scripts/deploy.sh --rerank, --undeploy_rerank   the same for the optional library with vai.rerank
#
# Connection: vsql reads VSQL_HOST, VSQL_PORT, VSQL_USER, VSQL_PASSWORD and VSQL_DATABASE from the
# environment. Run it on a Vertica node as a database administrator: CREATE LIBRARY reads the files from
# the node of the session and copies them to all nodes.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v vsql >/dev/null || PATH="$PATH:/opt/vertica/bin"

DEPENDS="$PWD/third_party/onnxruntime/lib/libonnxruntime.so.1"
case "${1:-}" in
    --undeploy)          exec vsql -X -f sql/uninstall.sql ;;
    --undeploy_classify) exec vsql -X -f sql/uninstall_classify.sql ;;
    --undeploy_rerank)   exec vsql -X -f sql/uninstall_rerank.sql ;;
    --classify)
        LIBRARY=libvai_classify.so INSTALL=sql/install_classify.sql HINT="scripts/get_models.sh classify and make classify"
        for f in model.onnx model.onnx.data classify.tok; do DEPENDS="$DEPENDS:$PWD/third_party/classify/$f"; done ;;
    --rerank)
        LIBRARY=libvai_rerank.so INSTALL=sql/install_rerank.sql HINT="scripts/get_models.sh rerank and make rerank"
        for f in rerank.onnx rerank.onnx.data rerank.tok; do DEPENDS="$DEPENDS:$PWD/third_party/rerank/$f"; done ;;
    ""|-*) echo "deploy.sh: name at least one model" >&2; exit 2 ;;
    *)
        LIBRARY=libvai.so INSTALL=sql/install.sql HINT="scripts/get_models.sh $* and make"
        for m in "$@"; do
            cp "models/$m.model" third_party/models/
            for end in model onnx onnx.data tok; do DEPENDS="$DEPENDS:$PWD/third_party/models/$m.$end"; done
        done ;;
esac
case "$PWD" in *[:\']*) echo "deploy.sh: the path of this folder must not contain : or '" >&2; exit 1 ;; esac
IFS=: read -r -a files <<< "$PWD/build/$LIBRARY:$DEPENDS"
for f in "${files[@]}"; do
    [ -r "$f" ] || { echo "deploy.sh: $f not found. Run $HINT first" >&2; exit 1; }
done

vsql -X -v "libfile='$PWD/build/$LIBRARY'" -v "depends='$DEPENDS'" -f "$INSTALL"
if [ "$1" = --classify ]; then
    exec vsql -X -A -t -v ON_ERROR_STOP=1 -c "SELECT 'Installed: classify, test answer: ' || category FROM (SELECT vai.classify(1, 'My parcel has not arrived.'::VARCHAR
        USING PARAMETERS categories = 'delivery problem|refund') OVER ()) t"
fi
if [ "$1" = --rerank ]; then
    exec vsql -X -A -t -v ON_ERROR_STOP=1 -c "SELECT 'Installed: rerank, test score: ' || score::NUMERIC(4,3) FROM (SELECT vai.rerank(1, 'Where is my parcel?'::VARCHAR,
        'You can follow your parcel with the number in the e-mail.'::VARCHAR) OVER ()) t"
fi
# Loads every model once, so a problem shows here and not in the first query.
for m in "$@"; do
    vsql -X -A -t -v ON_ERROR_STOP=1 -c "SELECT 'Installed: model $m, ' || ARRAY_LENGTH(vai.embed('test' USING PARAMETERS model = '$m')) || ' dimensions'"
done
