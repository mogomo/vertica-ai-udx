#!/usr/bin/env bash
# Learns the ready-made concepts of pack/ with an installed model and keeps the rules in the table vai.concept_rules.
# Run it after make deploy, and again after a new version of the pack or with another model.
#
#   scripts/install_concepts.sh [MODEL]     MODEL is needed only if several models are installed
#
# Connection: vsql reads VSQL_HOST, VSQL_PORT, VSQL_USER, VSQL_PASSWORD and VSQL_DATABASE from the
# environment. It works from any machine with vsql. The user needs the right to create tables in the schema vai.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v vsql >/dev/null || PATH="$PATH:/opt/vertica/bin"
case "${1:-}" in -h|--help) sed -n '2,8p' "$0"; exit 0 ;; esac

# The model files belong to the library: "libonnxruntime.so.1, e5-small.model, e5-small.onnx, ..."
DEPENDS="$(vsql -X -A -t -v ON_ERROR_STOP=1 -c "SELECT dependencies FROM user_libraries WHERE schema_name = 'vai' AND lib_name = 'vai_lib'")"
MODELS="$(tr ',' '\n' <<< "$DEPENDS" | sed -n 's/^ *\(.*\)\.model *$/\1/p')"
[ -n "$MODELS" ] || { echo "install_concepts.sh: the library is not installed. Run make deploy first" >&2; exit 1; }
MODEL="${1:-$MODELS}"
if ! grep -qxF -- "$MODEL" <<< "$MODELS" || [ "$(wc -l <<< "$MODEL")" -ne 1 ]; then
    echo "install_concepts.sh: name one of the installed models:" $MODELS >&2; exit 2
fi

vsql -X -q -v "model='$MODEL'" -f sql/concepts.sql
vsql -X -A -t -v ON_ERROR_STOP=1 -c "SELECT 'Installed: ' || COUNT(*) || ' concept rules for the model $MODEL in vai.concept_rules' FROM vai.concept_rules WHERE model = '$MODEL'"
