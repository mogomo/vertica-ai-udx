#!/bin/bash
# Test B, all steps in order, each one restartable. $PY, VAI_Q, VAI_MODELS, VAI_PACK, VAI_LOCKS must be set.
# Marker: ALLDONE or FAILED <step>. Finished steps leave a file in out/ok and are skipped.
# Between learn_main and the scoring, the answers of the judge are imported with import_judge.py.
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore THREADS=${THREADS:-16}; mkdir -p "$VAI_Q/out/ok"
step() { n=$1; shift; [ -e "$VAI_Q/out/ok/$n" ] && return; echo "== $n $(date +%T)"; "$@" || { echo "FAILED $n"; exit 1; }; touch "$VAI_Q/out/ok/$n"; }
P="bash piece.sh $PY"; one="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
step embed bash run_embed.sh
step learn_dev $one $P learn.py dev
step pick $PY pick_dev.py
step learn_main $one $P learn.py main
step learn_negation $one $P learn.py negation
step matches $one $P learn.py matches
step sizes_minilm $one $P learn.py sizes minilm
step embed_parts $P embed_parts.py abcd cfpb
step cut_cfpb $PY cut_cfpb.py
step embed_granite $P embed.py granite questions banking clinc abcd cfpb10k
step longdev $one $P learn.py longdev
step pick_long $PY pick_long.py
if grep -q '"model": "granite"' frozen_long.json; then step embed_granite_full $P embed.py granite cfpb; fi
step confirm $one $P learn.py confirm
step definitions $PY prep_concepts.py "$VAI_PACK"
step embed_definitions $P embed.py minilm definitions
step warm $one $P warm.py
step embed_int8 $one $P embed_int8.py questions banking abcd
step int8 $one $P learn.py int8
for m in gliner2 gliner25 gliclass; do step zs_dev_$m $P zeroshot.py $m dev; done
step pick_zeroshot $PY pick_dev.py
for m in gliner2 gliner25 gliclass; do step zs_main_$m $P zeroshot.py $m main; step zs_negation_$m $P zeroshot.py $m negation; done
for m in gliner2 gliner25; do step extract_$m $P zeroshot.py $m extract; done
echo ALLDONE
