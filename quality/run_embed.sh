#!/bin/bash
# All embeddings, one restartable call per model. Marker: ALLDONE or FAILED in the last line of the log.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true THREADS=${THREADS:-16}
for m in minilm potion; do
  bash piece.sh $PY embed.py $m questions negation concepts banking clinc abcd massive_en massive_he cfpb || { echo FAILED $m; exit 1; }
done
echo ALLDONE
