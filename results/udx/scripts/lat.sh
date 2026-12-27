#!/bin/bash
. lib.sh
for m in "$FP" "$Q8" ext_q8/model.onnx; do { echo '\timing'; echo "select 1;"; echo "select length(vai_spike.pinfo(1 using parameters note='env'));"
for t in 'The printer does not work after the update.' 'I want to cancel my contract today.' 'Where is my parcel? It is late again.' 'The invoice is wrong, please correct it.'; do echo "select vai_spike.embtext('$t'::varchar using parameters model='$m') is null;"; done; } > tmp/f2.sql
for n in 1 2 3; do echo "latency ms [select 1, first UDx call, first embed, embed, embed, embed] ${m##*/udx/}: $(vsql -X -U dbadmin -A -t -f tmp/f2.sql 2>&1 | grep -E 'Time|ERROR' | sed -E 's/.*First fetch \([0-9]+ rows?\): ([0-9.,]+) ms.*/\1/' | tr '\n' ' ')"; done; done; echo DONE
