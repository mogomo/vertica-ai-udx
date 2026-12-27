#!/bin/bash
# usage: tput.sh <out> ; each line under the exclusive CPU lock
. lib.sh
OUT=results/$1; touch $OUT
R=dl/ort-x64/lib/libonnxruntime.so.1
run() { # label, table, rows, inner select giving a column e
  cat > tmp/t.sql <<S
\timing
select vai_spike.pinfo(1 using parameters note='reset');
select count(*) from ($4) x where e is not null;
select regexp_substr(vai_spike.pinfo(1),'models.*');
S
  local l0=$(cut -d' ' -f1 /proc/loadavg)
  local o=$(vsql -X -U dbadmin -A -t -f tmp/t.sql 2>&1)
  local ms=$(echo "$o" | grep Time | sed -n 2p | sed -E 's/.*First fetch \([0-9]+ rows?\): ([0-9.,]+) ms.*/\1/' | tr -d ,)
  local info=$(echo "$o" | grep -E 'models=|ERROR' | tr '\n' ' ')
  echo "$1 | rows=$3 | ms=$ms | texts/s=$(python3 -c "print(round($3/($ms/1000)))" 2>/dev/null) | load_before=$l0 | $info" | tee -a $OUT
}
U() { echo "select vai_spike.emb(ids using parameters model='$1' $3) e from vai_spike.$2"; }
T() { echo "select vai_spike.$4(id, ids using parameters model='$1' $3) over($5) as (i, e) from vai_spike.$2"; }
q "create table if not exists vai_spike.t20k as select * from vai_spike.t100k where id < 20000 order by id segmented by hash(id) all nodes" >/dev/null
run "UDSF int8 intra1"                 t100k 100000 "$(U $Q8 t100k "")"
run "UDSF int8 intra8"                 t100k 100000 "$(U $Q8 t100k ", intra=8")"
run "UDSF int8 intra16"                t100k 100000 "$(U $Q8 t100k ", intra=16, batch=128")"
