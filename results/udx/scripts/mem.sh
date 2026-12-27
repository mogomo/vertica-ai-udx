#!/bin/bash
# memory of the UDx process after one embedding statement over 1,000 rows; $1 = label, $2 = params, $3 = other text
. lib.sh
cat > tmp/m$$.sql <<S
select count(*) from (select vai_spike.embt(id, ids using parameters $2) over(partition best) as (i,e) from vai_spike.t100k where id < 1000) x where e is not null;
select regexp_replace(vai_spike.pinfo(1),'objects.*rows=\d+ ','');
select vai_spike.pinfo(1 using parameters note='reset');
\! sleep ${3:-0}
select regexp_replace(vai_spike.pinfo(1),'objects.*rows=\d+ ','');
S
echo "$1: $(vsql -X -U dbadmin -A -t -f tmp/m$$.sql | grep models= | tail -1)"; rm tmp/m$$.sql
