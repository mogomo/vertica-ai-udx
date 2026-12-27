#!/bin/bash
# start a statement, interrupt it after 6 s, report how long until the client has the error and what happens to the process
. lib.sh
L=vaicancel$$
cat > tmp/c$$.sql <<S
\timing
select vai_spike.pinfo(1 using parameters note='reset');
$(echo "$2" | sed "s/^select/select \/*+LABEL($L)*\//");
\! echo "client free at \$(date +%s.%N)"
select 'after: ' || regexp_substr(vai_spike.pinfo(1),'^pid=\d+ models=\d');
S
vsql -X -U dbadmin -A -t -f tmp/c$$.sql > tmp/c$$.out 2>&1 & 
sleep 6
S=$(q "select session_id from sessions where current_statement ilike '%$L%' and current_statement not ilike '%sessions%'"); N=$(q "select statement_id from sessions where session_id='$S'")
T0=$(date +%s.%N); q "select interrupt_statement('$S',$N)" >/dev/null
wait %1; E=$(grep "client free" tmp/c$$.out | awk '{print $4}')
echo "$1: error after $(python3 -c "print(round($E-$T0,2))") s; $(grep -E '^pid|after|ERROR' tmp/c$$.out | tr '\n' ' ' | cut -c1-420)"; rm tmp/c$$.*
