#!/bin/bash
# final small set, one lock hold
. lib.sh; ms() { grep Time | sed -E 's/.*First fetch \([0-9]+ rows?\): ([0-9.,]+) ms.*/\1/' | tr -d , | tr '\n' ' '; }
q "create table if not exists vai_spike.vecs(id int, v array[float,384]) order by id segmented by hash(id) all nodes" >/dev/null
cat > tmp/f1.sql <<S
\timing
insert into vai_spike.vecs select vai_spike.embtextt(id, body) over(partition best) from vai_spike.txt where id < 20000;
select regexp_substr(vai_spike.pinfo(1),'models.*');
S
echo "text UDTF best int8 external batch32, 20000 texts, with INSERT:"; vsql -X -U dbadmin -A -t -f tmp/f1.sql 2>&1 | tail -4
q "truncate table vai_spike.vecs" >/dev/null; sed -i 's/embtextt(id, body)/embtextt(id, body using parameters batch=1, arena=0)/' tmp/f1.sql
echo "same, batch 1, arena off:"; vsql -X -U dbadmin -A -t -f tmp/f1.sql 2>&1 | tail -4
for m in "$FP" "$Q8" ext_q8/model.onnx; do cat > tmp/f2.sql <<S
\timing
select 1;
select length(vai_spike.pinfo(1 using parameters note='env'));
select vai_spike.embtext('The printer does not work after the update.' using parameters model='$m') is null;
select vai_spike.embtext('I want to cancel my contract today.' using parameters model='$m') is null;
select vai_spike.embtext('Where is my parcel? It is late again.' using parameters model='$m') is null;
select vai_spike.embtext('The invoice is wrong, please correct it.' using parameters model='$m') is null;
S
for n in 1 2 3; do echo "latency ms [select 1, first UDx call, first embed, embed, embed, embed] ${m##*/udx/}: $(vsql -X -U dbadmin -A -t -f tmp/f2.sql 2>&1 | ms)"; done; done
cat > tmp/f3.sql <<S
\timing
select count(*) from vai_spike.v100k where v[0] > 0;
select count(*) from vai_spike.v100k where v[0] > 0;
select count(*) from vai_spike.v100k where vai_spike.score(v, (select rule from vai_spike.rules where name='r200')) > 0.5;
select count(*) from vai_spike.v100k where vai_spike.score(v, (select rule from vai_spike.rules where name='r200')) > 0.5;
select count(*) from vai_spike.v100k where dot_product(v, (select w from vai_spike.rules_arr where name='r200')) + (select bias from vai_spike.rules_arr where name='r200') > 0;
select count(*) from vai_spike.v100k where dot_product(v, (select w from vai_spike.rules_arr where name='r200')) + (select bias from vai_spike.rules_arr where name='r200') > 0;
S
echo "scoring 100k vectors ms [scan, scan, score, score, dot_product, dot_product]: $(vsql -X -U dbadmin -A -t -f tmp/f3.sql 2>&1 | ms)"
echo DONE
