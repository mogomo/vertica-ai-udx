\! uptime
select count(vai.matches(vec, rule)) from (select vec from vai_e2e.t limit 10) x cross join (select rule from vai_e2e.rules where seed = 1) r;
\timing
\echo learn, 200 examples (94 positive)
select examples from (select vai.learn(vec, label) over () from vai_e2e.marks join vai_e2e.t using (id) where seed = 1) x;
\echo learn, 1,000 examples
select examples, positives from (select vai.learn(vec, truth) over () from vai_e2e.thousand) x;
\echo matches, 100,000 vectors, rule from a table
select count(*) from vai_e2e.big where vai.matches(vec, (select rule from vai_e2e.rules where seed = 1));
\echo plain read of the same vectors
select count(*) from vai_e2e.big where vec[0] > 100;
\echo suggest over 100,000 rows with predict
select count(*) from (select vai.suggest(id, p) over () from (select id, vai.predict(vec, (select rule from vai_e2e.rules where seed = 1)) as p from vai_e2e.big) x) y;
\timing
\! uptime
