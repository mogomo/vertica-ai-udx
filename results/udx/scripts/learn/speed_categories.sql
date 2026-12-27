\! uptime
create table vai_cat.yn as select rule from (select vai.learn(vec, category = 'charged twice') over () from vai_cat.t where ds = 'banking' and not test) x;
create table vai_cat.big as select vec from vai_cat.t cross join (select id as n from vai_cat.t limit 250) x where ds = 'banking';
select 'rows', count(*) from vai_cat.big;
select count(vai.category(vec, rule)) from (select vec from vai_cat.t limit 10) x cross join (select rule from vai_cat.rules where ds = 'banking') r;
\timing
\echo learn, 10 categories x 20 examples
select examples, categories from (select vai.learn(vec, category) over () from vai_cat.t where ds = 'banking' and not test) x;
\echo category on 100,000 vectors, 10 categories, rule from a table
select count(*) from vai_cat.big where vai.category(vec, (select rule from vai_cat.rules where ds = 'banking')) = 'charged twice';
\echo matches on the same vectors
select count(*) from vai_cat.big where vai.matches(vec, (select rule from vai_cat.yn));
\timing
\! uptime
