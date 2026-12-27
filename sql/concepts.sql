-- Learns the ready-made concepts of pack/ and keeps them in vai.concept_rules. Run by scripts/install_concepts.sh
-- in the top folder of the project, which sets one vsql variable:
--   model     quoted name of an installed model
-- Safe to run again: it replaces the rules with the same concept and the same model, and nothing else in the table.
--
-- Other users need: GRANT USAGE ON SCHEMA vai TO ...; GRANT SELECT ON vai.concept_rules TO ...;
\set ON_ERROR_STOP on
\o /dev/null

-- Temporary tables: they end with the session, also after an error.
CREATE LOCAL TEMPORARY TABLE vai_pack (
    "type" VARCHAR(20), concept VARCHAR(100), version VARCHAR(20), label VARCHAR(10), "text" VARCHAR(4000)
) ON COMMIT PRESERVE ROWS;
COPY vai_pack FROM LOCAL 'pack/concepts/*.jsonl' PARSER FJSONPARSER(record_terminator = E'\n', suppress_warnings = 'true') ABORT ON ERROR;

-- Many texts are in several concepts. Each one is embedded once.
CREATE LOCAL TEMPORARY TABLE vai_pack_vec ON COMMIT PRESERVE ROWS AS
    SELECT vai.embed_rows("text", "text" USING PARAMETERS model = :model) OVER (PARTITION BEST)
    FROM (SELECT DISTINCT "text" FROM vai_pack WHERE "type" = 'example') t;

CREATE LOCAL TEMPORARY TABLE vai_pack_rules ON COMMIT PRESERVE ROWS AS
    SELECT concept, vai.learn(vec, label = 'positive' USING PARAMETERS model = :model) OVER (PARTITION BY concept)
    FROM (SELECT p.concept, p.label, v.vec FROM vai_pack p JOIN vai_pack_vec v ON v.id = p."text" WHERE p."type" = 'example') e;

CREATE TABLE IF NOT EXISTS vai.concept_rules (
    concept VARCHAR(100) NOT NULL,
    version VARCHAR(20) NOT NULL,
    model   VARCHAR(128) NOT NULL,
    rule    VARCHAR(65000) NOT NULL
) UNSEGMENTED ALL NODES;

-- One transaction: other sessions see the old rules until COMMIT.
DELETE FROM vai.concept_rules WHERE model = :model AND concept IN (SELECT r.concept FROM vai_pack_rules r);
INSERT INTO vai.concept_rules
    SELECT r.concept, p.version, :model, r.rule FROM vai_pack_rules r JOIN vai_pack p ON p.concept = r.concept AND p."type" = 'concept';
COMMIT;
