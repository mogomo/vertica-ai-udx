-- Installs the optional library with vai.rerank. Run by scripts/deploy.sh --rerank, which sets libfile and depends as
-- for install.sql. Safe to run again. It does not need the main library.
--
-- Each node stores the files twice, about 0.6 GB.
\set ON_ERROR_STOP on

CREATE SCHEMA IF NOT EXISTS vai;
CREATE OR REPLACE LIBRARY vai.vai_rerank_lib AS :libfile DEPENDS :depends LANGUAGE 'C++';

CREATE OR REPLACE TRANSFORM FUNCTION vai.rerank AS LANGUAGE 'C++' NAME 'RerankFactory' LIBRARY vai.vai_rerank_lib FENCED;
