-- Installs the optional library with vai.classify. Run by scripts/deploy.sh --classify, which sets libfile and depends as
-- for install.sql. Safe to run again. It does not need the main library.
--
-- Each node stores the files twice, about 2.3 GB.
\set ON_ERROR_STOP on

CREATE SCHEMA IF NOT EXISTS vai;
CREATE OR REPLACE LIBRARY vai.vai_classify_lib AS :libfile DEPENDS :depends LANGUAGE 'C++';

CREATE OR REPLACE TRANSFORM FUNCTION vai.classify AS LANGUAGE 'C++' NAME 'ClassifyFactory' LIBRARY vai.vai_classify_lib FENCED;
