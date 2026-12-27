-- Installs the library and its functions. Run by scripts/deploy.sh, which sets two vsql variables:
--   libfile   quoted path of libvai.so on the node of the session
--   depends   quoted paths of ONNX Runtime and the model files, separated by :
-- Safe to run again, also to change the models.
--
-- All functions are FENCED: they load a large foreign library, and a crash must not stop the database.
--
-- Other users need these rights:
--   GRANT USAGE ON SCHEMA vai TO ...;
--   GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA vai TO ...;
\set ON_ERROR_STOP on

CREATE SCHEMA IF NOT EXISTS vai;
CREATE OR REPLACE LIBRARY vai.vai_lib AS :libfile DEPENDS :depends LANGUAGE 'C++';

CREATE OR REPLACE FUNCTION vai.embed AS LANGUAGE 'C++' NAME 'EmbedFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE FUNCTION vai.embed AS LANGUAGE 'C++' NAME 'EmbedLongFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai.embed_rows AS LANGUAGE 'C++' NAME 'EmbedRowsFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai.learn AS LANGUAGE 'C++' NAME 'LearnFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai.learn AS LANGUAGE 'C++' NAME 'LearnCategoriesFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE FUNCTION vai.predict AS LANGUAGE 'C++' NAME 'PredictFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE FUNCTION vai.matches AS LANGUAGE 'C++' NAME 'MatchesFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE FUNCTION vai.category AS LANGUAGE 'C++' NAME 'CategoryFactory' LIBRARY vai.vai_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai.suggest AS LANGUAGE 'C++' NAME 'SuggestFactory' LIBRARY vai.vai_lib FENCED;
