-- Removes only vai.classify and its library with the model files. The schema vai stays, for the main library.
-- uninstall.sql removes everything.
\set ON_ERROR_STOP on

DROP TRANSFORM FUNCTION IF EXISTS vai.classify();
DROP LIBRARY IF EXISTS vai.vai_classify_lib;
