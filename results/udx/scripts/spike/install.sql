-- Spike only. vsql -v libfile="'/path/vai_spike.so'" -v depends="'/path/libonnxruntime.so.1'" -f install.sql
CREATE SCHEMA IF NOT EXISTS vai_spike;
CREATE OR REPLACE LIBRARY vai_spike.vai_spike_lib AS :libfile DEPENDS :depends;
CREATE OR REPLACE FUNCTION vai_spike.emb     AS LANGUAGE 'C++' NAME 'EmbFactory'     LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.embtext AS LANGUAGE 'C++' NAME 'EmbTextFactory' LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.probe   AS LANGUAGE 'C++' NAME 'ProbeFactory'   LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.probei  AS LANGUAGE 'C++' NAME 'ProbeIFactory'  LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.pinfo   AS LANGUAGE 'C++' NAME 'PInfoFactory'   LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.score   AS LANGUAGE 'C++' NAME 'ScoreFactory'   LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE FUNCTION vai_spike.makevec AS LANGUAGE 'C++' NAME 'MakeVecFactory' LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai_spike.embt   AS LANGUAGE 'C++' NAME 'EmbTFactory'   LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai_spike.embx   AS LANGUAGE 'C++' NAME 'EmbXFactory'   LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai_spike.probet AS LANGUAGE 'C++' NAME 'ProbeTFactory' LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai_spike.learn  AS LANGUAGE 'C++' NAME 'LearnFactory'  LIBRARY vai_spike.vai_spike_lib FENCED;
CREATE OR REPLACE TRANSFORM FUNCTION vai_spike.embtextt AS LANGUAGE 'C++' NAME 'EmbTextTFactory' LIBRARY vai_spike.vai_spike_lib FENCED;
