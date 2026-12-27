export PATH=$PATH:/opt/vertica/bin; cd "${VAI_WORK:-.}"
MD=paraphrase-multilingual-MiniLM-L12-v2/onnx; FP=$MD/model.onnx; Q8=$MD/model_qint8_avx512_vnni.onnx
q() { vsql -X -U dbadmin -A -t -c "$1"; }
par() { cat > tmp/w.sql <<S
select vai_spike.pinfo(1 using parameters note='reset');
$1;
select regexp_substr(vai_spike.pinfo(1),'objects_ever.* rows=\d+');
S
echo "-- $1"; vsql -X -U dbadmin -A -t -f tmp/w.sql | grep -E "objects|ERROR"; }
