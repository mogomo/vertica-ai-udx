#!/bin/bash
# Test A: the runs that decide the design. Run in the work folder with bench/ tok/ build/ variants/ out/.
L=../cpu.lock
python bench/speed_matrix.py final ../models variants tok build $L out/speed_final.jsonl || echo FAILED final
python bench/static_tok.py ../models tok build $L out/static_tok.jsonl || echo FAILED static
python bench/gli_bench.py ../models tok $L out/gli.jsonl || echo FAILED gli
echo ALLDONE
