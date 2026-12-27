# Spike only. ORT_HOME: an unpacked onnxruntime-linux-*.tgz release (headers; the library is loaded at run time).
SDK_HOME ?= /opt/vertica/sdk
ORT_HOME ?= third_party/onnxruntime
TOK      ?= ../../tokenizer
TOK_SRC  := $(TOK)/tokenizer.cpp $(TOK)/compile.cpp $(TOK)/json.cpp $(TOK)/unicode.cpp
CXX      ?= g++
FLAGS := -std=c++17 -O3 -Wall -pthread -DNDEBUG -fPIC -I $(ORT_HOME)/include -I $(TOK) -I $(SDK_HOME)/include -Wno-unused-value -D_GLIBCXX_USE_CXX11_ABI=1

build/vai_spike.so: spike_udx.cpp ort_engine.cpp ort_engine.h Makefile
	@mkdir -p build
	$(CXX) $(FLAGS) -shared -fno-plt -o $@ spike_udx.cpp ort_engine.cpp $(TOK_SRC) $(SDK_HOME)/include/Vertica.cpp -ldl -Wl,-Bsymbolic -Wl,--no-undefined

clean:
	rm -rf build

build/bench_cli: bench_cli.cpp ort_engine.cpp ort_engine.h
	$(CXX) $(FLAGS) -o $@ bench_cli.cpp ort_engine.cpp -ldl
