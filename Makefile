# vertica-ai-udx
#
#   scripts/get_models.sh     first: ONNX Runtime and the default model
#   make                      build/libvai.so
#   make test                 tests without Vertica: tokenizer and engine
#   make deploy [MODELS=...]  install in the database (default model: e5-small)
#   make test_sql             tests in the database, after make deploy
#   make undeploy             remove everything from the database
#   make clean
#
# Optional, a library of its own with a model of 1.1 GB: vai.classify, one of several named categories.
#   scripts/get_models.sh classify
#   make classify             build/libvai_classify.so
#   make test_classify        tests without Vertica
#   make deploy_classify, make test_sql_classify, make undeploy_classify
#
# Optional, a library of its own with a model of 270 MB: vai.rerank, a better order for search results.
#   scripts/get_models.sh rerank
#   make rerank, make test_rerank, make deploy_rerank, make test_sql_rerank, make undeploy_rerank
#
# Compiler flags follow /opt/vertica/sdk/examples/makefile. Difference: C++17.

SDK_HOME ?= /opt/vertica/sdk
CXX      ?= g++
OPT      ?= -O3
MODELS   ?= e5-small

ORT  := third_party/onnxruntime
TOK  := $(addprefix src/tokenizer/,tokenizer.cpp compile.cpp json.cpp unicode.cpp)
ENG  := $(wildcard src/engine/*.cpp) $(TOK)
UDX  := $(wildcard src/udx/*.cpp)
MDL  := src/engine/onnx_session.cpp src/engine/loading.cpp $(TOK)
CLS  := $(wildcard src/classify/*.cpp) $(MDL)
RNK  := $(wildcard src/rerank/*.cpp) $(MDL)
HDR  := $(wildcard src/*/*.h src/*/*.inc)

# No -march: one library must run on every node.
FLAGS := -std=c++17 -g $(OPT) -Wall -pthread -isystem $(ORT)/include -I src/engine -I src/tokenizer -I src/classify -I src/rerank -I src/udx

LIB   = $(CXX) $(FLAGS) -DNDEBUG -isystem $(SDK_HOME)/include -D_GLIBCXX_USE_CXX11_ABI=1 -shared -fPIC -fno-plt

.PHONY: all test test_sql deploy undeploy clean classify test_classify test_sql_classify deploy_classify undeploy_classify \
        rerank test_rerank test_sql_rerank deploy_rerank undeploy_rerank

all: build/libvai.so

$(ORT)/include/onnxruntime_c_api.h:
	@echo "ONNX Runtime is missing. Run scripts/get_models.sh first." >&2; exit 1

build/libvai.so: $(UDX) $(ENG) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(LIB) -o $@ $(UDX) $(ENG) $(SDK_HOME)/include/Vertica.cpp -ldl -Wl,-Bsymbolic

build/libvai_classify.so: $(wildcard src/udx_classify/*.cpp) src/udx/common.cpp $(CLS) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(LIB) -o $@ $(filter %.cpp,$^) $(SDK_HOME)/include/Vertica.cpp -ldl -Wl,-Bsymbolic

build/libvai_rerank.so: $(wildcard src/udx_rerank/*.cpp) src/udx/common.cpp $(RNK) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(LIB) -o $@ $(filter %.cpp,$^) $(SDK_HOME)/include/Vertica.cpp -ldl -Wl,-Bsymbolic

build/tools/%: tools/%.cpp $(ENG) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build/tools
	$(CXX) $(FLAGS) -o $@ $< $(ENG) -ldl

build/test_%: tests/engine/test_%.cpp tests/engine/check.h $(ENG) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(CXX) $(FLAGS) -o $@ $< $(ENG) -ldl

build/test_classify: tests/engine/test_classify.cpp tests/engine/check.h $(CLS) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(CXX) $(FLAGS) -o $@ $< $(CLS) -ldl

build/test_rerank: tests/engine/test_rerank.cpp tests/engine/check.h $(RNK) $(HDR) Makefile | $(ORT)/include/onnxruntime_c_api.h
	@mkdir -p build
	$(CXX) $(FLAGS) -o $@ $< $(RNK) -ldl

build/reference_%.txt: tests/data/reference_%.txt.gz
	@mkdir -p build
	gunzip -c $< > $@

test: build/test_engine build/test_learn build/reference_$(firstword $(MODELS)).txt
	$(MAKE) -C tests/tokenizer test
	build/test_learn tests/data/reference_learn.txt tests/data/reference_learn_categories.txt
	build/test_engine $(ORT)/lib/libonnxruntime.so.1 third_party/models build/reference_$(firstword $(MODELS)).txt

test_sql:
	tests/sql/embed.sh $(firstword $(MODELS))
	tests/sql/learn.sh $(firstword $(MODELS))

deploy: build/libvai.so
	scripts/deploy.sh $(MODELS)

undeploy:
	scripts/deploy.sh --undeploy

classify: build/libvai_classify.so

test_classify: build/test_classify build/reference_classify.txt
	build/test_classify $(ORT)/lib/libonnxruntime.so.1 third_party/classify build/reference_classify.txt

deploy_classify: build/libvai_classify.so
	scripts/deploy.sh --classify

test_sql_classify:
	tests/sql/classify.sh

undeploy_classify:
	scripts/deploy.sh --undeploy_classify

rerank: build/libvai_rerank.so

test_rerank: build/test_rerank build/reference_rerank.txt
	build/test_rerank $(ORT)/lib/libonnxruntime.so.1 third_party/rerank build/reference_rerank.txt

deploy_rerank: build/libvai_rerank.so
	scripts/deploy.sh --rerank

test_sql_rerank:
	tests/sql/rerank.sh

undeploy_rerank:
	scripts/deploy.sh --undeploy_rerank

clean:
	rm -rf build
	$(MAKE) -C tests/tokenizer clean
