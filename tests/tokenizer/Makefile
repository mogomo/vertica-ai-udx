# Builds and tests the tokenizer with plain g++. No network and no Vertica SDK needed.
#   make         the command line tool (also compiles tokenizer.json files)
#   make test    unit tests, normal and with the address and undefined behaviour sanitizers
CXX ?= g++
SRC := ../../src/tokenizer
OUT ?= build
WARN := -Wall -Wextra -Wconversion -Wno-sign-conversion
FLAGS := -std=c++17 $(WARN) -I$(SRC) -pthread
FILES := $(addprefix $(SRC)/,tokenizer.cpp compile.cpp json.cpp unicode.cpp)
DEPS := $(FILES) $(wildcard $(SRC)/*.h $(SRC)/*.inc)

all: $(OUT)/tok_cli

$(OUT)/tok_cli: tok_cli.cpp $(DEPS)
	@mkdir -p $(OUT)
	$(CXX) $(FLAGS) -O2 tok_cli.cpp $(FILES) -o $@

$(OUT)/unit_test: unit_test.cpp $(DEPS)
	@mkdir -p $(OUT)
	$(CXX) $(FLAGS) -O2 unit_test.cpp $(FILES) -o $@

$(OUT)/unit_test_san: unit_test.cpp $(DEPS)
	@mkdir -p $(OUT)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  -DVAI_TOKENIZER_CHUNK=1 unit_test.cpp $(FILES) -o $@

test: $(OUT)/unit_test $(OUT)/unit_test_san
	$(OUT)/unit_test $(OUT)
	$(OUT)/unit_test_san $(OUT)

clean:
	rm -rf $(OUT)

.PHONY: all test clean
