// Turns the files of a model into the form that the library uses:
//   prepare_model RUNTIME MODEL.onnx tokenizer.json OUT/NAME
// writes OUT/NAME.onnx, OUT/NAME.onnx.data and OUT/NAME.tok.
//   prepare_model tokenizer.json OUT/NAME
// writes only OUT/NAME.tok. Used by scripts/get_models.sh.
#include "onnx_session.h"
#include "tokenizer.h"

#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 5 && argc != 3) {
    std::fprintf(stderr, "usage: prepare_model [RUNTIME MODEL.onnx] tokenizer.json OUT/NAME\n");
    return 2;
  }
  try {
    const std::string out = argv[argc - 1], tokenizer = argv[argc - 2];
    std::ifstream in(tokenizer, std::ios::binary);
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!in || json.empty()) throw std::runtime_error("cannot read " + tokenizer);
    std::string compiled, error;
    if (!vai::Tokenizer::Compile(json.data(), json.size(), &compiled, &error)) throw std::runtime_error(error);
    std::ofstream file(out + ".tok", std::ios::binary);
    file.write(compiled.data(), static_cast<std::streamsize>(compiled.size()));
    file.close();
    if (!file) throw std::runtime_error("cannot write " + out + ".tok");
    if (argc == 5) vai::OnnxSession::SplitWeights(argv[1], argv[2], out + ".onnx");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "prepare_model: %s\n", e.what());
    return 1;
  }
}
