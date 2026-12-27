// The description of an embedding model: a small text file next to the model files.
//
// NAME.model   the description
// NAME.onnx    the model, NAME.onnx.data its weights
// NAME.tok     the compiled tokenizer
//
// Everything that differs between models is in the description, so another model means other files, not
// other code. models/e5-small.model explains the keys.
#pragma once

#include <cstddef>
#include <string>

namespace vai {

struct ModelInfo {
  std::string name;            // file name without .model
  std::string onnx;            // path of NAME.onnx
  std::string tokenizer;       // path of NAME.tok
  int dimensions = 0;
  int max_tokens = 0;          // special tokens included
  enum Pooling { kMean, kCls } pooling = kMean;
  bool normalize = false;      // scale the vector to length 1
  std::string prefix;          // put before every text
  std::string pad_token;
  int batch = 1;               // texts in one call of the model
  int memory_mb = 0;           // working memory of one function instance, declared to Vertica
};

// Throws std::runtime_error with the file name and the reason.
ModelInfo ReadModelInfo(const std::string& path);

}  // namespace vai
