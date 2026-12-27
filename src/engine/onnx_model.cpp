#include "onnx_model.h"

#include <stdexcept>

namespace vai {

OnnxModel::OnnxModel(const std::string& runtime, const std::string& path) : session_(runtime, path, true) {
  for (const std::string& name : session_.inputs())
    if (name != "input_ids" && name != "attention_mask" && name != "token_type_ids")
      throw std::runtime_error("the model " + path + " has an unknown input: " + name);
  // The first output must be (texts, tokens, dimensions): one vector per token.
  const std::vector<int64_t> shape = session_.OutputShape();
  if (shape.size() != 3 || shape[2] <= 0) throw std::runtime_error("the first output of the model " + path + " is not one vector per token");
  dimensions_ = static_cast<int>(shape[2]);
}

const float* OnnxModel::Run(const std::vector<int64_t>& ids, const std::vector<int64_t>& mask, size_t rows, size_t width, const Canceler& canceler,
                            OrtHandle<OrtValue>* result) const {
  std::vector<int64_t> types;  // all zero: one text, not a pair
  std::vector<OnnxSession::Input> inputs;
  for (const std::string& name : session_.inputs()) {
    const std::vector<int64_t>* data = name == "input_ids" ? &ids : name == "attention_mask" ? &mask : &types;
    if (data == &types) types.assign(rows * width, 0);
    inputs.push_back({name.c_str(), data, {static_cast<int64_t>(rows), static_cast<int64_t>(width)}});
  }
  return session_.Run(inputs, rows * width * static_cast<size_t>(dimensions_), canceler, result);
}

}  // namespace vai
