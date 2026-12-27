// An embedding model: tokens in, one vector per token out.
#pragma once

#include "onnx_session.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai {

class OnnxModel {
 public:
  using Canceler = OnnxSession::Canceler;

  // Throws std::runtime_error; so do the methods.
  OnnxModel(const std::string& runtime, const std::string& path);

  std::unique_ptr<Canceler> NewCanceler() const { return session_.NewCanceler(); }
  OrtHandle<OrtValue> NewResult() const { return session_.NewResult(); }

  // Length of the vector per token.
  int dimensions() const { return dimensions_; }

  // ids, mask: rows x width. The result has rows x width x dimensions() floats and lives until the next
  // call with the same handle. Any number of threads may call Run at the same time.
  const float* Run(const std::vector<int64_t>& ids, const std::vector<int64_t>& mask, size_t rows, size_t width, const Canceler& canceler,
                   OrtHandle<OrtValue>* result) const;

 private:
  OnnxSession session_;
  int dimensions_ = 0;
};

}  // namespace vai
