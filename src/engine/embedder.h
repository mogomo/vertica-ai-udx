// Text to vector. No Vertica headers here.
//
// Embedder: a loaded model with its tokenizer, one per process, used by all threads.
// TextBatch: the working memory of one thread.
#pragma once

#include "model_info.h"
#include "onnx_model.h"
#include "text_limit.h"
#include "tokenizer.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vai {

class Embedder {
 public:
  // The model of a description file. The first call loads it, other threads wait; later calls return the
  // same object. After a failed load the next call tries again. Throws std::runtime_error.
  static std::shared_ptr<const Embedder> Get(const std::string& runtime, const std::string& model_file);

  Embedder(const std::string& runtime, const std::string& model_file);

  const ModelInfo& info() const { return info_; }

 private:
  friend class TextBatch;
  ModelInfo info_;
  std::unique_ptr<const Tokenizer> tokenizer_;
  int64_t pad_id_ = 0;
  OnnxModel model_;
};

class TextBatch {
 public:
  // max_tokens: 0 for the limit of the model, or a smaller number.
  TextBatch(std::shared_ptr<const Embedder> embedder, int max_tokens);

  // How many texts to collect before Run: enough to put texts of similar length together.
  size_t good_size() const { return batch_ == 1 ? 1 : batch_ * 16; }

  void Clear();
  // Bytes that are not valid UTF-8 count as U+FFFD. Texts that are too long are cut.
  void Add(const char* text, size_t size);
  size_t size() const { return begin_.size() - 1; }

  // Embeds all added texts. Asks stopped() before each call of the model; returns false if it said true.
  bool Run(const std::function<bool()>& stopped);
  // Stops a running Run from another thread.
  void Stop() { canceler_->Cancel(); }

  // The vector of text i after Run.
  const float* vector(size_t i) const { return &vectors_[i * dimensions()]; }
  size_t dimensions() const { return static_cast<size_t>(embedder_->info().dimensions); }

 private:
  size_t length(size_t i) const { return begin_[i + 1] - begin_[i]; }
  void Pool(const float* tokens, size_t count, float* out) const;

  std::shared_ptr<const Embedder> embedder_;
  std::unique_ptr<OnnxModel::Canceler> canceler_;
  OrtHandle<OrtValue> result_;
  size_t batch_, max_tokens_;
  std::string text_;
  Encoding encoding_;
  std::vector<int64_t> ids_, cells_, mask_;
  std::vector<size_t> begin_{0}, order_;
  std::vector<float> vectors_;
};

}  // namespace vai
