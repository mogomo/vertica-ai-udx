#include "embedder.h"

#include "loading.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vai {

Embedder::Embedder(const std::string& runtime, const std::string& model_file)
    : info_(ReadModelInfo(model_file)), tokenizer_(LoadTokenizer(info_.tokenizer)), model_(runtime, info_.onnx) {
  if (model_.dimensions() != info_.dimensions)
    throw std::runtime_error("the model " + info_.name + " has " + std::to_string(model_.dimensions()) + " dimensions, its description says " +
                             std::to_string(info_.dimensions));
  pad_id_ = tokenizer_->TokenId(info_.pad_token);
  if (pad_id_ < 0) throw std::runtime_error("the tokenizer of the model " + info_.name + " has no token " + info_.pad_token);
}

std::shared_ptr<const Embedder> Embedder::Get(const std::string& runtime, const std::string& model_file) {
  return LoadOnce<Embedder>(model_file, [](bool) {}, [&] { return std::make_shared<const Embedder>(runtime, model_file); });
}

TextBatch::TextBatch(std::shared_ptr<const Embedder> embedder, int max_tokens)
    : embedder_(std::move(embedder)), canceler_(embedder_->model_.NewCanceler()), result_(embedder_->model_.NewResult()),
      batch_(static_cast<size_t>(embedder_->info().batch)) {
  const int most = embedder_->info().max_tokens;
  if (max_tokens < 0 || max_tokens > most)
    throw std::runtime_error("max_tokens must be from 1 to " + std::to_string(most) + " for the model " + embedder_->info().name);
  max_tokens_ = static_cast<size_t>(max_tokens ? max_tokens : most);
}

void TextBatch::Clear() {
  ids_.clear();
  begin_.assign(1, 0);
}

void TextBatch::Add(const char* text, size_t size) {
  const std::string& prefix = embedder_->info().prefix;
  size = LimitText(text, size);
  if (!prefix.empty()) {
    text_.assign(prefix).append(text, size);
    text = text_.data();
    size = text_.size();
  }
  std::string error;
  if (!embedder_->tokenizer_->Encode(text, size, max_tokens_, true, &encoding_, &error)) throw std::runtime_error(error);
  if (encoding_.ids.empty()) throw std::runtime_error("the tokenizer gave no tokens");
  ids_.insert(ids_.end(), encoding_.ids.begin(), encoding_.ids.end());
  begin_.push_back(ids_.size());
}

bool TextBatch::Run(const std::function<bool()>& stopped) {
  const size_t n = size(), dims = dimensions();
  vectors_.resize(n * dims);
  order_.resize(n);
  std::iota(order_.begin(), order_.end(), size_t{0});
  std::stable_sort(order_.begin(), order_.end(), [this](size_t a, size_t b) { return length(a) < length(b); });
  for (size_t first = 0; first < n; first += batch_) {
    if (stopped()) return false;
    const size_t rows = std::min(batch_, n - first);
    const size_t width = length(order_[first + rows - 1]);
    cells_.assign(rows * width, embedder_->pad_id_);
    mask_.assign(rows * width, 0);
    for (size_t r = 0; r < rows; r++) {
      const size_t i = order_[first + r];
      std::copy_n(&ids_[begin_[i]], length(i), &cells_[r * width]);
      std::fill_n(&mask_[r * width], length(i), 1);
    }
    const float* tokens;
    try {
      tokens = embedder_->model_.Run(cells_, mask_, rows, width, *canceler_, &result_);
    } catch (const std::exception&) {
      if (stopped()) return false;  // ended by Stop
      throw;
    }
    for (size_t r = 0; r < rows; r++) {
      const size_t i = order_[first + r];
      Pool(tokens + r * width * dims, length(i), &vectors_[i * dims]);
    }
  }
  return true;
}

void TextBatch::Pool(const float* tokens, size_t count, float* out) const {
  const size_t dims = dimensions();
  std::copy_n(tokens, dims, out);  // cls: the first token
  if (embedder_->info().pooling == ModelInfo::kMean) {
    for (size_t t = 1; t < count; t++)
      for (size_t k = 0; k < dims; k++) out[k] += tokens[t * dims + k];
    const float scale = 1.0f / static_cast<float>(count);
    for (size_t k = 0; k < dims; k++) out[k] *= scale;
  }
  if (embedder_->info().normalize) {
    double sum = 0;
    for (size_t k = 0; k < dims; k++) sum += static_cast<double>(out[k]) * out[k];
    if (sum > 0) {
      const float scale = static_cast<float>(1.0 / std::sqrt(sum));
      for (size_t k = 0; k < dims; k++) out[k] *= scale;
    }
  }
}

}  // namespace vai
