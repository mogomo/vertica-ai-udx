// Chooses one of several named categories for a text, with the GLiNER2 model. No Vertica headers here.
//
// Classifier: the loaded model with its tokenizer, one per process, used by all threads.
// Classification: the categories of a query and the working memory of one thread.
#pragma once

#include "classify_input.h"
#include "onnx_session.h"
#include "tokenizer.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vai {

// Measured, see docs/design.md: the loaded model, for each process.
constexpr size_t kClassifierMb = 500;
// For the whole input: categories and text.
constexpr size_t kDefaultClassifyTokens = 512;
constexpr size_t kMaxClassifyTokens = 1024;
// What must be left for the text.
constexpr size_t kMinTextTokens = 32;

// The working memory of one thread. It grows with the square of the tokens.
size_t ClassifyWorkMb(size_t max_tokens);

// Cuts "refund|delivery problem" at the | and removes spaces around the names. Throws std::runtime_error for
// fewer than two names, and for empty or equal ones.
std::vector<std::string> ParseCategories(const std::string& list);

class Classifier {
 public:
  struct Files {
    std::string runtime, onnx, tokenizer;
  };
  // Loads the model at the first call, see LoadOnce. Throws std::runtime_error; so do the functions below. It refuses
  // if the host would have less than keep_free_mb of available memory afterwards, with one thread at work.
  static std::shared_ptr<const Classifier> Get(const Files& files, size_t max_tokens, size_t keep_free_mb = 1024);

  explicit Classifier(const Files& files);

 private:
  friend class Classification;
  std::unique_ptr<const Tokenizer> tokenizer_;
  ClassifyInputBuilder builder_;
  OnnxSession session_;
};

class Classification {
 public:
  // max_tokens: from 1 to kMaxClassifyTokens
  Classification(std::shared_ptr<const Classifier> classifier, std::vector<std::string> categories, size_t max_tokens);
  ~Classification();

  // Finds the category of a text. Texts that are too long are cut, the categories never. Returns false if
  // stopped() said true.
  bool Run(const char* text, size_t size, const std::function<bool()>& stopped);
  // Stops a running Run from another thread.
  void Stop() { canceler_->Cancel(); }

  // After Run. The probability is the share of the category in the softmax over all categories.
  const std::string& category() const { return categories_[best_]; }
  double probability() const { return probability_; }
  const std::vector<int64_t>& ids() const { return input_.ids; }
  const std::vector<float>& scores() const { return scores_; }

 private:
  std::shared_ptr<const Classifier> classifier_;
  std::vector<std::string> categories_;
  size_t max_tokens_;
  std::unique_ptr<OnnxSession::Canceler> canceler_;
  OrtHandle<OrtValue> result_;
  ClassifyInput prefix_, input_;
  std::vector<float> scores_;
  size_t best_ = 0;
  double probability_ = 0;
};

}  // namespace vai
