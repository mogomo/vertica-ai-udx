// Says how well a passage answers a query, with a reranker model. No Vertica headers here.
//
// Reranker: the loaded model with its tokenizer, one per process, used by all threads.
// Reranking: the working memory of one thread.
#pragma once

#include "onnx_session.h"
#include "tokenizer.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vai {

// Measured, see docs/design.md: the loaded model, for each process.
constexpr size_t kRerankerMb = 200;
// For query and passage together.
constexpr size_t kDefaultRerankTokens = 512;
constexpr size_t kMaxRerankTokens = 1024;
// What the query must leave for the passage.
constexpr size_t kMinPassageTokens = 32;

// The working memory of one thread.
size_t RerankWorkMb(size_t max_tokens);

class Reranker {
 public:
  struct Files {
    std::string runtime, onnx, tokenizer;
  };
  // Loads the model at the first call, see LoadOnce. Throws std::runtime_error; so do the functions below. It refuses
  // if the host would have less than keep_free_mb of available memory afterwards, with one thread at work.
  static std::shared_ptr<const Reranker> Get(const Files& files, size_t max_tokens, size_t keep_free_mb = 1024);

  explicit Reranker(const Files& files);

 private:
  friend class Reranking;
  std::unique_ptr<const Tokenizer> tokenizer_;
  OnnxSession session_;
};

class Reranking {
 public:
  // max_tokens: from 1 to kMaxRerankTokens
  Reranking(std::shared_ptr<const Reranker> reranker, size_t max_tokens);
  ~Reranking();

  // Scores one pair. A passage that is too long is cut; a query that is too long is an error. Returns false if
  // stopped() said true.
  bool Run(const char* query, size_t query_size, const char* passage, size_t passage_size, const std::function<bool()>& stopped);
  // Stops a running Run from another thread.
  void Stop() { canceler_->Cancel(); }

  // After Run: from 0 to 1, higher is better. The sigmoid of the only output of the model.
  double score() const;
  float output() const { return output_; }
  const std::vector<int64_t>& ids() const { return ids_; }

 private:
  void SetQuery(const char* query, size_t size);

  std::shared_ptr<const Reranker> reranker_;
  size_t max_tokens_;
  std::unique_ptr<OnnxSession::Canceler> canceler_;
  OrtHandle<OrtValue> result_;
  std::string query_;  // of the last call: the rows of a search have the same one
  Encoding query_tokens_, passage_tokens_;
  std::vector<int64_t> ids_, mask_;
  float output_ = 0;
};

}  // namespace vai
